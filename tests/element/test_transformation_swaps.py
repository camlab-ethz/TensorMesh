"""Geometry buffers of a Transformation put in place by PyTorch, loaded, copied, cast, or left half computed.

The geometry (shape gradients, ``JxW``, facet quantities) lives in registered buffers, so that ``state_dict()`` keeps
the keys of earlier versions. ``torch.func.functional_call`` swaps the buffers it is given in with the points and
puts the originals back after the call, ``load_state_dict(assign=True)`` puts the loaded tensors in their place, a
copy copies them and a cast converts them. A Transformation serves a buffer only if it is the very tensor it
computed from the points and the connectivity it holds at the read, and computes it again otherwise; it computes
every part of a result (the triangular and the quadrilateral facets of a prism) before it keeps any; a copy serves
what the original would have served; the reference tables follow the precision of the points.

* functional_call given all the named buffers (collected afresh for each call) and other points, three times; given
  them after an in-place change of the points held; one dictionary given to several calls; one part of a result of
  two given in its place.
* load_state_dict(assign=True) of a state saved after an in-place change of the points, into a warm module.
* an exception in the middle of a result of two parts.
* copies after a cast, and of a module whose points changed; a load after a cast (a documented change).
* points of another precision put in place by a load, a call, update_points or an assignment.
* vmap over modules stacked by stack_module_state (a documented limit).
"""
import copy
import pickle

import meshio
import numpy as np
import pytest
import torch

from tensormesh import ElementAssembler, Mesh, Transformation

DT = torch.float64
COPIES = {"copy": copy.copy, "deepcopy": copy.deepcopy, "pickle": lambda module: pickle.loads(pickle.dumps(module))}


def _square():
    """Unit square, 2 x 2 cells split into triangles, float64."""
    x = np.linspace(0.0, 1.0, 3)
    X, Y = np.meshgrid(x, x, indexing="ij")
    nid = np.arange(9).reshape(3, 3)
    a, b, c, d = nid[:-1, :-1].ravel(), nid[1:, :-1].ravel(), nid[1:, 1:].ravel(), nid[:-1, 1:].ravel()
    cells = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    return Mesh(meshio.Mesh(np.stack([X.ravel(), Y.ravel()], 1), [("triangle", cells)]))


def _triangles(points=None):
    mesh = _square()
    return Transformation(mesh.points.clone() if points is None else points, mesh.elements(), "triangle", 2)


def _far():
    """Two triangles of area 1.002 near (1e5, 1e5), float64. In float32 the area is 1.00199997 when converted from
    the float64 geometry and 1.00390625 when computed from the float32 points: it tells the two apart."""
    points = torch.tensor([[0.0, 0.0], [1.004, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=DT) + 1e5 + 0.003
    return Transformation(points, torch.tensor([[0, 1, 2], [0, 2, 3]]), "triangle", 2)


def _wedge():
    points = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1]], dtype=DT)
    return Transformation(points, torch.arange(6)[None], "wedge", 2)


class Mass(ElementAssembler):
    def forward(self, u, v):
        return u * v


class _Holder(torch.nn.Module):
    """A module holding a Transformation (as ``t``); its forward returns ``read`` of it."""

    def __init__(self, t, read="JxW"):
        super().__init__()
        self.t, self.read = t, read

    def forward(self):
        return getattr(self.t, self.read)


#: name -> (build a warm-able module, the points it holds, the key of those points, its area now)
MODULES = {
    "Transformation": (lambda: _Holder(_triangles()), lambda m: m.t.points, "t.points",
                       lambda m, out=None: float((m() if out is None else out).sum())),
    "ElementAssembler": (lambda: Mass.from_mesh(_square()), lambda m: m.transformation["triangle"].points,
                         "transformation.triangle.points",
                         lambda m, out=None: float((m() if out is None else out).to_dense().sum())),
}


# ---------------------------------------------------------------------------------------------------------------
# buffers put in place by functional_call
# ---------------------------------------------------------------------------------------------------------------
# catches: functional_call puts the original buffers back after the call, and they were marked as computed for the
# call's points: a second call given all the named buffers (collected afresh) and the same other points was served
# the geometry of the points held (areas 4, 1, 1 instead of 4, 4, 4)
@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("name", list(MODULES))
def test_all_buffers_given_to_functional_call_three_times(name, strict):
    build, points, key, area = MODULES[name]
    module = build()
    assert area(module) == pytest.approx(1.0)
    held = points(module)
    other = 2 * held
    for call in range(3):
        given = {**dict(module.named_buffers()), key: other}
        assert area(module, torch.func.functional_call(module, given, (), strict=strict)) == pytest.approx(4.0), \
            f"inside call {call + 1}"
        assert points(module) is held, "control: the points held are put back"
    assert area(module) == pytest.approx(1.0)


# catches: the points held changed in place, then a call given all the named buffers (the same tensors) computed
# the geometry of the changed points, put the buffers of before back, and the next call was served them (an area
# of 1 instead of 4)
@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("name", list(MODULES))
def test_a_full_call_after_an_in_place_change_of_the_points_held(name, strict):
    build, points, key, area = MODULES[name]
    module = build()
    area(module)
    with torch.no_grad():
        points(module).mul_(2)
    for call in range(3):
        given = dict(module.named_buffers())
        assert area(module, torch.func.functional_call(module, given, (), strict=strict)) == pytest.approx(4.0), \
            f"inside call {call + 1}"
    assert area(module) == pytest.approx(4.0)
    assert area(module) == pytest.approx(4.0)


# what a call computes is written back into the dictionary it was given (functional_call does that): the next call
# given the same dictionary is served it, and the module keeps the geometry of its own points
def test_one_dictionary_given_to_several_calls():
    module = _Holder(_triangles())
    module()
    given = {**dict(module.named_buffers()), "t.points": 2 * module.t.points}
    for call in range(3):
        assert float(torch.func.functional_call(module, given, (), strict=True).sum()) == pytest.approx(4.0)
    assert float(module().sum()) == pytest.approx(1.0)


# catches: a result of two parts was served by the name of its first part: another tensor given in the place of
# the second (the quadrilateral facets of a prism) was served with the first
@pytest.mark.parametrize("part", ["_facet_normal_tri", "_facet_normal_quad"])
def test_one_part_of_a_result_of_two_given_in_its_place(part):
    t = _wedge()
    expected = t.facet_normal
    given = {"t." + part: torch.zeros_like(getattr(t, part))}
    inside = torch.func.functional_call(_Holder(t, "facet_normal"), given, ())
    for value, reference in zip(inside, expected):
        assert torch.allclose(value, reference, rtol=1e-12, atol=1e-12)
    for value, reference in zip(t.facet_normal, expected):
        assert torch.allclose(value, reference, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------------------------------------------
# loads with assign=True
# ---------------------------------------------------------------------------------------------------------------
# catches: load_state_dict(assign=True) registers the loaded buffers during the load, which marked them as computed
# from the points held: a state saved after points.mul_(2), with the geometry of before in it (as earlier versions
# save it too, under the same keys), gave an area of 1 instead of 4, strict or not, and in swap mode
@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("name", list(MODULES))
def test_a_stale_state_loaded_with_assign(name, strict, swap):
    build, points, key, area = MODULES[name]
    saved = build()
    area(saved)
    with torch.no_grad():
        points(saved).mul_(2)
    state = saved.state_dict()
    target = build()
    area(target)
    previous = torch.__future__.get_swap_module_params_on_conversion()
    torch.__future__.set_swap_module_params_on_conversion(swap)
    try:
        target.load_state_dict(state, strict=strict, assign=True)
    finally:
        torch.__future__.set_swap_module_params_on_conversion(previous)
    assert area(target) == pytest.approx(4.0)
    assert area(target) == pytest.approx(4.0)


# ---------------------------------------------------------------------------------------------------------------
# an exception within a result of two parts
# ---------------------------------------------------------------------------------------------------------------
# catches: the triangular normals of a prism were kept before the quadrilateral ones raised (a singular Jacobian):
# the next read served the new triangular normals with the old quadrilateral ones, where a new module raises
@pytest.mark.parametrize("read", ["facet_normal", "facet_shape_grad"])
def test_an_exception_within_a_result_of_two_parts(read):
    t = _wedge()
    getattr(t, read)
    with torch.no_grad():
        t.points[[3, 5], 2] = 0.0                                  # two quadrilateral facets collapse
    new = Transformation(t.points.clone(), t.elements.clone(), "wedge", 2)
    with pytest.raises(ValueError, match="singular"):
        getattr(new, read)                                        # control: a new module raises
    for attempt in range(2):
        with pytest.raises(ValueError, match="singular"):
            getattr(t, read)
    with torch.no_grad():
        t.points[[3, 5], 2] = 1.0                                  # repaired
    for value, reference in zip(getattr(t, read), getattr(_wedge(), read)):
        assert torch.allclose(value, reference, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------------------------------------------
# copies and loads after a cast
# ---------------------------------------------------------------------------------------------------------------
# catches: a copy computed its geometry again, in the precision of the cast: the converted float32 area of 1.00199997
# became the float32 build's 1.00390625 (an order-4 quadrilateral Laplace matrix changed by 75 %)
@pytest.mark.parametrize("copier", list(COPIES))
def test_a_copy_after_a_cast_serves_the_converted_geometry(copier):
    t = _far()
    assert float(t.JxW.sum()) == pytest.approx(1.002, rel=1e-12)
    t.float()
    converted = t.JxW.clone()
    built = Transformation(t.points.clone(), t.elements.clone(), "triangle", 2).JxW
    assert float(converted.sum()) == pytest.approx(1.002, rel=1e-6)
    assert float(built.sum()) == pytest.approx(1.00390625, rel=1e-6), "control: a float32 build differs"
    other = COPIES[copier](t)
    assert torch.equal(other.JxW, converted)
    other.points = 2 * other.points                               # the copy follows its own points (copy.copy
    # shares the points tensor, so an in-place change would reach the original too)
    assert torch.equal(other.JxW, Transformation(other.points.clone(), t.elements.clone(), "triangle", 2).JxW)
    assert torch.equal(t.JxW, converted)


# catches: a copy computed the geometry of a module cast to half precision again, which raises (no inverse)
@pytest.mark.parametrize("copier", list(COPIES))
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_a_copy_of_a_module_cast_to_half_precision(dtype, copier):
    t = _triangles()
    t.JxW
    t.to(dtype)
    other = COPIES[copier](t)
    assert other.JxW.dtype == dtype
    assert torch.equal(other.JxW, t.JxW)


# a copy takes over only what the original would serve: a cast that held, then an in-place change, then a copy
@pytest.mark.parametrize("copier", list(COPIES))
def test_a_copy_of_a_module_changed_after_its_cast(copier):
    t = _far()
    t.JxW
    t.float()
    with torch.no_grad():
        t.points.sub_(1e5)                                        # near the origin: exact in float32
    other = COPIES[copier](t)
    built = Transformation(t.points.clone(), t.elements.clone(), "triangle", 2).JxW
    assert torch.equal(other.JxW, built)
    assert torch.equal(t.JxW, built)


# the documented change: a load after a cast computes the geometry again from the loaded points, in the precision
# of the cast (the float32 build); the way out, a load in the precision the geometry was built in, a read of the
# geometry (an assembly reads it) and then the cast, gives the converted geometry
def test_a_load_after_a_cast_computes_the_geometry_again():
    source = _far()
    source.JxW
    float64_state = copy.deepcopy(source.state_dict())
    source.float()
    target = _far()
    target.JxW
    target.float()
    target.load_state_dict(source.state_dict())
    built = Transformation(source.points.clone(), source.elements.clone(), "triangle", 2).JxW
    assert torch.equal(target.JxW, built)
    way_out = _far()
    way_out.JxW
    way_out.load_state_dict(float64_state)
    way_out.JxW
    way_out.float()
    assert torch.equal(way_out.JxW, source.JxW)


# ---------------------------------------------------------------------------------------------------------------
# points of another precision
# ---------------------------------------------------------------------------------------------------------------
# catches: the quadrature built for the float64 points was kept for float32 points put in their place (an assertion
# on mixed dtypes in the shape gradients)
@pytest.mark.parametrize("how", ["load", "call", "update_points", "assignment"])
def test_points_of_another_precision(how):
    t = _triangles()
    t.JxW, t.shape_val
    points = (2 * _square().points).float()
    if how == "load":
        t.load_state_dict({"points": points, "elements": t.elements}, strict=False, assign=True)
    elif how == "update_points":
        t.update_points(points)
    elif how == "assignment":
        t.points = points
    if how == "call":
        area = torch.func.functional_call(_Holder(t), {"t.points": points}, ()).sum()
    else:
        area = t.JxW.sum()
        assert t.shape_val.dtype == torch.float32
    assert area.dtype == torch.float32 and float(area) == pytest.approx(4.0, rel=1e-6)
    if how == "call":
        assert t.JxW.dtype == DT and float(t.JxW.sum()) == pytest.approx(1.0)


# ---------------------------------------------------------------------------------------------------------------
# vmap over stacked modules
# ---------------------------------------------------------------------------------------------------------------
# the documented limit: given the stacked state of several modules (stack_module_state), vmap of functional_call
# computes inside vmap the geometry that needs the inverse Jacobian, whose singularity check is data-dependent
# control flow there (earlier versions served the stacked buffers); a loop over the modules works
def test_vmap_over_stacked_modules():
    modules = [_Holder(_triangles()), _Holder(_triangles(2 * _square().points))]
    for module in modules:
        module()
    _, buffers = torch.func.stack_module_state(modules)
    with pytest.raises(RuntimeError, match="data-dependent control flow"):
        torch.func.vmap(lambda state: torch.func.functional_call(modules[0], state, (), strict=True))(buffers)
    assert [float(module().sum()) for module in modules] == pytest.approx([1.0, 4.0])
