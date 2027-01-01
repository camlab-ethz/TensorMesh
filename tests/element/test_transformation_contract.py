"""Transformation under the update_points() contract: after changing the points, the caller calls
update_points() (the assemblers do it for points=), and a read serves what is cached.

Each test compares the module with a fresh one built from clones of its final points and connectivity (same
dtype and device), over the nine cell and facet quantities. It covers the paths that work under the contract,
the contract after a cast, a copy or a load and with points of another dtype, when update_points builds the
reference tables again and when it keeps them, a call that raises and one inside inference mode, and the layout of
the state dict, which these fixes leave as it was.
"""

import copy
import io
import math
import pickle

import pytest
import torch

from tensormesh import Transformation
from tensormesh.element.element_type import element_type2element, element_type2order

f32, f64 = torch.float32, torch.float64
TYPES = ["triangle6", "quad", "tetra10", "hexahedron", "wedge"]  # 2D and 3D, orders 1 and 2, mixed facets
DTYPES = [f64, f32]
QUANTITIES = ("JxW", "shape_grad", "jacobian", "detJ",
              "facet_normal", "FxW", "facet_jacobian", "facet_shape_grad", "detF")
CACHED = ("JxW", "shape_grad", "jacobian", "facet_normal", "FxW", "facet_jacobian", "facet_shape_grad")
TOLERANCE = {f64: 1e-12, f32: 2e-5}
COPIERS = {"deepcopy": copy.deepcopy, "pickle": lambda module: pickle.loads(pickle.dumps(module))}


def _cells(element_type, dtype=f64, n=3):
    """Points and connectivity of n curved, stretched cells; every cell has its own nodes."""
    ref = element_type2element(element_type).get_basis(order=element_type2order[element_type], dtype=f64)
    d = ref.shape[1]
    cells = []
    for k in range(n):
        y = (ref * torch.tensor([1.0 + 0.3 * k, 0.8 + 0.1 * k, 1.2][:d], dtype=f64)
             + torch.tensor([2.0 * k, 0.5 * k, -0.25 * k][:d], dtype=f64))
        y = y + 0.06 * torch.sin(math.pi * ref).prod(-1, keepdim=True)  # a bump, zero on the cell boundary
        y[:, 0] += 0.1 * ref[:, 1]  # a shear
        cells.append(y)
    points = torch.cat(cells).to(dtype)
    return points, torch.arange(points.shape[0]).reshape(n, ref.shape[0])


def _moved(points):
    """Other coordinates for the same nodes, as a new tensor: a stretch, a shift and a bend."""
    d, p = points.shape[1], points.detach().double()
    q = p * torch.tensor([2.0, 3.0, 1.5][:d], dtype=f64, device=p.device) + 0.3
    q[:, 0] += 0.05 * torch.sin(p[:, -1])
    return q.to(points.dtype)


def _used(element_type, dtype):
    """A module that has been read."""
    t = Transformation(*_cells(element_type, dtype), element_type, 2)
    _read(t)
    return t


def _read(t, names=QUANTITIES):
    """Every quantity as a tuple of detached clones (the two parts of a mixed-facet quantity)."""
    out = {}
    for name in names:
        value = getattr(t, name)
        out[name] = tuple(v.detach().clone() for v in (value if isinstance(value, tuple) else (value,)))
    return out


def _difference(got, ref):
    """The largest of max|got - ref| / max|ref| over the quantities, which must match in their number of parts,
    shape, dtype and device; a NaN or an infinity fails."""
    worst = 0.0
    for name, parts in ref.items():
        assert len(got[name]) == len(parts), name
        for g, r in zip(got[name], parts):
            assert (g.shape, g.dtype, g.device) == (r.shape, r.dtype, r.device), name
            difference = float((g.double() - r.double()).abs().max() / r.double().abs().max())
            assert math.isfinite(difference), f"{name}: {difference}"
            worst = max(worst, difference)
    return worst


def assert_fresh(t, element_type):
    """``t`` gives what a fresh module of its points gives, within the tolerance of their dtype."""
    fresh = Transformation(t.points.detach().clone(), t.elements.clone(), element_type, 2)
    worst = _difference(_read(t), _read(fresh))
    assert worst <= TOLERANCE[t.points.dtype], f"{worst:.2e} off a fresh module"


def _tables(t):
    """The reference tables: quadrature weights and points, shape values in the cell and on its facets."""
    facet = t.facet_shape_val
    return (*t.quadrature, t.shape_val, *(facet if isinstance(facet, tuple) else (facet,)))


def _saved(module):
    """The state dict after a round trip through torch.save and torch.load."""
    buffer = io.BytesIO()
    torch.save(module.state_dict(), buffer)
    buffer.seek(0)
    return torch.load(buffer, weights_only=True)


def _edit(t, factor):
    with torch.no_grad():
        t.points.mul_(factor)


# --------------------------------------------------------------------------------------------------------------
# paths that work under the contract (and keep working)
# --------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("element_type", TYPES)
def test_in_place_edits_then_update_points_with_the_tensor_held(element_type, dtype):
    points, elements = _cells(element_type, dtype)
    alias = points  # the caller's own name for the tensor the module holds
    t = Transformation(points, elements, element_type, 2)
    _read(t)
    for edit in (lambda p: p.copy_(_moved(p)), lambda p: p.mul_(1.25).add_(0.5),
                 lambda p: p[:, 0].mul_(1.1), lambda p: alias.mul_(0.9)):
        with torch.no_grad():
            edit(t.points)
        t.update_points(t.points)
        assert_fresh(t, element_type)
    cold = Transformation(points.clone(), elements, element_type, 2)  # never read
    _edit(cold, 1.5)
    cold.update_points(cold.points)
    assert_fresh(cold, element_type)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("element_type", TYPES)
def test_update_points_with_a_new_tensor(element_type, dtype):
    t = _used(element_type, dtype)
    for _ in range(2):
        t.update_points(_moved(t.points))
        assert_fresh(t, element_type)
    points, elements = _cells(element_type, dtype)
    cold = Transformation(points, elements, element_type, 2)  # never read
    cold.update_points(_moved(points))
    assert_fresh(cold, element_type)
    more = torch.cat([_moved(points), torch.full((2, points.shape[1]), 7.0, dtype=dtype)])  # 2 unused nodes
    t.update_points(more)
    assert t.n_points == points.shape[0] + 2
    assert_fresh(t, element_type)


@pytest.mark.parametrize("element_type", TYPES)
def test_update_points_with_points_that_require_grad(element_type):
    points, elements = _cells(element_type)
    t = _used(element_type, f64)
    new = _moved(points).requires_grad_(True)
    t.update_points(new)
    (grad,) = torch.autograd.grad(t.JxW.sum(), new)
    again = _moved(points).requires_grad_(True)
    (expected,) = torch.autograd.grad(Transformation(again, elements, element_type, 2).JxW.sum(), again)
    assert torch.equal(grad, expected)


@pytest.mark.parametrize("element_type", TYPES)
def test_update_points_with_the_tensor_held_and_unchanged_keeps_the_cache(element_type):
    t = _used(element_type, f64)
    cached = t._buffers["_jxw"]
    t.update_points(t.points)
    t.to("cpu")  # a cast that changes nothing replaces nothing
    t.update_points(t.points)
    assert t._buffers["_jxw"] is cached
    _edit(t, 1.5)
    t.update_points(t.points)
    assert "_jxw" not in t._buffers


@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("element_type", TYPES)
def test_load_the_state_of_a_module_not_read_into_a_fresh_one(element_type, dtype, strict):
    points, elements = _cells(element_type, dtype)
    source = Transformation(_moved(points), elements, element_type, 2)
    target = Transformation(points.clone(), elements.clone(), element_type, 2)
    target.load_state_dict(_saved(source), strict=strict)
    assert torch.equal(target.points, source.points)
    assert_fresh(target, element_type)


@pytest.mark.parametrize("case", ["read source, fresh target", "source not read, read target",
                                  "assign, read target"])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("element_type", TYPES)
def test_load_then_update_points(element_type, dtype, case):
    points, elements = _cells(element_type, dtype)
    source = Transformation(_moved(points), elements.clone(), element_type, 2)
    target = Transformation(points.clone(), elements.clone(), element_type, 2)
    _read(source if case == "read source, fresh target" else target)
    target.load_state_dict(_saved(source), strict=False, assign=case.startswith("assign"))
    target.update_points(target.points)
    assert torch.equal(target.points, source.points)
    assert_fresh(target, element_type)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("element_type", TYPES)
def test_strict_load_of_a_read_module_into_one_read_alike(element_type, dtype):
    points, elements = _cells(element_type, dtype)
    source = Transformation(_moved(points), elements.clone(), element_type, 2)
    target = Transformation(points.clone(), elements.clone(), element_type, 2)
    _read(source)
    _read(target)
    target.load_state_dict(_saved(source))  # the cached geometry comes along
    assert_fresh(target, element_type)


@pytest.mark.parametrize("edits", [0, 1])
@pytest.mark.parametrize("copier", COPIERS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("element_type", TYPES)
def test_copy_then_read_and_the_contract_on_the_copy(element_type, dtype, copier, edits):
    t = _used(element_type, dtype)
    for _ in range(edits):
        _edit(t, 1.25)
        t.update_points(t.points)
        _read(t)
    c = COPIERS[copier](t)
    assert_fresh(c, element_type)
    _edit(c, 1.5)
    c.update_points(c.points)
    assert_fresh(c, element_type)
    assert_fresh(t, element_type)  # the original is left alone


@pytest.mark.parametrize("step", ["read", "new tensor", "tensor held", "edit in place"])
@pytest.mark.parametrize("cast", [".float()", ".to(float32)"])
@pytest.mark.parametrize("element_type", TYPES)
def test_a_float64_module_cast_to_float32(element_type, cast, step):
    t = _used(element_type, f64)
    before = _read(t)
    t.float() if cast == ".float()" else t.to(f32)
    if step == "read":  # a read serves the cached geometry, converted
        after = _read(t, CACHED)
        for name in CACHED:
            assert all(torch.equal(a, b.float()) for a, b in zip(after[name], before[name])), name
        return
    if step == "new tensor":
        t.update_points(_moved(t.points))
    elif step == "tensor held":
        t.update_points(t.points)
    else:
        _edit(t, 1.5)
        t.update_points(t.points)
    assert_fresh(t, element_type)


# --------------------------------------------------------------------------------------------------------------
# the contract after a copy, a load or a cast, and with points of another dtype
# --------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("copier", COPIERS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("element_type", TYPES)
def test_the_contract_on_a_copy_of_a_module_that_recorded_edits(element_type, dtype, copier):
    t = _used(element_type, dtype)
    _edit(t, 1.25)
    _edit(t, 1.25)
    t.update_points(t.points)  # records version 2
    _read(t)
    c = COPIERS[copier](t)  # the points of the copy restart at version 1
    _edit(c, 1.5)  # version 2
    c.update_points(c.points)
    assert_fresh(c, element_type)


@pytest.mark.parametrize("through", ["state_dict", "torch.save"])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("element_type", TYPES)
def test_the_contract_after_load_state_dict_with_assign(element_type, dtype, through):
    points, elements = _cells(element_type, dtype)
    t = Transformation(points.clone(), elements.clone(), element_type, 2)
    _read(t)  # records version 0
    if through == "torch.save":  # tensors come back from torch.load at version 1
        _edit(t, 1.25)
        t.update_points(t.points)  # records version 1
        _read(t)
    source = Transformation(points * 2.0, elements.clone(), element_type, 2)  # not read; its points at version 0
    state = source.state_dict() if through == "state_dict" else _saved(source)
    t.load_state_dict(state, strict=False, assign=True)
    t.update_points(t.points)
    assert torch.equal(t.points, source.points)
    assert_fresh(t, element_type)


@pytest.mark.parametrize("cast", ["float", "double", "to"])
@pytest.mark.parametrize("element_type", TYPES)
def test_the_contract_before_and_after_a_cast(element_type, cast):
    t = _used(element_type, f32 if cast == "double" else f64)
    _edit(t, 1.25)
    t.update_points(t.points)  # records version 1
    _read(t)
    if cast == "to":
        t.to(f32)
    else:
        getattr(t, cast)()  # a new points tensor, at version 0
    _edit(t, 1.5)  # version 1
    t.update_points(t.points)
    assert_fresh(t, element_type)


@pytest.mark.parametrize("element_type", TYPES)
def test_a_float32_module_cast_to_float64_rebuilds_its_tables(element_type):
    t = _used(element_type, f32)
    t.shape_val, t.facet_shape_val  # every reference table
    before = _read(t)
    t.double()
    after = _read(t, CACHED)  # until update_points, a read serves the float32 values, converted
    for name in CACHED:
        assert all(torch.equal(a, b.double()) for a, b in zip(after[name], before[name])), name
    t.update_points(t.points)
    assert_fresh(t, element_type)
    weights, _ = element_type2element(element_type).get_quadrature(2, f64)
    assert torch.equal(t.quadrature[0], weights)
    t.update_points(_moved(t.points))
    assert_fresh(t, element_type)


@pytest.mark.parametrize("module_dtype, points_dtype", [(f64, f32), (f32, f64)])
@pytest.mark.parametrize("element_type", TYPES)
def test_update_points_with_points_of_another_dtype(element_type, module_dtype, points_dtype):
    """Points of a higher precision than the tables: they are built again; of a lower one: converted."""
    t = _used(element_type, module_dtype)
    t.shape_val, t.facet_shape_val
    held = _tables(t)
    t.update_points(_moved(t.points).to(points_dtype))
    assert t.dtype == points_dtype
    assert_fresh(t, element_type)
    if points_dtype == f64:
        expected = _tables(Transformation(t.points.clone(), t.elements.clone(), element_type, 2))
    else:
        expected = tuple(table.to(points_dtype) for table in held)
    assert all(a.dtype == points_dtype and torch.equal(a, b) for a, b in zip(_tables(t), expected, strict=True))


@pytest.mark.parametrize("between", ["deepcopy", "pickle", "load"])
@pytest.mark.parametrize("element_type", TYPES)
def test_a_copy_or_a_load_between_a_cast_to_float64_and_update_points(element_type, between):
    """After .double() the tables of a float32 module hold float32 values, until update_points builds them again;
    a copy or a load in between does not change that."""
    t = _used(element_type, f32)
    t.shape_val, t.facet_shape_val
    t.double()
    if between == "load":
        t.load_state_dict(_saved(t))
    else:
        t = COPIERS[between](t)
    t.update_points(t.points)
    fresh = Transformation(t.points.clone(), t.elements.clone(), element_type, 2)
    assert all(torch.equal(a, b) for a, b in zip(_tables(t), _tables(fresh), strict=True))
    assert_fresh(t, element_type)


@pytest.mark.parametrize("how", ["deepcopy", "pickle", "load", "load with assign"])
@pytest.mark.parametrize("element_type", TYPES)
def test_after_a_copy_or_a_load_update_points_keeps_the_tables_held(element_type, how):
    """After a copy, a pickle round trip or a load alone, update_points drops the cached geometry and keeps the
    reference tables held: the module's own, not the ones the element shares between modules."""
    t = copy.deepcopy(_used(element_type, f64))  # tables of its own
    t.shape_val, t.facet_shape_val
    if how in COPIERS:
        t = COPIERS[how](t)
    else:
        t.load_state_dict(_saved(_used(element_type, f64)), strict=False, assign=how == "load with assign")
    tables = {name: t._buffers[name] for name in t._REFERENCE_BUFFERS if name in t._buffers}
    t.update_points(_moved(t.points))
    assert all(t._buffers.get(name) is table for name, table in tables.items())
    assert_fresh(t, element_type)


@pytest.mark.parametrize("state", [{}, {"sibling.bias": torch.ones(2)}], ids=["empty", "a sibling's keys"])
def test_a_load_that_does_not_carry_the_points_keeps_the_cache(state):
    t = copy.deepcopy(_used("triangle6", f64))  # tables of its own
    t.update_points(t.points)  # computes the geometry of the copy again, at the next read
    _read(t)
    parent = torch.nn.ModuleDict({"sibling": torch.nn.Linear(2, 2), "geometry": t})
    cached = t._buffers["_jxw"]
    parent.load_state_dict(state, strict=False)
    t.update_points(t.points)
    assert t._buffers["_jxw"] is cached
    parent.load_state_dict(parent.state_dict())  # one that does: the geometry is computed again
    t.update_points(t.points)
    assert "_jxw" not in t._buffers


def test_update_points_after_a_cast_to_a_dtype_that_refuses_the_order():
    """Quadrilaterals of order 4 in float64, cast to float32, which refuses that order: reads serve the converted
    cache; update_points keeps the converted tables, and the geometry, computed again in float32, raises at the
    next read. Cast back, the module works again."""
    t = _used("quad25", f64)
    t.shape_val, t.facet_shape_val
    before = _read(t)
    t.float()
    after = _read(t, CACHED)
    for name in CACHED:
        assert all(torch.equal(a, b.float()) for a, b in zip(after[name], before[name])), name
    tables = {name: t._buffers[name] for name in ("_quadrature_w", "_quadrature_q", "_shape_val", "_facet_shape_val")}
    t.update_points(t.points)
    assert all(t._buffers.get(name) is table for name, table in tables.items())
    with pytest.raises(ValueError, match="not accurate in torch.float32"):
        t.JxW
    t.double()
    t.update_points(t.points)
    assert_fresh(t, "quad25")


def test_update_points_leaves_the_module_as_it_was_when_it_raises():
    """Quadrilaterals of order 4 read in float64 and cast to float16, then float32 points: the tables are built
    again in float32, which refuses that order. Points, recorded version, cached geometry and tables stay."""
    t = _used("quad25", f64)
    t.shape_val, t.facet_shape_val
    t.half()
    buffers, attributes = dict(t._buffers), dict(vars(t))
    with pytest.raises(ValueError, match="not accurate in torch.float32"):
        t.update_points(t.points.float())
    assert list(t._buffers) == list(buffers) and all(t._buffers[name] is value for name, value in buffers.items())
    assert list(vars(t)) == list(attributes) and all(vars(t)[name] is value for name, value in attributes.items())
    t.update_points(t.points.double())
    assert_fresh(t, "quad25")


@pytest.mark.parametrize("case", ["cast to float64", "float32 points"])
def test_update_points_in_inference_mode_then_training(case):
    """update_points inside torch.inference_mode() builds or converts the tables as normal tensors: the element
    shares the tables it builds between modules, and training saves them for backward."""
    element_type = "triangle6"
    t = _used(element_type, f32 if case == "cast to float64" else f64)
    t.shape_val, t.facet_shape_val
    if case == "cast to float64":
        t.double()
        points = t.points
    else:
        points = _moved(t.points).float()
    element_type2element(element_type).get_quadrature.cache_clear()  # update_points fills the element's cache
    with torch.inference_mode():
        t.update_points(points)
        t.JxW
    assert not any(table.is_inference() for table in _tables(t))
    for module in (t, Transformation(*_cells(element_type, t.dtype), element_type, 2)):
        new = _moved(module.points).requires_grad_(True)
        module.update_points(new)
        value = torch.einsum("ebj,qb->eqj", module.element_coords, module.shape_val).sum() + module.JxW.sum()
        (grad,) = torch.autograd.grad(value, new)
        assert torch.isfinite(grad).all()


# --------------------------------------------------------------------------------------------------------------
# the layout of the state dict (keys, shapes, dtypes, persistent buffers), which saved modules rely on
# --------------------------------------------------------------------------------------------------------------

# three cells, quadrature order 2: name -> shape; "elements" is int64, the rest in the dtype of the points
_BASE = {
    "triangle": {"elements": (3, 3), "points": (9, 2)},
    "wedge": {"elements": (3, 6), "points": (18, 3)},
}
_REFERENCE = {
    "triangle": {"_quadrature_w": (3,), "_quadrature_q": (3, 2), "_shape_val": (3, 3),
                 "_facet_shape_val": (3, 2, 3)},
    "wedge": {"_quadrature_w": (6,), "_quadrature_q": (6, 3), "_shape_val": (6, 6),
              "_facet_shape_val_tri": (2, 3, 6), "_facet_shape_val_quad": (3, 4, 6)},
}
_GEOMETRY = {
    "triangle": {"_shape_grad": (3, 3, 3, 2), "_jxw": (3, 3), "_jacobian": (3, 3, 2, 2),
                 "_facet_normal": (3, 3, 2, 2), "_facet_jacobian": (3, 3, 2, 1, 2), "_jxf": (3, 3, 2),
                 "_facet_shape_grad": (3, 3, 2, 3, 2), "_facet_cell_jacobian": (3, 6, 2, 2)},
    "wedge": {"_shape_grad": (3, 6, 6, 3), "_jxw": (3, 6), "_jacobian": (3, 6, 3, 3),
              "_facet_normal_tri": (3, 2, 3, 3), "_facet_normal_quad": (3, 3, 4, 3),
              "_facet_jacobian_tri": (3, 2, 3, 2, 3), "_facet_jacobian_quad": (3, 3, 4, 2, 3),
              "_jxf_tri": (3, 2, 3), "_jxf_quad": (3, 3, 4),
              "_facet_shape_grad_tri": (3, 2, 3, 6, 3), "_facet_shape_grad_quad": (3, 3, 4, 6, 3),
              "_facet_cell_jacobian_tri": (3, 6, 3, 3), "_facet_cell_jacobian_quad": (3, 12, 3, 3)},
}


def _layout(module):
    return {name: (tuple(value.shape), value.dtype) for name, value in module.state_dict().items()}


def _expected(element_type, dtype, *groups):
    names = {name: shape for group in groups for name, shape in group[element_type].items()}
    return {name: (shape, torch.int64 if name == "elements" else dtype) for name, shape in names.items()}


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("element_type", ["triangle", "wedge"])
def test_the_state_dict_keeps_its_layout(element_type, dtype):
    other = f32 if dtype == f64 else f64
    t = Transformation(*_cells(element_type, dtype), element_type, 2)
    assert _layout(t) == _expected(element_type, dtype, _BASE)
    _read(t)
    t.shape_val, t.facet_shape_val
    read = _expected(element_type, dtype, _BASE, _REFERENCE, _GEOMETRY)
    assert _layout(t) == read
    for copier in COPIERS.values():
        assert _layout(copier(t)) == read
    loaded = Transformation(*_cells(element_type, dtype), element_type, 2)
    loaded.load_state_dict(t.state_dict(), strict=False)
    assert _layout(loaded) == _expected(element_type, dtype, _BASE)
    t.update_points(_moved(t.points))
    assert _layout(t) == _expected(element_type, dtype, _BASE, _REFERENCE)
    c = copy.deepcopy(t)
    _edit(c, 1.5)
    c.update_points(c.points)
    assert _layout(c) == _expected(element_type, dtype, _BASE, _REFERENCE)
    t.to(other)
    assert _layout(t) == _expected(element_type, other, _BASE, _REFERENCE)
    t.update_points(_moved(t.points))
    assert _layout(t) == _expected(element_type, other, _BASE, _REFERENCE)
    assert not t._non_persistent_buffers_set


# --------------------------------------------------------------------------------------------------------------
# CUDA
# --------------------------------------------------------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("element_type", ["triangle6", "hexahedron", "wedge"])
def test_a_module_read_on_the_cpu_then_moved_to_cuda(element_type):
    t = _used(element_type, f64)
    t.to("cuda")
    assert t.points.is_cuda and t._buffers["_jxw"].is_cuda
    assert_fresh(t, element_type)  # a read serves the moved cache
    t.update_points(_moved(t.points))
    assert t.JxW.is_cuda
    assert_fresh(t, element_type)
    _edit(t, 1.5)
    t.update_points(t.points)
    assert_fresh(t, element_type)
