"""Which cached geometry a Transformation serves: only that of the points and connectivity it holds now.

The geometry (shape gradients, ``JxW``, facet quantities) is computed on first use and kept in buffers. It used to
be served whenever its buffer existed, whatever happened to the points since: after an in-place change of
``mesh.points`` (which the assemblers' ``from_mesh`` alias) every assembler kept the old geometry (an area of 1
instead of 4 after ``points.mul_(2)``), and so did an assignment of other points, ``functional_call``, a load
of a checkpoint without the geometry, and a copy. A buffer is now served only if it is the tensor computed from
the points and the connectivity held at the read (held, compared as objects) at their version counters
(inference tensors: at the values of a copy); the buffer names, and so the keys of ``state_dict()``, are those of
v0.3.0 and v0.3.1. ``test_transformation_swaps.py`` covers buffers put in place by PyTorch, loads with
``assign=True``, copies and loads after a cast, and points of another precision.

* Stale geometry is not served: in-place changes of the points and of the connectivity, on a single and on a
  mixed-facet element (each quantity), through every assembler that caches (the compiled node assembler
  included); other points assigned or passed to ``functional_call``; inference points changed under inference
  mode; points wrapped by ``vmap`` and changed inside it; points that require grad, read under ``no_grad``;
  points changed in place after a cast or a move, which gives them a new tensor and a new version counter.
* What is kept: unchanged points serve the same buffers without recomputing (also after a cast that changes
  nothing); a cast or a move converts a cache that holds, as before, and recomputes one that does not.
* Loads (strict and not, ``assign=True``, swap mode), copies (``copy``, ``deepcopy``, pickling) and the keys:
  the same keys after every read as in earlier versions, the same strict-load outcomes, and the state that an
  earlier version pickled (built here by hand) computed again when its cache is stale.
"""
import copy
import pickle

import meshio
import numpy as np
import pytest
import torch

from tensormesh import ElementAssembler, FacetAssembler, FacetBilinearAssembler, Mesh, NodeAssembler, Transformation

DT = torch.float64
MOVE = torch.tensor([[2.0, 0.3], [0.0, 1.0]], dtype=DT)      # stretch and shear: area x 2, every element changes

#: the geometric quantities, and (for the wedge) the mixed-facet ones; not nanson_scale (it fails on float64)
READS = ["JxW", "shape_grad", "jacobian", "facet_shape_grad", "facet_jacobian", "facet_normal", "FxW"]


def _square(n=2):
    """Unit square, n x n cells split into triangles, float64."""
    x = np.linspace(0.0, 1.0, n + 1)
    X, Y = np.meshgrid(x, x, indexing="ij")
    nid = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    a, b, c, d = nid[:-1, :-1].ravel(), nid[1:, :-1].ravel(), nid[1:, 1:].ravel(), nid[:-1, 1:].ravel()
    cells = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    return Mesh(meshio.Mesh(np.stack([X.ravel(), Y.ravel()], 1), [("triangle", cells)]))


def _with_points(mesh, points):
    return Mesh(meshio.Mesh(points.detach().numpy(), [("triangle", mesh.cells["triangle"].numpy())]))


def _triangles(points=None):
    mesh = _square()
    return Transformation(mesh.points.clone() if points is None else points, mesh.elements(), "triangle", 2)


def _wedge():
    points = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1]], dtype=DT)
    return Transformation(points, torch.arange(6)[None], "wedge", 2)


def _flat(value):
    parts = value if isinstance(value, tuple) else (value,)
    return torch.cat([p.detach().reshape(-1).to(DT) for p in parts])


def _fresh(t, read):
    """``read`` of a new Transformation at the points and connectivity ``t`` holds now."""
    other = Transformation(t.points.detach().clone(), t.elements.clone(), _type(t), t.quadrature_order)
    return _flat(getattr(other, read))


def _type(t):
    return {3: "triangle", 6: "wedge"}[t.elements.shape[1]]


def _assert_fresh(t, read):
    value, expected = _flat(getattr(t, read)), _fresh(t, read)
    assert torch.allclose(value, expected, rtol=1e-12, atol=1e-12), \
        f"{read}: stale, max error {float((value - expected).abs().max()):.3g}"


class Laplace(ElementAssembler):
    def forward(self, gradu, gradv):
        return (gradu * gradv).sum()


class Mass(ElementAssembler):
    def forward(self, u, v):
        return u * v


class Ones(NodeAssembler):
    def forward(self, v):
        return v


class BoundaryOnes(FacetAssembler):
    def forward(self, v):
        return v


class BoundaryMass(FacetBilinearAssembler):
    def forward(self, u, v):
        return u * v


def _dense(value):
    return value.to_dense() if hasattr(value, "to_dense") else value


#: name -> (constructor on a mesh, one assembly); the assemblers whose Transformation caches geometry
ASSEMBLERS = {
    "ElementAssembler": (Laplace.from_mesh, lambda asm, *points: asm(*points)),
    "ElementAssembler (mass)": (Mass.from_mesh, lambda asm, *points: asm(*points)),
    "NodeAssembler(batch_size=-1)": (Ones.from_mesh, lambda asm, *points: asm(*points, batch_size=-1)),
    "NodeAssembler.compile()": (lambda mesh: Ones.from_mesh(mesh).compile(mode="disable"),
                                lambda asm, *points: asm(*points)),
    "FacetAssembler": (BoundaryOnes.from_mesh, lambda asm, *points: asm(*points)),
    "FacetBilinearAssembler": (BoundaryMass.from_mesh, lambda asm, *points: asm(*points)),
}


# ---------------------------------------------------------------------------------------------------------------
# stale geometry is not served
# ---------------------------------------------------------------------------------------------------------------
# catches: geometry served by the presence of its buffer after points.mul_(2) (an area of 1 instead of 4)
@pytest.mark.parametrize("make", [_triangles, _wedge], ids=["triangle", "wedge"])
@pytest.mark.parametrize("read", READS)
def test_in_place_changes_of_the_points_are_seen(make, read):
    t = make()
    getattr(t, read)
    with torch.no_grad():
        t.points.mul_(2)
    _assert_fresh(t, read)
    with torch.no_grad():
        t.points[0] += 0.1                                        # a second change, of one node
    _assert_fresh(t, read)


def test_the_area_after_points_mul_2():
    t = _triangles()
    assert float(t.JxW.sum()) == pytest.approx(1.0)
    t.points.mul_(2)
    assert float(t.JxW.sum()) == pytest.approx(4.0)
    w, q = t.batch_shape_grad_jxw(element_batch=3)                 # a partial request, served from the cache
    assert torch.allclose(q, t.JxW[:3], rtol=1e-14, atol=0)


# catches: the geometry of the old connectivity after an in-place change of the elements
def test_in_place_changes_of_the_connectivity_are_seen():
    t = _triangles()
    t.JxW, t.facet_normal
    with torch.no_grad():
        t.elements.copy_(t.elements.flip(0))
    for read in ("JxW", "shape_grad", "facet_normal"):
        _assert_fresh(t, read)


# catches: every assembler kept the geometry of the old points after an in-place change of mesh.points
@pytest.mark.parametrize("name", list(ASSEMBLERS))
def test_assemblers_follow_in_place_changes_of_mesh_points(name):
    make, run = ASSEMBLERS[name]
    mesh = _square()
    asm = make(mesh)
    run(asm)
    with torch.no_grad():
        mesh.points.copy_(mesh.points @ MOVE)
    expected = _dense(run(make(_with_points(mesh, mesh.points))))
    assert torch.allclose(_dense(run(asm)), expected, rtol=1e-12, atol=1e-13)


# (a rebuild is seen only in the compiled function the assembler keeps: a key that changed at every call would
# compile again at every call under torch.compile)
def test_the_compiled_node_assembler_rebuilds_only_when_the_geometry_changes():
    mesh = _square()
    asm = Ones.from_mesh(mesh).compile(mode="disable")
    asm()
    compiled = asm._compiled_call_fn
    asm(), asm()
    assert asm._compiled_call_fn is compiled, "warm calls reuse the compiled function"
    with torch.no_grad():
        mesh.points.mul_(2)
    assert float(asm().sum()) == pytest.approx(4.0)
    assert asm._compiled_call_fn is not compiled


# catches: an assignment puts other points in place without update_points: the old geometry was served
def test_other_points_assigned_in_their_place():
    t = _triangles()
    t.JxW, t.FxW
    t.points = t.points @ MOVE                                    # a new tensor at version 0, as the old one
    for read in ("JxW", "FxW", "shape_grad"):
        _assert_fresh(t, read)


class _Holder(torch.nn.Module):
    def __init__(self, t):
        super().__init__()
        self.t = t

    def forward(self):
        return self.t.JxW.sum()


# catches: functional_call with other points served the cached geometry inside the call (cached before), or left
# the geometry of its points to be served after it (not cached before)
@pytest.mark.parametrize("cached_before", [True, False])
def test_functional_call_with_other_points(cached_before):
    t = _triangles()
    if cached_before:
        t.JxW
    holder = _Holder(t)
    inside = torch.func.functional_call(holder, {"t.points": 2 * t.points}, ())
    assert float(inside) == pytest.approx(4.0)
    assert float(holder()) == pytest.approx(1.0)
    _assert_fresh(t, "JxW")


# catches: inference tensors have no version counter: their in-place changes (under inference mode) went unseen
def test_inference_points_changed_under_inference_mode():
    with torch.inference_mode():
        t = _triangles()
        assert t.points.is_inference()
        assert float(t.JxW.sum()) == pytest.approx(1.0)
        jxw = t.JxW
        assert t.JxW is jxw, "unchanged inference points are served from the cache"
        t.points.mul_(2)
        assert float(t.JxW.sum()) == pytest.approx(4.0)
    assert float(t.JxW.sum()) == pytest.approx(4.0)               # read outside inference mode too


# catches: under vmap, an in-place change of the (batched) points leaves their version counter as it was (the
# quantities without an inverse can be computed under vmap)
@pytest.mark.parametrize("read", ["jacobian", "facet_jacobian", "FxW"])
def test_points_changed_in_place_under_vmap(read):
    t = _triangles()

    class Twice(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.t = t

        def forward(self):
            before = _flat(getattr(self.t, read)).sum()
            self.t.points.mul_(2)
            return before, _flat(getattr(self.t, read)).sum()

    stacked = torch.stack([t.points.clone(), 3 * t.points.clone()])
    before, after = torch.func.vmap(lambda p: torch.func.functional_call(Twice(), {"t.points": p}, ()))(stacked)
    assert torch.allclose(before[1], 3 * before[0], rtol=1e-12)
    assert torch.allclose(after, 2 * before, rtol=1e-12), "linear in the points (in two dimensions)"
    _assert_fresh(t, read)


# catches: the buffer computed with grad (with its graph) served under no_grad after an in-place change
def test_points_that_require_grad():
    points = _square().points.clone().requires_grad_(True)
    t = _triangles(points)
    area = t.JxW.sum()
    (grad,) = torch.autograd.grad(area, points)
    assert float(grad.sum()) == pytest.approx(0.0, abs=1e-12)
    with torch.no_grad():
        points.mul_(2)
        assert float(t.JxW.sum()) == pytest.approx(4.0)
    assert float(t.JxW.detach().sum()) == pytest.approx(4.0)
    assert t.JxW.requires_grad, "with grad mode on, a graph of its own"


_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
#: casts and moves that give the points a new tensor, whose version counter starts again at 0; "float-double" ends in
#: float64 and computes nothing in float32
ROUND_TRIPS = {
    "float": lambda module: module.float(),
    "float-double": lambda module: module.float().double(),
    "cuda-cpu": lambda module: module.cuda().cpu(),
}
_ROUND_TRIPS = ["float", "float-double", pytest.param("cuda-cpu", marks=_CUDA)]
STRETCH = [2.0, 3.0]                                               # area x 6


# catches: after a cast or a move, an in-place change of the new points brought their version counter back to the
# number recorded with the geometry, and update_points kept the geometry of before the change (an area of 1 instead
# of 6)
@pytest.mark.parametrize("round_trip", _ROUND_TRIPS)
def test_a_cast_does_not_bring_back_the_recorded_version(round_trip):
    points = _square().points.clone()
    points.add_(1.0)                                              # version 1 when the Transformation records it
    t = _triangles(points)
    assert float(t.JxW.sum()) == pytest.approx(1.0)
    ROUND_TRIPS[round_trip](t)
    with torch.no_grad():
        t.points.mul_(torch.tensor(STRETCH, dtype=t.points.dtype))  # version 1 again
    t.update_points(t.points)
    assert float(t.JxW.sum()) == pytest.approx(6.0)


# the same through the assemblers, with the points given to update_points or to the assembly; catches: on an order-4
# quadrilateral mesh cast to float32, an area of 1 instead of 6, a perimeter of 4 instead of 10 and a Laplace matrix
# off by 21 %, without an error
@pytest.mark.parametrize("round_trip", _ROUND_TRIPS)
@pytest.mark.parametrize("use", ["update_points", "argument"])
@pytest.mark.parametrize("name", ["ElementAssembler", "NodeAssembler(batch_size=-1)", "FacetAssembler"])
def test_assemblers_after_a_cast_and_an_in_place_change(name, use, round_trip):
    make, run = ASSEMBLERS[name]
    mesh = _square()
    with torch.no_grad():
        mesh.points.add_(1.0)                                     # aliased by from_mesh: version 1 at the build
    asm = make(mesh)
    run(asm)
    ROUND_TRIPS[round_trip](asm)
    t = asm.transformation["triangle"]
    with torch.no_grad():
        t.points.mul_(torch.tensor(STRETCH, dtype=t.points.dtype))
    expected = _dense(run(make(_with_points(mesh, t.points.double()))))
    if use == "update_points":
        t.update_points(t.points)
        value = _dense(run(asm))
    else:
        value = _dense(run(asm, t.points))
    tol = 1e-12 if round_trip == "cuda-cpu" else 1e-5             # through float32: the reference tables rounded
    assert torch.allclose(value.double(), expected, rtol=tol, atol=tol * float(expected.abs().max()))


# ---------------------------------------------------------------------------------------------------------------
# what is kept
# ---------------------------------------------------------------------------------------------------------------
def test_unchanged_points_serve_the_same_buffers():
    t = _triangles()
    jxw, grad, jacobian = t.JxW, t.shape_grad, t.jacobian
    t.update_points(t.points)                                    # the same tensor, unchanged
    t.double(), t.to("cpu"), t.type(DT)                           # casts that change nothing
    assert t.JxW is jxw and t.shape_grad is grad and t.jacobian is jacobian
    assert t.batch_shape_grad_jxw()[1].data_ptr() == jxw.data_ptr(), "a full request is served a view of the cache"


def _far():
    """Two triangles of area 1.002 near (1e5, 1e5), float64: in float32 the area is 1.00199997 when converted from
    the float64 geometry and 1.00390625 when computed from the float32 points."""
    points = torch.tensor([[0.0, 0.0], [1.004, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=DT) + 1e5 + 0.003
    return Transformation(points, torch.tensor([[0, 1, 2], [0, 2, 3]]), "triangle", 2)


def test_a_cast_converts_a_cache_that_holds_and_recomputes_one_that_does_not():
    t = _far()
    jxw = t.JxW
    t.float()
    built = Transformation(t.points.clone(), t.elements.clone(), "triangle", 2).JxW
    assert not torch.equal(built, jxw.float()), "control: a float32 build differs from the converted geometry"
    assert t.JxW.dtype == torch.float32 and torch.equal(t.JxW, jxw.float()), "converted, as before"
    t.to(torch.complex128)                                       # the geometry stays real
    assert t.JxW.dtype == DT and torch.equal(t.JxW, jxw.float().double())
    with torch.no_grad():
        t.points.sub_(1e5)                                        # stale before the next cast
    t.float()
    built = Transformation(t.points.clone(), t.elements.clone(), "triangle", 2).JxW
    assert float(built.sum()) == pytest.approx(1.00390625, rel=1e-6), "control: far from the converted 1.002"
    assert torch.allclose(t.JxW, built, rtol=1e-6, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_a_move_to_cuda():
    t = _triangles()
    jxw = t.JxW
    t.cuda()
    assert t.JxW.is_cuda and torch.equal(t.JxW.cpu(), jxw)
    with torch.no_grad():
        t.points.mul_(2)
    assert float(t.JxW.sum()) == pytest.approx(4.0)
    t.cpu()
    assert float(t.JxW.sum()) == pytest.approx(4.0)


# ---------------------------------------------------------------------------------------------------------------
# loads, copies and the keys of state_dict()
# ---------------------------------------------------------------------------------------------------------------
#: the keys of a triangle Transformation after each read, as on v0.3.0, v0.3.1 and before this change
KEYS = [
    ("cold", ["elements", "points"]),
    ("shape_val", ["_quadrature_q", "_quadrature_w", "_shape_val", "elements", "points"]),
    ("JxW", ["_jxw", "_quadrature_q", "_quadrature_w", "_shape_grad", "_shape_val", "elements", "points"]),
    ("jacobian", ["_jacobian", "_jxw", "_quadrature_q", "_quadrature_w", "_shape_grad", "_shape_val", "elements",
                  "points"]),
    ("facet_shape_val", ["_facet_shape_val", "_jacobian", "_jxw", "_quadrature_q", "_quadrature_w", "_shape_grad",
                         "_shape_val", "elements", "points"]),
    ("facet_shape_grad", ["_facet_cell_jacobian", "_facet_shape_grad", "_facet_shape_val", "_jacobian", "_jxw",
                          "_quadrature_q", "_quadrature_w", "_shape_grad", "_shape_val", "elements", "points"]),
    ("facet_jacobian", ["_facet_cell_jacobian", "_facet_jacobian", "_facet_shape_grad", "_facet_shape_val",
                        "_jacobian", "_jxw", "_quadrature_q", "_quadrature_w", "_shape_grad", "_shape_val",
                        "elements", "points"]),
    ("facet_normal", ["_facet_cell_jacobian", "_facet_jacobian", "_facet_normal", "_facet_shape_grad",
                      "_facet_shape_val", "_jacobian", "_jxw", "_quadrature_q", "_quadrature_w", "_shape_grad",
                      "_shape_val", "elements", "points"]),
    ("FxW", ["_facet_cell_jacobian", "_facet_jacobian", "_facet_normal", "_facet_shape_grad", "_facet_shape_val",
             "_jacobian", "_jxf", "_jxw", "_quadrature_q", "_quadrature_w", "_shape_grad", "_shape_val", "elements",
             "points"]),
]


# catches: a fix that drops, renames or adds buffers (saved models of earlier versions would not load strictly)
def test_the_keys_are_those_of_earlier_versions():
    t = _triangles()
    for read, keys in KEYS:
        if read != "cold":
            getattr(t, read)
        assert sorted(t.state_dict()) == keys, read
    full = sorted(t.state_dict())
    with torch.no_grad():
        t.points.mul_(2)
    assert sorted(t.state_dict()) == full, "a change keeps the buffers until they are computed again"
    for read in READS:
        _assert_fresh(t, read)
    assert sorted(t.state_dict()) == full
    t.load_state_dict(_triangles().state_dict(), strict=False)
    for read in READS:
        _assert_fresh(t, read)
    t.float()
    for read in READS:
        getattr(t, read)
    assert sorted(t.state_dict()) == full


def _at_moved_points(warm):
    t = _triangles(_square().points @ MOVE)
    if warm:
        for read in READS:
            getattr(t, read)
    return t


# the strict loads that work and fail as in earlier versions; every load serves the geometry of the loaded points
# catches (loaded=cold, into=warm, strict=False): the old geometry kept next to the loaded points
@pytest.mark.parametrize("loaded", ["cold", "warm"])
@pytest.mark.parametrize("into", ["cold", "warm"])
@pytest.mark.parametrize("strict", [True, False])
def test_loads(loaded, into, strict):
    state = _at_moved_points(loaded == "warm").state_dict()
    t = _triangles()
    if into == "warm":
        for read in READS:
            getattr(t, read)
    if strict and loaded != into:
        with pytest.raises(RuntimeError, match="Missing key" if loaded == "cold" else "Unexpected key"):
            t.load_state_dict(state, strict=strict)
        return
    t.load_state_dict(state, strict=strict)
    assert torch.equal(t.points, _square().points @ MOVE)
    for read in READS:
        _assert_fresh(t, read)


# catches: a load that puts other tensors in place (assign) or keeps the tensor and its version counter (swap mode
# with assign): neither moves the version of the held points past the label
@pytest.mark.parametrize("swap", [False, True])
def test_loads_with_assign(swap):
    t = _triangles()
    for read in READS:
        getattr(t, read)
    state = _at_moved_points(False).state_dict()
    previous = torch.__future__.get_swap_module_params_on_conversion()
    torch.__future__.set_swap_module_params_on_conversion(swap)
    try:
        t.load_state_dict(state, strict=False, assign=True)
    finally:
        torch.__future__.set_swap_module_params_on_conversion(previous)
    for read in READS:
        _assert_fresh(t, read)


def _copies():
    return {"copy": copy.copy, "deepcopy": copy.deepcopy, "pickle": lambda t: pickle.loads(pickle.dumps(t))}


# catches: a copy of a module whose points changed in place: the copied points start a version counter of their
# own, which can match the recorded number, next to the old geometry
@pytest.mark.parametrize("copier", list(_copies()))
def test_copies(copier):
    t = _triangles()
    for read in READS:
        getattr(t, read)
    with torch.no_grad():
        t.points.mul_(2)
        t.points.add_(0.0)                                        # version 2 here; the copy starts again
    other = _copies()[copier](t)
    for read in READS:
        _assert_fresh(other, read)
        _assert_fresh(t, read)
    if copier == "copy":                                          # what the shallow copy computes stays its own
        other.update_points(other.points @ MOVE)
        assert torch.equal(t.points, 2 * _square().points)
        _assert_fresh(t, "JxW")
        _assert_fresh(other, "JxW")


# catches: a pickle written by an earlier version serves its buffers by name: when its points had changed in
# place before it was written, the geometry is computed again here. Earlier versions pickled the module's
# attributes as nn.Module.__getstate__ gives them; the state is built here by hand from those of this module,
# without the attributes that this version adds.
@pytest.mark.parametrize("stale", [True, False])
def test_the_state_pickled_by_an_earlier_version(stale):
    t = _triangles()
    t.JxW, t.FxW
    if stale:
        with torch.no_grad():
            t.points.mul_(2)
    state = torch.nn.Module.__getstate__(t)
    for added in ("_computed_from", "_fresh"):
        state.pop(added, None)
    state["_buffers"] = dict(state["_buffers"])
    earlier = pickle.loads(pickle.dumps((Transformation, state)))
    module = earlier[0].__new__(earlier[0])
    module.__setstate__(earlier[1])                               # what unpickling does
    for read in ("JxW", "FxW", "shape_grad"):
        _assert_fresh(module, read)
