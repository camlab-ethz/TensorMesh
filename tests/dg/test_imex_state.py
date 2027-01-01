"""The freshness check of ``ImplicitDiffusion`` against objects that take the place of others.

``ImplicitDiffusion`` serves the operator it assembled while the law is unchanged: the same tensors and other
objects, the tensors at the same versions, the same settings. Its state names the objects by ``id()``, an address,
which a new object can take once the one it names is freed (the tensor that a new coefficient replaces): the
operator of the old coefficient was then served for the new one, a relative error of 0.5 in the Jacobian for a
diffusion changed from 0.1 to 0.2, whenever the allocator handed out the freed block again. The operator now holds
the objects its state names, so that no other object takes their addresses meanwhile, and compares them.

* A new tensor at the address of the one it replaced (forced where the allocator allows it), numbers assigned
  again and again (the path of the report), and what the operator holds and releases.
* The neighbours: in-place changes of a coefficient and of the points, ``load_state_dict`` (copying, and with
  ``assign=True``), casts (one that changes nothing keeps the operator), ``torch.func.functional_call`` with
  another coefficient (refused inside, served again after it), copies (``deepcopy``, pickling: refused, as before).
* Second names: one of a tensor or submodule of the law switched to another that the law holds (buffers, inference
  buffers, tied parameters, a partial ``load_state_dict(..., assign=True)``, child modules) is refused; one bound
  again to the same is served.
* Inference tensors, which have no version counter: compared bit for bit with copies of their bytes kept since
  construction, whatever their strides (one element or none with any stride), views (conjugated, negated), dtype
  (each that PyTorch has; quantized ones with their scales) or layout (strided, nested, sparse), and ones holding
  NaN; one on the meta device is not.
"""
import copy
import functools
import gc
import pickle
import weakref

import pytest
import torch

from tensormesh.dg import ImplicitDiffusion, LinearAdvection
from tensormesh.mesh import structured_box
from tensormesh.space import FunctionSpace

DT = torch.float64
H = 0.05


def make(diffusion):
    """Advection-diffusion with constant inflow on two by two squares, DG1, and its implicit part."""
    mesh = structured_box((0.0, 0.0), (1.0, 1.0), cells=(2, 2))
    law = LinearAdvection.from_space(FunctionSpace(mesh, "DG", 1), velocity=[1.0, 0.5], inflow=1.0,
                                     diffusion=diffusion)
    implicit = ImplicitDiffusion(law, backend="scipy")
    return law, implicit, law.project(lambda x: torch.cos(3 * x[..., 0] - x[..., 1]))


def refused(implicit, r):
    with pytest.raises(RuntimeError, match="law changed"):
        implicit.solve(0.0, H, r)


def served(implicit, r, law):
    """The stage solve of ``implicit`` is that of an operator assembled now."""
    expected = ImplicitDiffusion(law, backend="scipy").solve(0.0, H, r)
    assert torch.equal(implicit.solve(0.0, H, r), expected)


# catches: the operator of diffusion 0.1 served for 0.2, as the replaced tensor was freed and the new one got its
# address at the same version (0): the state compared ids and versions only
def test_a_new_tensor_at_the_address_of_the_one_it_replaced_is_seen():
    law, implicit, r = make(torch.full((), 0.1, dtype=DT))      # a tensor coefficient is kept as it is
    implicit.solve(0.0, H, r)
    address = id(law.diffusion)
    law.diffusion = torch.full((), 0.2, dtype=DT)               # the law held the only other reference
    keep = []
    for _ in range(2000):                                        # until a new tensor takes the freed address
        candidate = torch.full((), 0.2, dtype=DT)
        if id(candidate) == address:
            break
        keep.append(candidate)
    law.diffusion = candidate                                    # the same value either way
    refused(implicit, r)
    for name in ("matrix", "jacobian", "mass_matrix"):
        with pytest.raises(RuntimeError, match="law changed"):
            getattr(implicit, name)(H) if name == "matrix" else getattr(implicit, name)


# catches: the same through the numbers of the report, each stored as a new buffer: an assignment whose buffer
# took the address of the first one (freed by the second assignment) passed the check
def test_numbers_assigned_again_and_again_are_seen():
    law, implicit, r = make(0.1)
    keep = []
    for k in range(200):
        law.diffusion = 0.2 + 0.001 * (k % 3)
        keep.append(law.diffusion)
        refused(implicit, r)


# catches: an operator that names objects it does not hold (their addresses free for others), or that holds the
# objects of the law after it is gone
def test_the_operator_holds_what_it_names_and_releases_it_with_itself():
    law, implicit, r = make(torch.full((), 0.1, dtype=DT))
    replaced = weakref.ref(law.diffusion)
    law.diffusion = torch.full((), 0.2, dtype=DT)
    gc.collect()
    assert replaced() is not None, "the operator holds the tensor it was assembled with"
    refused(implicit, r)
    del implicit
    gc.collect()
    assert replaced() is None, "and releases it with itself"


def test_nothing_changed_keeps_the_operator():
    law, implicit, r = make(torch.full((), 0.1, dtype=DT))
    U = implicit.solve(0.0, H, r)
    law.rhs(r, 0.1), law.time_step(r), law.diffusive_rhs(r, 0.0)        # evaluations do not make it stale
    law.double(), law.to("cpu")                                          # casts that change nothing
    assert torch.equal(implicit.solve(0.0, H, r), U)
    served(implicit, r, law)


# catches: changes in place (the tensor stays, its version moves), and loads that copy into the tensors held or
# put others in their place
@pytest.mark.parametrize("change", ["in place", "points in place", "load", "load assign", "cast"])
def test_changes_of_the_tensors_held_are_seen(change):
    law, implicit, r = make(torch.nn.Parameter(torch.tensor(0.1, dtype=DT)))
    implicit.solve(0.0, H, r)
    if change == "in place":
        with torch.no_grad():
            law.diffusion.mul_(2)
    elif change == "points in place":
        with torch.no_grad():
            law.evaluator.points.mul_(1.01)
    elif change == "load":
        state = {k: v.clone() for k, v in law.state_dict().items()}
        law.load_state_dict(state)                                       # the same values, copied in place
    elif change == "load assign":
        law.load_state_dict({k: v.clone() for k, v in law.state_dict().items()}, assign=True)
    else:
        law.float()
    refused(implicit, r)


# catches: functional_call puts other tensors in the place of the law's for the call, and restores them after
def test_functional_call_with_another_coefficient():
    law, implicit, r = make(torch.nn.Parameter(torch.tensor(0.1, dtype=DT)))
    U = implicit.solve(0.0, H, r)

    class Call(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.law = law

        def forward(self):
            return implicit.solve(0.0, H, r)

    with pytest.raises(RuntimeError, match="law changed"):
        torch.func.functional_call(Call(), {"law.diffusion": torch.tensor(0.2, dtype=DT)}, ())
    assert torch.equal(implicit.solve(0.0, H, r), U), "the law's own tensors are back"


# catches: a copy that serves: it holds copies of the objects, its state names the originals, whose addresses
# other objects can take once they are freed. A copy is refused (as before), also once the originals are gone
@pytest.mark.parametrize("copier", ["deepcopy", "pickle"])
def test_a_copy_is_refused(copier):
    law, implicit, r = make(0.1)                                 # (before a solve: factorisations do not pickle)
    copied = copy.deepcopy(implicit) if copier == "deepcopy" else pickle.loads(pickle.dumps(implicit))
    del law, implicit
    gc.collect()
    refused(copied, r)


# catches: an inference tensor has no version counter, so an in-place change of it (under inference mode) went
# unseen: the operator of diffusion 0.1 was served for 0.2 (relative errors of 0.5 in the Jacobian, 0.44 in the stage
# matrix and 0.70 in the stage solve of the right-hand side here), and that of the points before for doubled x
# coordinates (0.5 in the mass matrix)
@pytest.mark.parametrize("change", ["coefficient", "points"])
def test_in_place_changes_of_inference_tensors_are_seen(change):
    with torch.inference_mode():
        coefficient = torch.tensor(0.1, dtype=DT)
    law, implicit, r = make(coefficient if change == "coefficient" else 0.1)
    if change == "points":
        with torch.inference_mode():
            points = law.evaluator.points.clone()
        law.update_points(points)
        implicit = ImplicitDiffusion(law, backend="scipy")
    target = law.diffusion if change == "coefficient" else law.evaluator.points
    assert target.is_inference(), "control: an inference tensor, without a version counter"
    served(implicit, r, law)                                     # unchanged values: served
    with torch.inference_mode():
        (target if change == "coefficient" else target[:, 0]).mul_(2)
    refused(implicit, r)
    for name in ("jacobian", "mass_matrix"):
        with pytest.raises(RuntimeError, match="law changed"):
            getattr(implicit, name)


def _inference_buffer(kind):
    with torch.inference_mode():
        if kind == "nan":
            return torch.tensor([float("nan"), 1.0], dtype=DT)
        if kind == "meta":
            return torch.empty(3, dtype=DT, device="meta")
        if kind == "nested":
            return torch.nested.nested_tensor([torch.ones(2, dtype=DT), torch.ones(3, dtype=DT)])
        eye = torch.eye(3, dtype=DT)
        return eye.to_sparse() if kind == "sparse coo" else eye.to_sparse_csr()


# catches: an unchanged inference tensor taken for a changed one where torch.equal cannot tell: a sparse buffer (no
# torch.equal for sparse tensors on the CPU) or one holding NaN (not equal to itself) made every use raise, also of an
# operator built again; a nested one too, and one on the meta device (it is not compared)
@pytest.mark.parametrize("kind", ["sparse coo", "sparse csr", "nan", "meta", "nested"])
@pytest.mark.filterwarnings("ignore:Sparse .* tensor support is in beta", "ignore:The PyTorch API of nested")
def test_unchanged_inference_tensors_are_served(kind):
    law, _, r = make(0.1)
    law.register_buffer("diagnostics", _inference_buffer(kind))
    assert law.diagnostics.is_inference(), "control: an inference tensor, without a version counter"
    implicit = ImplicitDiffusion(law, backend="scipy")
    served(implicit, r, law)
    served(implicit, r, law)


# catches: a comparison that works for unchanged sparse and NaN-holding inference tensors but misses their changes
@pytest.mark.parametrize("kind", ["sparse coo", "sparse csr", "nan"])
@pytest.mark.filterwarnings("ignore:Sparse .* tensor support is in beta")
def test_changes_of_sparse_and_nan_inference_tensors_are_seen(kind):
    law, _, r = make(0.1)
    law.register_buffer("diagnostics", _inference_buffer(kind))
    implicit = ImplicitDiffusion(law, backend="scipy")
    served(implicit, r, law)
    buffer = law.diagnostics
    with torch.inference_mode():
        values = buffer if kind == "nan" else buffer._values() if kind == "sparse coo" else buffer.values()
        values[-1] = 2.0                                         # the NaN stays
    refused(implicit, r)


def _numbers(n, dtype):
    """``n`` numbers of ``dtype``, none of them zero (True and False in turn for bool)."""
    x = torch.arange(1, n + 1, dtype=DT)
    if dtype == torch.bool:
        return x.remainder(2) == 1
    return (x + 0.5j * x).to(dtype) if dtype.is_complex else x.to(dtype)


def _other(value):
    return ~value if value.dtype == torch.bool else value + 1


def _change(index):
    """A change of the element at ``index``, or of the size of an empty tensor (``index`` None)."""
    def change(tensor):
        if index is None:
            tensor.resize_(1).fill_(1)
        else:
            tensor[index] = _other(tensor[index])
    return change


def _sparse(layout, dtype=None):
    """A sparse tensor of ``layout``: of a diagonal matrix of ``dtype`` (several values), or without ``dtype`` of one
    value (a 1 x 1 block) whose stride is 2, a column of a table."""
    blocked = layout in (torch.sparse_bsr, torch.sparse_bsc)
    if dtype is not None:
        return torch.diag(_numbers(4, dtype)).to_sparse(layout=layout, blocksize=(2, 2) if blocked else None)
    values = _numbers(2, DT).reshape(1, 1, 2)[..., ::2] if blocked else _numbers(2, DT).reshape(1, 2)[:, 0]
    if layout == torch.sparse_coo:
        return torch.sparse_coo_tensor(torch.tensor([[0], [1]]), values, (2, 2))
    return torch.sparse_compressed_tensor(torch.tensor([0, 1, 1]), torch.tensor([1]), values, (2, 2), layout=layout)


def _sparse_change(what):
    """A change of the first value, or of the first column index (row index for CSC and BSC), of a sparse tensor."""
    def change(tensor):
        if tensor.layout == torch.sparse_coo:
            values, indices = tensor._values(), tensor._indices()[1]
        else:
            values = tensor.values()
            compressed_rows = tensor.layout in (torch.sparse_csr, torch.sparse_bsr)
            indices = tensor.col_indices() if compressed_rows else tensor.row_indices()
        if what == "value":
            first = (0,) * values.ndim
            values[first] = _other(values[first])
        else:
            indices[0] = indices[0] ^ 1                          # another column (row): 0 and 1, 2 and 3 swap
    return change


def _quantized(values, dtype, scale=0.1):
    """A quantized tensor, or a skip where PyTorch has removed them (they are deprecated)."""
    if not hasattr(torch, "quantize_per_tensor") or not hasattr(torch, dtype):
        pytest.skip("no quantized tensors in this PyTorch")
    return torch.quantize_per_tensor(torch.tensor(values), scale, 0, getattr(torch, dtype))


def _per_channel(values, scales):
    """A tensor quantized per row, or a skip where PyTorch has removed them."""
    if not hasattr(torch, "quantize_per_channel"):
        pytest.skip("no quantized tensors in this PyTorch")
    return torch.quantize_per_channel(torch.tensor(values), torch.tensor(scales, dtype=DT),
                                      torch.zeros(len(scales), dtype=torch.int64), 0, torch.qint8)


def _nested(*tensors):
    return torch.nested.nested_tensor(list(tensors))


def _byte_dtypes():
    """``(dtype, itemsize)`` of each dtype of this PyTorch whose tensors a view of bytes makes, but the quantized ones
    (a view of bytes makes a tensor of their dtype without a scale; they have cases of their own)."""
    found = []
    for dtype in sorted({v for v in vars(torch).values() if isinstance(v, torch.dtype)}, key=str):
        if not str(dtype).startswith(("torch.qint", "torch.quint")):
            try:
                found.append((dtype, torch.empty(0, dtype=torch.uint8).view(dtype).element_size()))
            except RuntimeError:
                continue
    return found


def _from_bytes(dtype, itemsize, n):
    """``n`` elements of ``dtype`` made of the bytes 1, 2, 3, ... (``bool``: true, but of bytes other than 1 too)."""
    return torch.arange(1, 1 + n * itemsize, dtype=torch.uint8).view(dtype)


def _flip_a_bit(tensor):
    """A change of one bit of the first element of ``tensor``, through the bytes of its storage."""
    storage = torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(tensor.untyped_storage())
    storage[tensor.storage_offset() * tensor.element_size()] ^= 1


#: (name, a tensor of the dtype, the index of the element changed; None: an empty tensor grows to one element)
SHAPES = [
    ("0-dim", lambda d: _numbers(1, d).reshape(()), ()),
    ("one element, stride 0", lambda d: _numbers(1, d).expand(3)[:1], (0,)),
    ("one element, stride 1", lambda d: _numbers(2, d)[:1], (0,)),
    ("one element, stride 2", lambda d: _numbers(2, d).reshape(1, 2)[:, 0], (0,)),     # a column of a table
    ("empty", lambda d: _numbers(0, d), None),
    ("empty slice, stride 2", lambda d: _numbers(2, d)[2::2], None),
    ("stepped slice", lambda d: _numbers(12, d)[2::3], (1,)),
    ("transposed", lambda d: _numbers(6, d).reshape(2, 3).T, (0, 1)),
    ("expanded", lambda d: _numbers(1, d).expand(5), (0,)),
    ("every other column", lambda d: _numbers(12, d).reshape(3, 4)[:, ::2], (2, 1)),
    ("contiguous", lambda d: _numbers(6, d).reshape(2, 3), (1, 2)),
]
DTYPES = [torch.float32, torch.float64, torch.complex128, torch.bool, torch.int64]
MORE_DTYPES = [torch.float16, torch.bfloat16, torch.complex64, torch.int8, torch.uint8, torch.int32]
LAYOUTS = [torch.sparse_coo, torch.sparse_csr, torch.sparse_csc, torch.sparse_bsr, torch.sparse_bsc]
CASES = (
    [pytest.param(functools.partial(build, d), _change(index), id=f"{name}, {d}")
     for name, build, index in SHAPES for d in DTYPES]
    + [pytest.param(functools.partial(build, d), _change(index), id=f"{name}, {d}")
       for name, build, index in SHAPES if name in ("one element, stride 2", "stepped slice") for d in MORE_DTYPES]
    + [pytest.param(build, _change(index), id=name) for name, build, index in [
        ("conjugated", lambda: _numbers(4, torch.complex128).reshape(2, 2).conj(), (0, 1)),
        ("conjugated, complex64", lambda: _numbers(4, torch.complex64).conj(), (1,)),
        ("conjugated and transposed", lambda: _numbers(6, torch.complex128).reshape(2, 3).T.conj(), (2, 0)),
        ("negated (the imaginary part of a conjugated view)", lambda: _numbers(4, torch.complex128).conj().imag, (1,)),
        ("negated, float32", lambda: _numbers(4, torch.complex64).conj().imag, (0,))]]
    + [pytest.param(build, change, id=name) for name, build, change in [
        ("NaN kept, another element changed", lambda: torch.tensor([float("nan"), 1.0], dtype=DT),
         lambda t: t[1].fill_(2.0)),
        ("the payload of a NaN", lambda: torch.tensor([float("nan"), 1.0], dtype=DT),
         lambda t: t.view(torch.int64)[0].add_(1)),
        ("the sign of a zero", lambda: torch.zeros(2, dtype=DT), lambda t: t[0].neg_()),
        ("quantized, quint8", lambda: _quantized([0.1, 0.2, 0.3], "quint8"), lambda t: t.__setitem__(1, 0.5)),
        ("quantized, qint8", lambda: _quantized([-0.1, 0.2, 0.3], "qint8"), lambda t: t.__setitem__(1, 0.5)),
        ("quantized, a column", lambda: _quantized([[0.1, 0.9]], "quint8")[:, 0], lambda t: t.__setitem__(0, 0.5)),
        ("quantized, qint32", lambda: _quantized([-0.1, 0.2, 0.3], "qint32"), lambda t: t.__setitem__(1, 0.5)),
        ("quantized, another scale, the same integers", lambda: _quantized([0.1, 0.2, 0.3], "quint8"),
         lambda t: t.copy_(_quantized([0.2, 0.4, 0.6], "quint8", scale=0.2))),
        ("quantized per row, an element", lambda: _per_channel([[0.1, 0.2], [0.4, 0.6]], [0.1, 0.2]),
         lambda t: t.copy_(_per_channel([[0.1, 0.3], [0.4, 0.6]], [0.1, 0.2]))),
        ("quantized per row, other scales, the same integers",
         lambda: _per_channel([[0.1, 0.2], [0.4, 0.6]], [0.1, 0.2]),
         lambda t: t.copy_(_per_channel([[0.2, 0.4], [0.8, 1.2]], [0.2, 0.4])))]]
    + [pytest.param(build, change, id=name) for name, build, change in [
        ("nested, an element", lambda: _nested(_numbers(2, DT), _numbers(3, DT)),
         lambda t: t.unbind()[1][0].fill_(9.0)),
        ("nested, scaled", lambda: _nested(_numbers(2, DT), _numbers(3, DT)), lambda t: t.mul_(2)),
        ("nested, bool", lambda: _nested(_numbers(2, torch.bool), _numbers(1, torch.bool)),
         lambda t: t.unbind()[0][0].fill_(False))]]
    + [pytest.param(build, change, id=name) for name, build, change in [
        ("rows of stride 0", lambda: _numbers(4, DT).as_strided((2, 2), (0, 1)), _change((0, 1))),
        ("channels last", lambda: _numbers(8, DT).reshape(1, 2, 2, 2).to(memory_format=torch.channels_last),
         _change((0, 1, 0, 0))),
        ("an inference parameter", lambda: torch.nn.Parameter(_numbers(2, DT)), lambda t: t.data[0].fill_(3.0)),
        ("coo with dense values", lambda: torch.sparse_coo_tensor(torch.tensor([[0, 1]]), _numbers(4, DT).reshape(2, 2),
                                                                  (2, 2)), lambda t: t._values()[1, 0].fill_(9.0)),
        ("csr with int32 indices", lambda: torch.sparse_csr_tensor(torch.tensor([0, 1, 2], dtype=torch.int32),
                                                                   torch.tensor([0, 1], dtype=torch.int32),
                                                                   _numbers(2, DT), (2, 2)), _sparse_change("index")),
        ("batched csr", lambda: torch.stack([torch.eye(2, dtype=DT), 2 * torch.eye(2, dtype=DT)]).to_sparse_csr(),
         _sparse_change("value"))]]
    + [pytest.param(functools.partial(_sparse, layout), _sparse_change(what),
                    id=f"{str(layout)[13:]}, one value of stride 2, {what}")
       for layout in LAYOUTS for what in ("value", "index")]
    + [pytest.param(functools.partial(_sparse, layout, d), _sparse_change(what),
                    id=f"{str(layout)[13:]}, several values, {d}, {what}")
       for layout in LAYOUTS for d in (DT, torch.complex128, torch.bool) for what in ("value", "index")]
    + [pytest.param(functools.partial(build, d, k), _flip_a_bit, id=f"{name}, {d}, one bit")
       for name, build in [("contiguous", lambda d, k: _from_bytes(d, k, 6)),
                           ("one element, stride 2", lambda d, k: _from_bytes(d, k, 2).reshape(1, 2)[:, 0]),
                           ("stepped slice", lambda d, k: _from_bytes(d, k, 12)[2::3])]
       for d, k in _byte_dtypes()]
)


# catches: an inference tensor left out of the comparison, because its view as bytes raised (one element or none with
# a last stride other than 1, as a column of a one-row table; a nested one) or crashed (quantized), or compared
# wrongly (a copy of a bool tensor of bytes other than 0 and 1 has other bytes; the integers of a quantized tensor
# leave out its scale): each, held by the law as a buffer, must be served while unchanged and refused after a change
# of its contents: of one element, index, bit or scale in most cases, of more in some (an empty tensor grows to one
# element, an element of an expanded tensor is seen in several places, a nested tensor is scaled, both scales of a
# tensor quantized per row change)
@pytest.mark.parametrize("build, change", CASES)
@pytest.mark.filterwarnings("ignore:Sparse .* tensor support is in beta", "ignore:Sparse invariant checks",
                            "ignore:torch.quantize_per_tensor", "ignore:torch.quantize_per_channel",
                            "ignore:The PyTorch API of nested")
def test_every_strided_and_sparse_inference_tensor_is_compared(build, change):
    with torch.inference_mode():
        tensor = build()
    assert tensor.is_inference(), "control: an inference tensor, without a version counter"
    mesh = structured_box((0.0, 0.0), (1.0, 1.0), cells=(1, 1))
    law = LinearAdvection.from_space(FunctionSpace(mesh, "DG", 1), velocity=[1.0, 0.5], inflow=1.0, diffusion=0.1)
    law.register_buffer("probe", tensor)
    implicit = ImplicitDiffusion(law, backend="scipy")
    implicit.jacobian                                            # unchanged: served, also at the second check
    implicit.jacobian
    with torch.inference_mode():
        change(tensor)
    with pytest.raises(RuntimeError, match="law changed"):
        implicit.jacobian


class _MaterialColumn(LinearAdvection):
    """A diffusive flux scaled by ``material``, a buffer the law is given."""

    def viscous_flux(self, u, grad_u, x, t):
        return self.material * grad_u


# catches: the material of a law, a column of a one-row inference table (one element, stride 2), left out of the
# comparison: an in-place change of it served the old operator (the Jacobian off by 0.5, the stage matrix by 0.44,
# the stage solve of the right-hand side here by 0.70)
def test_an_inference_column_of_a_table_is_compared():
    mesh = structured_box((0.0, 0.0), (1.0, 1.0), cells=(2, 2))
    law = _MaterialColumn.from_space(FunctionSpace(mesh, "DG", 1), velocity=[1.0, 0.5], inflow=1.0, diffusion=0.1)
    with torch.inference_mode():
        table = torch.tensor([[0.1, 0.9]], dtype=DT)
    law.register_buffer("material", table[:, 0])
    assert law.material.stride() == (2,) and law.material.is_inference(), "control: one element of stride 2"
    implicit = ImplicitDiffusion(law, backend="scipy")
    r = law.project(lambda x: torch.cos(3 * x[..., 0] - x[..., 1]))
    served(implicit, r, law)
    with torch.inference_mode():
        law.material.fill_(0.2)
    refused(implicit, r)
    for name in ("matrix", "jacobian", "mass_matrix"):
        with pytest.raises(RuntimeError, match="law changed"):
            getattr(implicit, name)(H) if name == "matrix" else getattr(implicit, name)


class _Scale(torch.nn.Module):
    """``coefficient * grad``, a module of a coefficient."""

    def __init__(self, coefficient):
        super().__init__()
        self.register_buffer("coefficient", torch.tensor(coefficient, dtype=DT))

    def forward(self, grad):
        return self.coefficient * grad


class _MaterialModule(LinearAdvection):
    """A diffusive flux given by ``material``, a submodule the law is given."""

    def viscous_flux(self, u, grad_u, x, t):
        return self.material(grad_u)


ALIASES = ["buffers", "inference buffers", "tied parameters", "a partial load with assign=True", "child modules"]


def _aliased(kind):
    """A law whose diffusive flux is scaled by ``material``, a second name of its ``slow`` (0.1) beside ``fast``
    (0.2), its implicit part and a right-hand side."""
    mesh = structured_box((0.0, 0.0), (1.0, 1.0), cells=(2, 2))
    cls = _MaterialModule if kind == "child modules" else _MaterialColumn
    law = cls.from_space(FunctionSpace(mesh, "DG", 1), velocity=[1.0, 0.5], inflow=1.0, diffusion=0.1)
    if kind == "child modules":
        law.slow, law.fast = _Scale(0.1), _Scale(0.2)
        law.material = law.slow
    elif kind == "tied parameters":
        law.slow = torch.nn.Parameter(torch.tensor(0.1, dtype=DT))
        law.fast = torch.nn.Parameter(torch.tensor(0.2, dtype=DT))
        law.material = law.slow
    else:
        with torch.inference_mode(kind == "inference buffers"):
            slow, fast = torch.tensor(0.1, dtype=DT), torch.tensor(0.2, dtype=DT)
        law.register_buffer("slow", slow)
        law.register_buffer("fast", fast)
        law.register_buffer("material", law.slow)
    return law, ImplicitDiffusion(law, backend="scipy"), law.project(lambda x: torch.cos(3 * x[..., 0] - x[..., 1]))


def _bind(law, kind, value):
    """``material`` bound to ``value``: assigned, or loaded with ``assign=True`` (outside PyTorch's swap mode) with
    the description of the law's boundary groups, which a checkpoint of it holds."""
    if kind == "a partial load with assign=True":
        assert not torch.__future__.get_swap_module_params_on_conversion(), "control: the load assigns"
        law.load_state_dict({"material": value, "_extra_state": law.get_extra_state()}, assign=True, strict=False)
    else:
        law.material = value
    assert law.material is value, "control: the name is bound to the other tensor or module"


# catches: a second name of a tensor or submodule of the law switched to another one that the law holds went unseen
# (the named iterators skip a second name of one already named, so the state did not record it): the operator of
# the material 0.1 was served for 0.2 (relative errors of 0.5 in the Jacobian, 0.44 in the stage matrix, 0.70 in the
# stage solve of the right-hand side here)
@pytest.mark.parametrize("kind", ALIASES)
def test_a_name_switched_to_another_tensor_or_module_of_the_law_is_seen(kind):
    law, implicit, r = _aliased(kind)
    served(implicit, r, law)                                     # the names as they were: served
    before = implicit.solve(0.0, H, r)
    _bind(law, kind, law.fast)
    refused(implicit, r)
    for name in ("matrix", "jacobian", "mass_matrix"):
        with pytest.raises(RuntimeError, match="law changed"):
            getattr(implicit, name)(H) if name == "matrix" else getattr(implicit, name)
    fresh = ImplicitDiffusion(law, backend="scipy").solve(0.0, H, r)
    assert (fresh - before).norm() > 0.1 * fresh.norm(), "control: the switched name gives another solve (by 0.18)"


# catches: a name bound again to the tensor or submodule it names taken for a change: the operator is still served
@pytest.mark.parametrize("kind", ALIASES)
def test_a_name_bound_again_to_the_same_tensor_or_module_is_served(kind):
    law, implicit, r = _aliased(kind)
    implicit.solve(0.0, H, r)
    _bind(law, kind, law.slow)
    served(implicit, r, law)
