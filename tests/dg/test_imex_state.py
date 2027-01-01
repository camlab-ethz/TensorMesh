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
* Inference tensors, which have no version counter: compared bit for bit with copies kept since construction,
  sparse ones and ones holding NaN included; one that cannot be compared (on the meta device) is not compared.
"""
import copy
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
# unseen: the operator of diffusion 0.1 was served for 0.2 (a relative error of 0.5 in the Jacobian, 0.43 in a stage
# solve), and that of the points before for doubled x coordinates (0.5 in the mass matrix)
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
        eye = torch.eye(3, dtype=DT)
        return eye.to_sparse() if kind == "sparse coo" else eye.to_sparse_csr()


# catches: an unchanged inference tensor taken for a changed one where torch.equal cannot tell: a sparse buffer (no
# torch.equal for sparse tensors on the CPU) or one holding NaN (not equal to itself) made every use raise, also of an
# operator built again; one on the meta device too
@pytest.mark.parametrize("kind", ["sparse coo", "sparse csr", "nan", "meta"])
@pytest.mark.filterwarnings("ignore:Sparse CSR tensor support is in beta")
def test_unchanged_inference_tensors_are_served(kind):
    law, _, r = make(0.1)
    law.register_buffer("diagnostics", _inference_buffer(kind))
    assert law.diagnostics.is_inference(), "control: an inference tensor, without a version counter"
    implicit = ImplicitDiffusion(law, backend="scipy")
    served(implicit, r, law)
    served(implicit, r, law)


# catches: a comparison that works for unchanged sparse and NaN-holding inference tensors but misses their changes
@pytest.mark.parametrize("kind", ["sparse coo", "sparse csr", "nan"])
@pytest.mark.filterwarnings("ignore:Sparse CSR tensor support is in beta")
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
