"""White-box tests of :mod:`tensormesh.dg` and of ``load`` internals that the interface tests do not reach.

* ``load`` contracts through the grouping plans of the evaluators: one group,
  several groups in order, several groups reordered through the plan's
  ``order`` buffer (the inverse of ``inverse``), and no item at all, each
  against a reference from the materialised ``basis()`` tables.
* ``pull_value`` / ``pull_derivative`` are the transposes of ``push_value``
  / ``push_derivative`` for every mapping and derivative, with extra axes.
* ``P(q)`` is computed from the rules: the smallest order whose weights are
  all positive.
* The derived state of a law (mass factors, ``h``) is cached with the points
  tensor it belongs to, outside the module tree: never in the ``state_dict``,
  not written under inference mode or while the points require grad, never
  served after new points, an in-place change, a cast, a move or a load;
  ``deepcopy`` and pickling start without it. On meshes of order 1 the
  residual's evaluator serves the mass rule; on curved meshes the evaluator
  of the mass rule keeps no geometry between calls, and ``project`` and
  ``error`` keep no evaluator at all.
* The two mass paths (reference matrix and ``|det J|`` on meshes of order 1,
  a matrix per cell on curved meshes) agree on straight cells, also for a
  scalar discontinuous family in the sorted frame (several table rows).
* ``load_state_dict`` keeps the kind of every constant (buffer, parameter),
  with and without ``assign=True``, also across precisions; ``type`` keeps
  the index tensors; copies of evaluators recompute their geometry.
* Missing methods are detected on the class; the user functions are not
  called for empty groups; the default ``cell_speed`` passes unit
  coordinate directions of the shape of ``x``; boolean constants and
  results are rejected; ``conservative`` converts non-tensor arguments.
* Casts and moves leave every evaluator on one points tensor.
"""
import copy
import importlib.util
import itertools
import math
import os
import pickle

import meshio
import numpy as np
import pytest
import torch
import torch.nn as nn

from tensormesh import Mesh
from tensormesh.dg import CompressibleEuler, ConservationLaw, LinearAdvection
from tensormesh.dg import law as law_module
from tensormesh.element import Line, Tetrahedron, Triangle
from tensormesh.ode import SSPRK3
from tensormesh.space import FunctionSpace, SpaceAssembler, SpaceField
from tensormesh.space.families import DGFamily
from tensormesh.space.tables import Geometry, geometry, pull_derivative, pull_value, push_derivative, push_value

DT = torch.float64


def _close(a, b, tol=1e-12):
    err = (a - b).abs().max().item() if a.numel() else 0.0
    assert err <= tol * max(1.0, b.abs().max().item() if b.numel() else 0.0), err


def _grid(dim, n):
    ids, pts, cells = {}, [], []
    for v in itertools.product(range(n + 1), repeat=dim):
        ids[v] = len(pts)
        pts.append(tuple(c / n for c in v))
    for base in itertools.product(range(n), repeat=dim):
        if dim == 2:
            i, j = base
            a, b, c, d = ids[i, j], ids[i + 1, j], ids[i, j + 1], ids[i + 1, j + 1]
            cells += [[a, b, d], [a, d, c]]
            continue
        for axes in itertools.permutations(range(3)):
            v = list(base)
            tet = [ids[tuple(v)]]
            for ax in axes:
                v[ax] += 1
                tet.append(ids[tuple(v)])
            cells.append(tet)
    return np.array(pts, dtype=float), np.array(cells, dtype=np.int64)


def _mesh(dim, order=1, n=2, seed=0, curved=0.0):
    """Shuffled cells of both orientations on a sheared grid; mid-edge nodes appended (displaced if curved)."""
    rng = np.random.default_rng(seed)
    pts, cells = _grid(dim, n)
    cells = cells[rng.permutation(len(cells))]
    cells = np.array([c[rng.permutation(dim + 1)] for c in cells])
    coords = list(pts)
    if order == 2:
        element = Triangle if dim == 2 else Tetrahedron
        slots, _ = element.classify_nodes(2)
        edges = element.edge.tolist()
        mid, conn = {}, []
        for c in cells:
            row = []
            for kind, a, _ in slots:
                if kind == "vertex":
                    row.append(int(c[a]))
                    continue
                lo, hi = sorted((int(c[edges[a][0]]), int(c[edges[a][1]])))
                if (lo, hi) not in mid:
                    mid[lo, hi] = len(coords)
                    coords.append(0.5 * (pts[lo] + pts[hi]) + rng.normal(size=dim) * curved / n)
                row.append(mid[lo, hi])
            conn.append(row)
        cells = np.array(conn, dtype=np.int64)
        etype = "triangle6" if dim == 2 else "tetra10"
    else:
        etype = "triangle" if dim == 2 else "tetra"
    A = np.eye(dim)
    A[0, 1] = 0.4
    A[-1, 0] = -0.2
    return Mesh(meshio.Mesh(points=np.array(coords) @ A.T, cells=[(etype, cells)]))


class _SortedDG(DGFamily):
    """The nodal DG basis defined on the sorted reference cell (several table rows); not registered."""
    name = "DG-sorted-test"
    frame = "sorted"


class _Scalar(ConservationLaw):
    components = 1

    def __post_init__(self):
        self.calls = {"boundary_state": 0, "max_speed": 0}

    def flux(self, u, x, t):
        return u[..., None] * x[..., None, :]

    def max_speed(self, u, n, x, t):
        self.calls["max_speed"] += 1
        return (x * n).sum(-1).abs()

    def boundary_state(self, name, u, n, x, t):
        self.calls["boundary_state"] += 1
        return torch.zeros((), dtype=u.dtype)


def _reference_load(evaluator, side, w, g):
    """``load`` from the materialised tables and ``cell_dofs`` (index_add of the local contributions)."""
    V = evaluator.space
    if side is None:
        tables, rows = evaluator.basis(), evaluator.cell_dofs
    else:
        tables, rows = evaluator.basis(side), evaluator.cell_dofs(side)

    def contract(table, data, shape):
        if shape:
            return torch.einsum("nqid,bnqd->bni", table, data)
        return torch.einsum("nqi,bnq->bni", table, data)
    local = contract(tables["value"], w, V.value_shape) + contract(tables[V.derivative], g, V.derivative_shape)
    out = torch.zeros(w.shape[0], V.n_dofs, dtype=w.dtype)
    return out.index_add(1, rows.reshape(-1), local.reshape(w.shape[0], -1))


# ----------------------------------------------------------------------------
# load through the grouping plans
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("family,degree", [("N1curl", 1), ("RT", 1), ("DG", 2)])
def test_load_grouping_paths(family, degree):
    mesh = _mesh(3, order=1, n=2, seed=3)
    ent = mesh.entities
    V = FunctionSpace(mesh, family, degree)
    gen = torch.Generator().manual_seed(1)
    ev = V.evaluator(2)
    name, groups, reorder = ev._plans["cells"]
    assert (len(groups) > 1 and reorder) == (V.frame == "sorted")
    if reorder:
        order, inverse = ev._buffers["_cells_order"], ev._buffers["_cells_inverse"]
        assert torch.equal(order[inverse], torch.arange(order.shape[0]))
    shuffled = ent.interior_facets[torch.randperm(ent.interior_facets.shape[0], generator=gen)]
    by_code = shuffled[torch.argsort(ent.facet_embed[shuffled, 0], stable=True)]
    codes = ent.facet_embed[ent.interior_facets, 0]
    one_code = ent.interior_facets[codes == torch.mode(codes).values]
    cases = [(ev, None)]
    for facets in (shuffled, by_code, one_code, torch.zeros(0, dtype=torch.long)):
        tr = V.trace(facets, 2)
        cases += [(tr, "minus"), (tr, "plus")]
    plans = set()
    for evaluator, side in cases:
        prefix = "cells" if side is None else f"dofs_{side}"
        _, groups, reorder = evaluator._plans[prefix]
        plans.add((min(len(groups), 2), reorder))
        u = torch.zeros(V.n_dofs, dtype=DT)
        val = evaluator.value(u) if side is None else evaluator.value(u, side)
        der = getattr(evaluator, V.derivative)(u) if side is None else getattr(evaluator, V.derivative)(u, side)
        w = torch.randn((2,) + tuple(val.shape), generator=gen, dtype=DT)
        g = torch.randn((2,) + tuple(der.shape), generator=gen, dtype=DT)
        got = evaluator.load(value=w, derivative=g) if side is None else evaluator.load(side, value=w,
                                                                                         derivative=g)
        _close(got, _reference_load(evaluator, side, w, g), 1e-12)
    expected = {(0, False), (1, False), (2, False)} if V.frame == "mesh" else {(0, False), (2, True)}
    assert expected <= plans, plans


# ----------------------------------------------------------------------------
# quadrature orders
# ----------------------------------------------------------------------------
def test_positive_order_from_the_rules():
    for element in (Line, Triangle, Tetrahedron):
        for q in range(1, 13):
            order = law_module._positive_order(element, q)
            w, _ = element.get_quadrature(order, DT)
            assert order >= q and bool((w > 0).all())
            for smaller in range(q, order):
                w, _ = element.get_quadrature(smaller, DT)
                assert not bool((w > 0).all())
    assert [law_module._positive_order(Triangle, q) for q in range(1, 11)] == [1, 2, 4, 4, 5, 6, 8, 8, 9, 10]
    assert [law_module._positive_order(Tetrahedron, q) for q in range(1, 11)] == [1, 2, 5, 5, 5, 6, 7, 8, 9, 10]
    assert law_module._positive_order(Line, 0) == 1


# ----------------------------------------------------------------------------
# derived state
# ----------------------------------------------------------------------------
def _geometry_of(evaluator):
    """The names of all geometry ``evaluator`` keeps in its memo, of whatever tensors."""
    return set(evaluator._memo.values)


def _euler_state(V, dim, seed=0):
    gen = torch.Generator().manual_seed(seed)
    rho = 1 + 0.1 * torch.rand(V.n_dofs, generator=gen, dtype=DT)
    v = 0.1 * torch.rand(V.n_dofs, dim, generator=gen, dtype=DT)
    return CompressibleEuler.conservative(rho, v, torch.ones(V.n_dofs, dtype=DT))


def test_derived_state_on_curved_meshes():
    mesh = _mesh(2, order=2, n=2, seed=4, curved=0.1)
    V = FunctionSpace(mesh, "DG", 1)
    law = LinearAdvection.from_space(V, [1.0, 0.5])
    assert law.mass_order != law.quadrature_order
    u = torch.randn(V.n_dofs, 1, generator=torch.Generator().manual_seed(2), dtype=DT)
    keys = set(law.state_dict())
    law.rhs(u), law.mass(u), law.h, law.integral(u)
    assert set(law._derived) == {"mass", "mass_inverse", "h"}
    mass_rule = law._aux[law.mass_order]
    assert list(law._aux) == [law.mass_order] and not any(m is mass_rule for m in law.modules())
    assert not _geometry_of(mass_rule) and mass_rule.points is law.evaluator.points    # no geometry kept
    law.project(lambda x: x[..., 0]), law.error(u, lambda x: x[..., 0])
    assert list(law._aux) == [law.mass_order]                 # project and error keep no evaluator
    assert set(law.state_dict()) == keys
    # served for the same points tensor, never after other points or an in-place change
    factor = law._derived["mass_inverse"][2]
    law.update_points(law.evaluator.points)
    assert law._derived_get("mass_inverse") is factor
    law.update_points(mesh.points.clone())
    assert law._derived_get("mass_inverse") is None and law._derived == {}
    reference = law.rhs(u)
    with torch.no_grad():
        law.evaluator.points.mul_(1.5)                         # no call in between
    fresh = LinearAdvection.from_space(V, [1.0, 0.5])
    fresh.update_points(law.evaluator.points.clone())
    _close(law.rhs(u), fresh.rhs(u), 1e-13)
    _close(law.h, fresh.h, 1e-13)
    assert not torch.allclose(law.rhs(u), reference)
    # casts and moves drop it; loads make it stale
    law.float()
    assert law._derived == {} and law._aux == {}
    law.double()
    law.update_points(mesh.points)
    before = law.rhs(u)
    state = {k: (v * 2.0 if k.endswith("points") else v.clone()) for k, v in law.state_dict().items()}
    moved = LinearAdvection.from_space(V, [1.0, 0.5])
    moved.update_points(mesh.points * 2.0)
    for assign in (False, True):
        law.update_points(mesh.points)
        law.rhs(u)
        law.load_state_dict({k: v.clone() for k, v in state.items()}, assign=assign)
        _close(law.rhs(u), moved.rhs(u), 1e-13)
        _close(law.h, moved.h, 1e-13)
    law.update_points(mesh.points)
    _close(law.rhs(u), before, 1e-13)
    # not written under inference mode, nor while the points require grad with grad mode on
    law.update_points(mesh.points.clone())
    with torch.inference_mode():
        law.rhs(u), law.h
    assert law._derived == {}
    p = mesh.points.clone().requires_grad_()
    law.update_points(p)
    law.rhs(u).sum().backward()
    assert law._derived == {} and p.grad is not None
    with torch.no_grad():
        law.rhs(u)
    assert "mass_inverse" in law._derived
    assert law._derived_get("mass_inverse") is None           # not served while grad mode is on
    # deepcopy and pickling start without derived state
    for other in (copy.deepcopy(law), pickle.loads(pickle.dumps(law))):
        assert other._aux == {} and other._reference == {} and other._derived == {}
        _close(other.rhs(u).detach(), law.rhs(u).detach(), 1e-13)


def test_derived_state_on_straight_meshes():
    V = FunctionSpace(_mesh(3, order=1, n=1, seed=5), "DG", 2)
    law = CompressibleEuler.from_space(V, conditions={"boundary": "wall"})
    assert law.mass_order == law.quadrature_order
    u = _euler_state(V, 3)
    law.rhs(u), law.mass(u), law.h, law.integral(u), law.time_step(u)
    law.project(lambda x: u[0].expand(*x.shape[:-1], 5)), law.error(u, lambda x: u[0].expand(*x.shape[:-1], 5))
    assert law._aux == {} and set(law._derived) == {"abs_det", "h"}   # the residual's evaluator serves
    # a cell rule below the mass rule: still no second evaluator on a mesh of order 1
    low = CompressibleEuler.from_space(V, conditions={"boundary": "wall"}, quadrature_order=1)
    assert low.mass_order > low.quadrature_order
    _close(low.mass(u), law.mass(u), 1e-13)
    _close(low.mass_inverse(u), law.mass_inverse(u), 1e-12)
    _close(low.integral(u), law.integral(u), 1e-13)
    _close(low.h, law.h, 1e-13)
    assert low._aux == {}
    # the integral on a mesh of order 1 against quadrature at the mass rule
    ev = V.evaluator(law.mass_order)
    _close(law.integral(u), (ev.value(u.T) * ev.JxW).sum((-2, -1)), 1e-13)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("family", [DGFamily(), _SortedDG()])
def test_mass_paths_agree(dim, family):
    gen = torch.Generator().manual_seed(dim)
    straight, quadratic = _mesh(dim, order=1, seed=5), _mesh(dim, order=2, seed=5)
    for degree in (0, 1, 2):
        V1, V2 = FunctionSpace(straight, family, degree), FunctionSpace(quadratic, family, degree)
        l1 = LinearAdvection.from_space(V1, [1.0] * dim)
        l2 = LinearAdvection.from_space(V2, [1.0] * dim)
        assert l1._affine and not l2._affine
        u = torch.randn(2, V1.n_dofs, 1, generator=gen, dtype=DT)
        _close(l2.mass(u), l1.mass(u), 1e-12)
        _close(l2.mass_inverse(u), l1.mass_inverse(u), 1e-10)
        _close(l1.mass_inverse(l1.mass(u)), u, 1e-11)

        class Mass(SpaceAssembler):
            fields = [SpaceField(trial="u", test="v")]

            def forward(self, u, v):
                return u * v
        for law, V in ((l1, V1), (l2, V2)):
            K = Mass.from_spaces({"u": V}, quadrature_order=law.mass_order)()
            M = torch.sparse_coo_tensor(torch.stack([K.row_indices, K.col_indices]), K.values,
                                        tuple(K.shape)).to_dense()
            _close(law.mass(u)[..., 0], u[..., 0] @ M.T, 1e-12)


# ----------------------------------------------------------------------------
# user functions
# ----------------------------------------------------------------------------
def test_override_detection_and_calls():
    mesh = _mesh(2, n=2, seed=6)
    V = FunctionSpace(mesh, "DG", 1)
    ent = mesh.entities
    b = ent.boundary_facets
    law = _Scalar.from_space(V, boundary={"all": b, "none": []})
    assert law._overrides("flux") and law._overrides("max_speed") and law._overrides("boundary_state")
    assert not law._overrides("numerical_flux") and not law._overrides("boundary_flux")
    assert not law._overrides("cell_speed") and not law._overrides("source")
    law.numerical_flux = lambda *args: None                    # instance attributes are ignored
    assert not law._overrides("numerical_flux")
    del law.numerical_flux
    euler = CompressibleEuler.from_space(V, boundary={"all": b, "none": []},
                                         conditions={"all": "wall", "none": "wall"})
    assert all(euler._overrides(name) for name in ("flux", "max_speed", "numerical_flux", "cell_speed",
                                                     "boundary_state"))
    u = torch.randn(V.n_dofs, 1, generator=torch.Generator().manual_seed(3), dtype=DT)
    law.residual(u)
    assert law.calls["boundary_state"] == 1                    # the empty group is skipped
    law.calls["max_speed"] = 0
    seen = []
    original = law.max_speed

    def spy(u, n, x, t):
        seen.append(n.clone())
        return original(u, n, x, t)
    law.max_speed = spy                                        # instance attribute: called through self
    law.cell_speed(law._at_cells(u), law.evaluator.x, torch.tensor(0.0, dtype=DT))
    assert len(seen) == 2 and all(n.shape == law.evaluator.x.shape for n in seen)
    for d, n in enumerate(seen):
        assert torch.equal(n, torch.nn.functional.one_hot(torch.full(n.shape[:-1], d), 2).to(DT))
    del law.max_speed
    with pytest.raises(ValueError, match="_Scalar.flux"):
        law._full("flux", torch.zeros(3), (2,))
    with pytest.raises(ValueError, match="_Scalar.source"):
        law._broadcast("source", torch.zeros(3), (4, 2))
    assert law._broadcast("source", 1.5, (4, 2)).shape == (4, 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_derived_state_follows_a_move():
    mesh = _mesh(2, order=2, n=2, seed=8, curved=0.1)
    V = FunctionSpace(mesh, "DG", 2)
    law = CompressibleEuler.from_space(V, riemann="hllc", conditions={"boundary": "wall"})
    gen = torch.Generator().manual_seed(5)
    rho = 1 + 0.1 * torch.rand(V.n_dofs, generator=gen, dtype=DT)
    u = CompressibleEuler.conservative(rho, 0.2 * torch.rand(V.n_dofs, 2, generator=gen, dtype=DT), rho)
    reference = law.rhs(u)
    law.cuda()
    assert law._aux == {} and all(e.points is law.evaluator.points for e in law._all_evaluators())
    _close(law.rhs(u.cuda()).cpu(), reference, 1e-12)
    mass_rule = law._aux[law.mass_order]
    assert mass_rule.device.type == "cuda" and mass_rule.points is law.evaluator.points
    assert not _geometry_of(mass_rule) and law._derived["mass_inverse"][2].device.type == "cuda"
    law.cpu()
    assert law._aux == {} and law._derived == {}
    _close(law.rhs(u), reference, 1e-13)


def test_casts_keep_one_points_tensor():
    mesh = _mesh(3, order=1, n=1, seed=7)
    V = FunctionSpace(mesh, "DG", 1)
    b = mesh.entities.boundary_facets
    law = CompressibleEuler.from_space(V, boundary={"a": b[:4], "b": b[4:]}, conditions={"a": "wall", "b": "wall"})
    for cast in (law.float, law.double, lambda: law.to(torch.float32), lambda: law.to(DT)):
        cast()
        evaluators = law._all_evaluators()
        assert len(evaluators) == 4 and all(e.points is evaluators[0].points for e in evaluators)
        assert law.gamma.dtype == law.dtype
    assert torch.equal(law.evaluator.points, mesh.points.float().double())


# ----------------------------------------------------------------------------
# loads, type, copies
# ----------------------------------------------------------------------------
def _kinds(law, names):
    return {name: ("parameter" if name in law._parameters else "buffer" if name in law._buffers
                   else "plain" if name in law.__dict__ else "absent") for name in names}


@pytest.mark.parametrize("assign", [False, True])
def test_load_keeps_the_kind_of_constants(assign):
    V = FunctionSpace(_mesh(2, n=2, seed=6), "DG", 1)
    state0 = [1.0, 0.1, 0.0, 2.5]
    cases = [
        (lambda: CompressibleEuler.from_space(V, gamma=1.4, conditions={"boundary": state0}),
         ("gamma", "_condition_0")),
        (lambda: CompressibleEuler.from_space(V, gamma=nn.Parameter(torch.tensor(1.4, dtype=DT)),
                                              conditions={"boundary": nn.Parameter(torch.tensor(state0, dtype=DT))}),
         ("gamma", "_condition_0")),
        (lambda: CompressibleEuler.from_space(V, gamma=torch.tensor(1.4, dtype=DT), conditions={"boundary": "wall"}),
         ("gamma",)),
        (lambda: LinearAdvection.from_space(V, [1.0, 0.5], inflow=0.3), ("velocity", "inflow")),
        (lambda: LinearAdvection.from_space(V, nn.Parameter(torch.tensor([1.0, 0.5], dtype=DT)), inflow=0.3),
         ("velocity", "inflow")),
    ]
    for make, names in cases:
        law = make()
        expected, keys = _kinds(law, names), set(law.state_dict())
        for state in (copy.deepcopy(law.state_dict()), {k: v.float() for k, v in law.state_dict().items()}):
            law = make()
            law.load_state_dict(copy.deepcopy(state), assign=assign)
            law.load_state_dict(copy.deepcopy(state), assign=assign)        # a second load
            assert _kinds(law, names) == expected and set(law.state_dict()) == keys
            dtype = state["evaluator.points"].dtype if assign else DT
            assert law.dtype == dtype
            assert all(getattr(law, n).dtype == dtype for n in names if expected[n] != "plain")
            law.float()
            assert all(getattr(law, n).dtype == torch.float32 for n in names if expected[n] != "plain")
            law.double()
            assert _kinds(law, names) == expected and set(law.state_dict()) == keys


def test_type_keeps_index_tensors():
    mesh = _mesh(2, order=2, n=2, seed=7, curved=0.1)
    V = FunctionSpace(mesh, "DG", 1)
    law = CompressibleEuler.from_space(V, conditions={"boundary": "wall"})
    u = _euler_state(V, 2)
    reference = law.rhs(u)
    assert law.type(torch.float32) is law
    assert law.dtype == torch.float32 and law.gamma.dtype == torch.float32
    for evaluator in law._all_evaluators():
        assert all(not b.is_floating_point() for name, b in evaluator._buffers.items() if name != "points")
    _close(law.rhs(u.float()).double(), reference, 1e-4)
    law.type(torch.complex128)                                  # the state stays real
    assert law.dtype == DT and not law.evaluator.points.is_complex()
    for bad in (torch.int64, torch.bool, "torch.FloatTensor"):
        with pytest.raises(ValueError):
            law.type(bad)


# catches: derived state of a law (mass factors, h) or the cached geometry beneath it served for other
# points when torch.func.functional_call is given all named buffers of the law, twice (the points go in
# and come back, the geometry kept for the points held stays): the right-hand side inside each call is
# that of the law at the points given, and after the calls that of the points held.
def test_derived_state_under_functional_call():
    mesh = _mesh(2, order=2, n=2, seed=5, curved=0.1)
    law = LinearAdvection.from_space(FunctionSpace(mesh, "DG", 1), [1.0, 0.5])
    u = torch.randn(law.n_dofs, 1, generator=torch.Generator().manual_seed(2), dtype=DT)
    other = 1.5 * law.evaluator.points.detach()
    reference = LinearAdvection.from_space(FunctionSpace(mesh, "DG", 1), [1.0, 0.5])
    reference.update_points(other.clone())
    expected, before = reference.rhs(u), law.rhs(u)

    class Rhs(nn.Module):
        def __init__(self):
            super().__init__()
            self.law = law

        def forward(self):
            return self.law.rhs(u)

    run = Rhs()
    for _ in range(2):
        given = {**dict(run.named_buffers()), "law.evaluator.points": other}
        _close(torch.func.functional_call(run, given, (), strict=True), expected)
    _close(law.rhs(u), before)


# catches: buffers of a law added or emptied by a right-hand side, also under inference mode (which reads
# the geometry without storing it), after a call given a copy of all named buffers of the law, other
# points and another velocity: a name that leaves the module or joins it makes the same dictionary fail
# in the next strict call ("Unexpected key(s)", "Missing key(s)").
@pytest.mark.parametrize("inference", [False, True], ids=["ordinary-rhs", "inference-rhs"])
def test_one_dictionary_given_to_two_strict_calls_of_a_law(inference):
    mesh = _mesh(2, order=2, n=2, seed=5, curved=0.1)
    law = LinearAdvection.from_space(FunctionSpace(mesh, "DG", 1), [1.0, 0.5])
    u = torch.randn(law.n_dofs, 1, generator=torch.Generator().manual_seed(2), dtype=DT)
    other = 1.5 * law.evaluator.points.detach()
    reference = LinearAdvection.from_space(FunctionSpace(mesh, "DG", 1), [2.0, 1.0])
    reference.update_points(other.clone())
    expected, before = reference.rhs(u), law.rhs(u)

    class Rhs(nn.Module):
        def __init__(self):
            super().__init__()
            self.law = law

        def forward(self):
            return self.law.rhs(u)

    run = Rhs()
    given = {name: value.clone() for name, value in run.named_buffers()}
    given["law.evaluator.points"], given["law.velocity"] = other, 2 * given["law.velocity"]
    for _ in range(2):
        _close(torch.func.functional_call(run, given, (), strict=True), expected)
        with torch.inference_mode(inference):
            _close(law.rhs(u), before)


# catches: a use of a law that adds buffers to its evaluators or removes some (the geometry they read):
# the names a law has when it is built stay through right-hand sides, under inference mode, calls with
# other points and update_points, so that the names collected at any time serve a strict call.
def test_no_use_changes_the_named_buffers_of_a_law():
    mesh = _mesh(2, order=2, n=2, seed=5, curved=0.1)
    law = LinearAdvection.from_space(FunctionSpace(mesh, "DG", 1), [1.0, 0.5])
    u = torch.randn(law.n_dofs, 1, generator=torch.Generator().manual_seed(2), dtype=DT)
    names = sorted(name for name, _ in law.named_buffers())
    other = law.evaluator.points.detach() * torch.tensor([2.0, 1.5], dtype=DT)

    class Rhs(nn.Module):
        def __init__(self):
            super().__init__()
            self.law = law

        def forward(self):
            return self.law.rhs(u)

    run = Rhs()
    uses = {"a right-hand side": lambda: law.rhs(u), "the geometry": lambda: (law.evaluator.x, law.interior.FxW),
            "an inference pass": lambda: _under_inference(lambda: law.rhs(u)),
            "a call with other points": lambda: torch.func.functional_call(run, {"law.evaluator.points": other}, ()),
            "a strict call": lambda: torch.func.functional_call(
                run, {**dict(run.named_buffers()), "law.evaluator.points": other}, (), strict=True),
            "update_points": lambda: (law.update_points(other.clone()), law.rhs(u))}
    for use, fn in uses.items():
        fn()
        assert sorted(name for name, _ in law.named_buffers()) == names, "the named buffers changed: %s" % use


def _under_inference(fn):
    with torch.inference_mode():
        fn()


# catches: geometry a fresh law read once (as a check while it is built does) served inside its first
# call with other points, given all named buffers (strict) or the points alone: the right-hand side of
# the call is that of a law built on those points, and the read changed no name.
@pytest.mark.parametrize("strict", [True, False])
def test_a_law_read_once_before_its_first_call_with_other_points(strict):
    mesh = _mesh(2, order=2, n=2, seed=5, curved=0.1)
    law = LinearAdvection.from_space(FunctionSpace(mesh, "DG", 1), [1.0, 0.5])
    names = sorted(name for name, _ in law.named_buffers())
    _ = law.evaluator.JxW, law.interior.normal, [trace.normal for trace in law._boundary_traces]
    assert sorted(name for name, _ in law.named_buffers()) == names, "control: the read changed no name"
    u = torch.randn(law.n_dofs, 1, generator=torch.Generator().manual_seed(2), dtype=DT)
    other = law.evaluator.points.detach() * torch.tensor([2.0, 1.5], dtype=DT)
    reference = LinearAdvection.from_space(FunctionSpace(mesh, "DG", 1), [1.0, 0.5])
    reference.update_points(other.clone())

    class Rhs(nn.Module):
        def __init__(self):
            super().__init__()
            self.law = law

        def forward(self):
            return self.law.rhs(u)

    run = Rhs()
    given = {**dict(run.named_buffers()), "law.evaluator.points": other} if strict else {"law.evaluator.points": other}
    _close(torch.func.functional_call(run, given, (), strict=strict), reference.rhs(u))
    built = LinearAdvection.from_space(FunctionSpace(mesh, "DG", 1), [1.0, 0.5])
    _close(law.rhs(u), built.rhs(u))


def test_copies_recompute_geometry():
    """A copy whose points start with the version recorded before an in-place change recomputes its geometry."""
    mesh = _mesh(2, order=2, n=2, seed=9, curved=0.1)
    V = FunctionSpace(mesh, "RT", 1)
    copiers = {"deepcopy": copy.deepcopy, "pickle": lambda m: pickle.loads(pickle.dumps(m))}
    for name, copier in copiers.items():
        for make in (lambda: V.evaluator(2), lambda: V.trace(mesh.entities.interior_facets, 2)):
            version = copier(make()).points._version            # the version counter a copy starts with
            ev = make()
            p = mesh.points.clone()
            ev.update_points(p)
            with torch.no_grad():
                for _ in range(version):
                    p.add_(0.0)
            before = ev.x.clone()                                # cached at the version a copy will have
            assert ev._cached_geometry() == ("x",) and ev._memo.version == version
            with torch.no_grad():
                p.add_(1.0)
            other = copier(ev)
            assert not _geometry_of(other)
            _close(other.x, before + 1.0, 1e-13)
        law_version = copier(LinearAdvection.from_space(FunctionSpace(mesh, "DG", 1), [1.0, 0.5])).evaluator.points._version
        law = LinearAdvection.from_space(FunctionSpace(mesh, "DG", 1), [1.0, 0.5])
        u = torch.randn(law.n_dofs, 1, generator=torch.Generator().manual_seed(1), dtype=DT)
        p = mesh.points.clone()
        law.update_points(p)
        with torch.no_grad():
            for _ in range(law_version):
                p.add_(0.0)
        law.rhs(u)
        with torch.no_grad():
            p.mul_(1.5)
        fresh = LinearAdvection.from_space(FunctionSpace(mesh, "DG", 1), [1.0, 0.5])
        fresh.update_points(p.clone())
        _close(copier(law).rhs(u), fresh.rhs(u), 1e-13)


# ----------------------------------------------------------------------------
# validation, conversions, the pull-backs, the tableau pattern, the example
# ----------------------------------------------------------------------------
def test_boolean_constants_and_results():
    V = FunctionSpace(_mesh(2, n=2, seed=10), "DG", 1)
    u = torch.randn(V.n_dofs, 1, generator=torch.Generator().manual_seed(2), dtype=DT)
    for velocity, inflow in (([True, False], None), (torch.tensor([True, False]), None), (np.array([True, False]), None),
                             ([1.0, 0.0], True), ([1.0, 0.0], torch.tensor(True)), ([1.0, 0.0], np.bool_(True))):
        with pytest.raises(TypeError):
            LinearAdvection.from_space(V, velocity, inflow=inflow)
    for gamma, condition in ((True, "wall"), (1.4, [True, False, True, True])):
        with pytest.raises(TypeError):
            CompressibleEuler.from_space(V, gamma=gamma, conditions={"boundary": condition})
    for law in (LinearAdvection.from_space(V, [1.0, 0.0], inflow=lambda x, t: x[..., 0] > 0.5),
                LinearAdvection.from_space(V, [1.0, 0.0], inflow=lambda x, t: True),
                LinearAdvection.from_space(V, lambda x, t: x > 0.5)):
        with pytest.raises(TypeError):
            law.rhs(u)
    law = LinearAdvection.from_space(V, [1.0, 0.0])
    with pytest.raises(TypeError):
        law.velocity = [True, False]
    assert torch.equal(law.velocity, torch.tensor([1.0, 0.0], dtype=DT))     # unchanged
    for cfl, error in ((torch.tensor(True), TypeError), (torch.tensor(0.5 + 0j), TypeError), (True, TypeError),
                       (0.5j, TypeError), (torch.tensor([0.5]), ValueError), (0.0, ValueError)):
        with pytest.raises(error):
            law.time_step(u, cfl=cfl)
    with pytest.raises(TypeError, match="_real|real numeric"):
        law._broadcast("source", torch.ones(2, dtype=torch.complex128), (2,))


def test_space_layout_errors_are_value_errors():
    V = FunctionSpace(_mesh(2, n=2, seed=11), "DG", 1)
    V.n_dofs += 1                                               # not E * nb
    with pytest.raises(ValueError):
        LinearAdvection.from_space(V, [1.0, 0.0])


def test_tensor_gamma_must_be_0d():
    V = FunctionSpace(_mesh(2, n=2, seed=12), "DG", 1)
    for gamma in (torch.tensor([1.4, 1.6], dtype=DT), nn.Parameter(torch.tensor([1.4], dtype=DT))):
        with pytest.raises(ValueError):
            CompressibleEuler.from_space(V, gamma=gamma, conditions={"boundary": "wall"})
    law = CompressibleEuler.from_space(V, gamma=torch.tensor(0.5, dtype=DT), conditions={"boundary": "wall"})
    with pytest.raises(ValueError):
        law.gamma = torch.ones(2, dtype=DT)
    assert float(law.gamma) == 0.5                              # the failed assignment changed nothing


def test_conservative_converts_non_tensor_arguments():
    out = CompressibleEuler.conservative(1.0, [0.5, 0.0], 1.0)
    assert out.dtype == DT and out.device.type == "cpu" and out.shape == (4,)
    _close(out, torch.tensor([1.0, 0.5, 0.0, 2.5 + 0.125], dtype=DT), 1e-15)
    out = CompressibleEuler.conservative(1.0, (0.5, 0.0), torch.ones(3, dtype=torch.float32))
    assert out.dtype == torch.float32 and out.shape == (3, 4)
    rho, v, p = CompressibleEuler.primitive([1.0, 0.5, 0.0, 2.625])
    assert rho.dtype == DT and abs(float(p) - 1.0) < 1e-15


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_conservative_with_cuda_tensors():
    p = torch.ones(3, dtype=DT, device="cuda")
    out = CompressibleEuler.conservative(1.0, [0.5, 0.0], p, gamma=1.4)
    assert out.device.type == "cuda" and out.dtype == DT
    _close(out.cpu(), CompressibleEuler.conservative(1.0, [0.5, 0.0], p.cpu()), 0)
    rho = torch.full((3,), 1.2, dtype=DT, device="cuda")
    out = CompressibleEuler.conservative(rho, np.array([0.1, 0.2, 0.3]), 2.0)
    assert out.device.type == "cuda" and out.shape == (3, 5)
    r, v, pressure = CompressibleEuler.primitive(out, torch.tensor(1.4, dtype=DT))   # a CPU 0-d gamma
    _close(pressure.cpu(), torch.full((3,), 2.0, dtype=DT), 1e-14)


@pytest.mark.parametrize("dim", [2, 3])
def test_pull_backs_are_the_transposes_of_the_maps(dim):
    gen = torch.Generator().manual_seed(dim)
    Jt = torch.randn(4, 3, dim, dim, generator=gen, dtype=DT) + 2 * torch.eye(dim, dtype=DT)
    Jt[0] = Jt[0, :, [1, 0] + list(range(2, dim))]              # cells of both orientations
    geo = geometry(Jt)
    assert bool((geo.det > 0).any()) and bool((geo.det < 0).any())
    for extra in (0, 1, 2):
        middle = (2, 4, 3) + (5,) * extra
        for mapping in ("identity", "covariant", "contravariant"):
            r = torch.randn(middle + (dim,), generator=gen, dtype=DT)
            w = torch.randn(middle + (dim,), generator=gen, dtype=DT)
            _close((pull_value(mapping, w, geo, extra) * r).sum(), (w * push_value(mapping, r, geo, extra)).sum())
        for derivative in ("grad", "curl", "div"):
            vector = derivative == "grad" or (derivative == "curl" and dim == 3)
            shape = middle + ((dim,) if vector else ())
            r = torch.randn(shape, generator=gen, dtype=DT)
            w = torch.randn(shape, generator=gen, dtype=DT)
            _close((pull_derivative(derivative, w, geo, dim, extra) * r).sum(),
                   (w * push_derivative(derivative, r, geo, dim, extra)).sum())


def test_tableau_pattern_is_read_once():
    stepper = SSPRK3(lambda t, u: -u)
    assert stepper._nonzero == ([[False, False, False], [True, False, False], [True, True, False]],
                                [True, True, True])
    stepper._nonzero = ([[False] * 3] * 3, [False] * 3)        # step reads the stored pattern
    u = torch.ones(2, dtype=DT)
    assert torch.equal(stepper.step(0.0, u, 0.1), u)


def _example():
    path = os.path.join(os.path.dirname(__file__), "..", "..", "examples", "fluid", "dg_euler", "isentropic_vortex.py")
    spec = importlib.util.spec_from_file_location("isentropic_vortex_internal", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_example_end_time_and_orders(capsys):
    example = _example()
    assert example.run(2, 0, t_end=1e-14)["steps"] == 1         # a tiny positive t_end takes a step
    assert example.run(2, 0, t_end=0.0)["steps"] == 0
    e3, e5 = (example.run(n, 1, t_end=1e-3)["error"] for n in (3, 5))
    capsys.readouterr()
    example.main(meshes=(3, 5), degrees=(1,), t_end=1e-3)
    line = [line for line in capsys.readouterr().out.splitlines() if "orders" in line][0]
    printed = [float(v) for v in line.split("orders")[1].split("(")[0].split()]
    expected = (torch.log(e3 / e5) / math.log(5 / 3)).tolist()
    assert all(abs(a - b) < 6e-3 for a, b in zip(printed, expected)), (printed, expected)
