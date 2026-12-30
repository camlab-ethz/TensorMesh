"""White-box tests of the viscous terms of :mod:`tensormesh.dg` (BR2) that the interface tests do not reach.

* The per-code products of the liftings: ``_facet_product`` (the trace's table rows, facets grouped and reordered by
  the trace's plans) and ``_cells_value`` (all cells or a subset, in the sorted frame too) against the materialised
  ``basis()`` tables.
* The liftings: the local lifting at the facet points against ``Φ M_K^{-1} Φ^T W`` formed densely, on straight
  meshes (the normal applied last, ``M̂^{-1} / |det J|``) and curved ones; the straight path and the curved path
  agree on straight cells; the global lifting in two parts, ``L_int`` on every cell and ``L_bnd`` on the cells with
  a boundary facet only, whose sum is the dense ``M^{-1} Σ_f (−α Φ^T W)``.
* The fused residual agrees with the split one and with ``volume_residual + facet_residual``; a subclass that
  overrides ``viscous_volume_residual`` takes the split path and changes ``residual``.
* The private hooks: ``_viscous_context`` is called once per outer call and nested split methods receive its
  result; ``_viscous_flux_at`` sees ``cells=None`` at the cell points and the cells of each side at the facets;
  the boundary states are evaluated once per group in the fused path; ``_has_physical_viscous`` decides the
  requirements and the physical terms while ``has_viscous`` runs the machinery; an inviscid law never calls the
  hooks.
* ``time_step`` reads ``viscous_step_factor`` and ``max(1, η / (D + 1))``; validation helpers; the call state is
  cleared after calls and errors and never copied; calls leave ``state_dict().keys()`` unchanged.
* Regression tests: inference tensors, forward-mode tangents, ``torch.func.jvp`` and
  ``torch.func.vmap``; the call state per thread, and dead entries in contexts copied during a call; the mass-factor
  memo per grad mode, inference mode and ``points.requires_grad``, one inverse mass factor per call; laws with
  ``numerical_flux`` only or with ``has_viscous`` overridden; overridden split methods without a viscous boundary
  state; ``lifted_gradient`` inside ``_viscous_context``; complex constants; the dtype of ``stress``; empty batches;
  a Navier–Stokes subclass that overrides ``boundary_viscous_flux``.
"""
import copy
import itertools
import math
import pickle

import meshio
import numpy as np
import pytest
import torch

from tensormesh import Mesh
from tensormesh.dg import CompressibleEuler, CompressibleNavierStokes, ConservationLaw, LinearAdvection
from tensormesh.dg import law as law_module
from tensormesh.element import Tetrahedron, Triangle
from tensormesh.space import FunctionSpace
from tensormesh.space.families import DGFamily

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
    name = "DG-sorted-viscous-test"
    frame = "sorted"


class _Heat(ConservationLaw):
    """``∇·(ν(u) ∇u)`` with two components and a Dirichlet state; counts the calls of its functions."""
    components = 2

    def __post_init__(self):
        self.calls = {"context": 0, "flux_at": [], "boundary_state": 0, "viscous_boundary_state": 0}

    def viscous_flux(self, u, grad_u, x, t):
        return (1 + 0.5 * u[..., :1, None] ** 2) * grad_u + 0.1 * u[..., :, None] * x[..., None, :]

    def diffusivity(self, u, x, t):
        return 1 + 0.5 * u[..., 0] ** 2

    def boundary_state(self, name, u, n, x, t):
        self.calls["boundary_state"] += 1
        return torch.stack([torch.sin(x[..., 0]), x[..., -1]], -1)

    def _viscous_context(self, u, t):
        self.calls["context"] += 1
        return ("context", self.calls["context"])

    def _viscous_flux_at(self, u, grad_u, x, t, cells, context):
        self.calls["flux_at"].append((None if cells is None else cells.clone(), context, tuple(u.shape)))
        return super()._viscous_flux_at(u, grad_u, x, t, cells, context)


def _state(V, C, seed, batch=()):
    return torch.randn(*batch, V.n_dofs, C, generator=torch.Generator().manual_seed(seed), dtype=DT)


def _dense_masses(law):
    ev = law.space.evaluator(law.mass_order)
    ev.update_points(law.evaluator.points)
    B = ev.basis(derivative=False)["value"]
    return torch.einsum("eq,eqi,eqj->eij", ev.JxW, B, B)


# ----------------------------------------------------------------------------
# per-code products
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("family", [DGFamily(), _SortedDG()])
def test_facet_and_cell_products(dim, family):
    mesh = _mesh(dim, n=2, seed=3)
    ent = mesh.entities
    V = FunctionSpace(mesh, family, 2)
    law = _Heat.from_space(V)
    gen = torch.Generator().manual_seed(1)
    shuffled = ent.interior_facets[torch.randperm(ent.interior_facets.shape[0], generator=gen)]
    plans = set()
    for facets in (ent.interior_facets, shuffled, torch.zeros(0, dtype=torch.long)):
        tr = V.trace(facets, 3)
        for side in ("minus", "plus"):
            _, groups, reorder = tr._plans[f"dofs_{side}"]
            plans.add((min(len(groups), 2), reorder))
            table = tr.basis(side, derivative=False)["value"]                   # [F, Qf, nb]
            data = torch.randn(2, table.shape[0], table.shape[1], 3, generator=gen, dtype=DT)
            _close(law._facet_product(tr, side, data, transpose=True), torch.einsum("fqi,bfqx->bfix", table, data))
            data = torch.randn(2, table.shape[0], V.nb, 3, generator=gen, dtype=DT)
            _close(law._facet_product(tr, side, data, transpose=False), torch.einsum("fqi,bfix->bfqx", table, data))
    assert (2, True) in plans or family.frame == "mesh"
    table = law.evaluator.basis(derivative=False)["value"]                      # [E, Q, nb]
    coefficients = torch.randn(2, table.shape[0], V.nb, 2, dim, generator=gen, dtype=DT)
    _close(law._cells_value(coefficients), torch.einsum("eqi,beicd->beqcd", table, coefficients))
    subset = torch.tensor([5, 0, 3, 7], dtype=torch.long)
    _close(law._cells_value(coefficients[:, subset], subset),
           torch.einsum("eqi,beicd->beqcd", table[subset], coefficients[:, subset]))


# ----------------------------------------------------------------------------
# liftings
# ----------------------------------------------------------------------------
def _dense_liftings(law, u):
    """Local liftings at the facet points and the global lifting, densely: Φ M_K^{-1} Φ^T W per facet and side."""
    V = law.space
    M = _dense_masses(law)
    cd = V.cell_dofs
    U = u[cd]
    E, nb, C, D = cd.shape[0], V.nb, u.shape[-1], V.dim
    L_int = torch.zeros(E, nb, C, D, dtype=DT)
    L_bnd = torch.zeros(E, nb, C, D, dtype=DT)
    local = {}
    tr = law.interior
    sides = []
    if tr.facets.shape[0]:
        um = torch.einsum("fqi,fic->fqc", tr.basis("minus", derivative=False)["value"], U[tr.cells("minus")])
        up = torch.einsum("fqi,fic->fqc", tr.basis("plus", derivative=False)["value"], U[tr.cells("plus")])
        sides += [("interior", tr, side, um - up, 0.5) for side in ("minus", "plus")]
    for name, trb in law.boundary.items():
        if trb.facets.shape[0]:
            um = torch.einsum("fqi,fic->fqc", trb.basis("minus", derivative=False)["value"], U[trb.cells("minus")])
            ub = law.viscous_boundary_state(name, um, trb.normal, trb.x, torch.tensor(0.0, dtype=DT))
            sides.append((name, trb, "minus", um - ub, 1.0))
    for name, trace, side, jump, alpha in sides:
        phi = trace.basis(side, derivative=False)["value"]
        cells = trace.cells(side)
        W = jump[..., None] * trace.normal[..., None, :] * trace.FxW[..., None, None]
        a = torch.einsum("fqi,fqcd->ficd", phi, W)
        R = -alpha * torch.linalg.solve(M[cells], a.reshape(a.shape[0], nb, -1)).reshape(a.shape)
        local[name, side] = torch.einsum("fqi,ficd->fqcd", phi, R)
        if name == "interior":
            L_int = L_int.index_add(0, cells, R)
        else:
            L_bnd = L_bnd.index_add(0, cells, R)
    return local, L_int, L_bnd


@pytest.mark.filterwarnings("ignore:.*curved cells have a scaled Jacobian:RuntimeWarning")   # random edge nodes: distorted or folded cells
@pytest.mark.parametrize("dim,order,family", [(2, 1, "DG"), (2, 2, "DG"), (3, 1, "DG"), (3, 2, "DG"),
                                              (2, 1, "sorted"), (2, 2, "sorted"), (3, 1, "sorted"),
                                              (3, 2, "sorted")])
def test_liftings_against_dense(dim, order, family):
    mesh = _mesh(dim, order=order, n=2, seed=5 + dim, curved=0.15 if dim == 2 else 0.04)
    V = FunctionSpace(mesh, _SortedDG() if family == "sorted" else "DG", 2 if dim == 2 else 1)
    b = mesh.entities.boundary_facets
    law = _Heat.from_space(V, boundary={"a": b[::2], "b": b[1::2]})
    u = _state(V, 2, seed=4)
    local, L_int, L_bnd = _dense_liftings(law, u)
    t = torch.tensor(0.0, dtype=DT)
    ut = u.movedim(-1, -2)
    interior, groups = law._viscous_facets(u, t, ut, inviscid=False, boundary=True)
    um, up, a_minus, a_plus = interior
    _close(law._local_lifting(law.interior, "minus", a_minus, 0.5), local["interior", "minus"], 1e-11)
    _close(law._local_lifting(law.interior, "plus", a_plus, 0.5), local["interior", "plus"], 1e-11)
    for name, trb, _, _, _, a in groups:
        _close(law._local_lifting(trb, "minus", a, 1.0), local[name, "minus"], 1e-11)
    lint, lbnd, cells = law._global_lifting(interior, groups, ())
    _close(lint, L_int, 1e-11)
    boundary_cells = torch.unique(torch.cat([trb.cells("minus") for trb in law.boundary.values()]))
    assert torch.equal(cells, boundary_cells) and lbnd.shape[0] == boundary_cells.shape[0] < V.cell_dofs.shape[0]
    _close(lbnd, L_bnd[cells], 1e-11)
    others = torch.ones(V.cell_dofs.shape[0], dtype=torch.bool)
    others[cells] = False
    assert float(L_bnd[others].abs().max()) == 0.0                              # nothing outside the boundary cells
    # the lifted gradient with and without the boundary part
    broken = law.evaluator.grad(ut).movedim(-4, -2)
    table = law.evaluator.basis(derivative=False)["value"]
    _close(law._lifted_cell_gradient(ut, (lint, lbnd, cells)),
           broken + torch.einsum("eqi,eicd->eqcd", table, L_int + L_bnd), 1e-11)
    _close(law._lifted_cell_gradient(ut, (lint, lbnd, cells), boundary=False),
           broken + torch.einsum("eqi,eicd->eqcd", table, L_int), 1e-11)
    _close(law.lifted_gradient(u), broken + torch.einsum("eqi,eicd->eqcd", table, L_int + L_bnd), 1e-11)


@pytest.mark.parametrize("dim", [2, 3])
def test_straight_and_curved_paths_agree(dim):
    """On straight cells, the path of meshes of order 1 (j FxW, the normal last, M̂^{-1} / |det J|) and the path of
    curved meshes ((j ⊗ n) FxW, per-cell inverse masses) give the same residual and lifted gradient."""
    mesh = _mesh(dim, n=2, seed=9)
    V = FunctionSpace(mesh, "DG", 2)
    straight = _Heat.from_space(V)
    curved = _Heat.from_space(V)
    curved._affine = False
    u = _state(V, 2, seed=6, batch=(2,))
    _close(curved.residual(u), straight.residual(u), 1e-12)
    _close(curved.lifted_gradient(u), straight.lifted_gradient(u), 1e-12)
    assert "mass_inverse" in curved._derived and "mass_inverse" not in straight._derived


def test_single_cell_has_no_interior_lifting():
    mesh = Mesh(meshio.Mesh(points=np.array([[0.0, 0.0], [1.0, 0.2], [0.3, 0.9]]), cells=[("triangle", [[0, 1, 2]])]))
    V = FunctionSpace(mesh, "DG", 1)
    law = _Heat.from_space(V)
    u = _state(V, 2, seed=1)
    t = torch.tensor(0.0, dtype=DT)
    interior, groups = law._viscous_facets(u, t, u.movedim(-1, -2), inviscid=False, boundary=True)
    assert interior is None and len(groups) == 1
    lint, lbnd, cells = law._global_lifting(interior, groups, ())
    assert float(lint.abs().max()) == 0.0 and torch.equal(cells, torch.tensor([0]))
    local, L_int, L_bnd = _dense_liftings(law, u)
    _close(lbnd, L_bnd, 1e-12)


# ----------------------------------------------------------------------------
# paths and hooks
# ----------------------------------------------------------------------------
class _SplitHeat(_Heat):
    def viscous_volume_residual(self, u, t=0.0):
        return super().viscous_volume_residual(u, t)


class _ChangedHeat(_Heat):
    def viscous_facet_residual(self, u, t=0.0):
        return 2 * super().viscous_facet_residual(u, t)


@pytest.mark.filterwarnings("ignore:.*curved cells have a scaled Jacobian:RuntimeWarning")   # random edge nodes: distorted cells
@pytest.mark.parametrize("dim,order", [(2, 1), (2, 2), (3, 1)])
def test_fused_and_split_paths(dim, order):
    mesh = _mesh(dim, order=order, n=2, seed=12, curved=0.1)
    V = FunctionSpace(mesh, "DG", 2 if dim == 2 else 1)
    u = _state(V, 2, seed=2, batch=(3,))
    fused, split, changed = (cls.from_space(V) for cls in (_Heat, _SplitHeat, _ChangedHeat))
    r = fused.residual(u, 0.3)
    _close(split.residual(u, 0.3), r, 1e-12)
    _close(fused.volume_residual(u, 0.3) + fused.facet_residual(u, 0.3), r, 1e-12)
    _close(fused.viscous_volume_residual(u, 0.3) + fused.viscous_facet_residual(u, 0.3), r, 1e-12)
    _close(changed.residual(u, 0.3), r + fused.viscous_facet_residual(u, 0.3), 1e-12)   # the override counts
    # advection-diffusion: inviscid and viscous terms in one load
    a = [0.6, -0.3, 0.2][:dim]
    g = lambda x, t: torch.sin(x.sum(-1) + t)                                    # noqa: E731
    law = LinearAdvection.from_space(V, a, inflow=g, diffusion=0.4)
    inviscid = LinearAdvection.from_space(V, a, inflow=g)
    w = u[..., :1]
    _close(law.residual(w, 0.3), inviscid.residual(w, 0.3) + law.viscous_volume_residual(w, 0.3)
           + law.viscous_facet_residual(w, 0.3), 1e-12)


def test_context_and_cells_reach_the_hooks():
    mesh = _mesh(2, n=2, seed=13)
    V = FunctionSpace(mesh, "DG", 1)
    b = mesh.entities.boundary_facets
    law = _Heat.from_space(V, boundary={"a": b[:5], "empty": [], "b": b[5:]})
    u = _state(V, 2, seed=3)
    law.residual(u)
    assert law.calls["context"] == 1
    calls = law.calls["flux_at"]
    assert all(context == ("context", 1) for _, context, _ in calls)
    seen = [cells for cells, _, _ in calls]
    cell_calls = [c for c in seen if c is None]
    facet_calls = [c for c in seen if c is not None]
    assert len(cell_calls) == 1 and len(facet_calls) == 4                     # cells; minus, plus; groups a and b
    tr = law.interior
    assert torch.equal(facet_calls[0], tr.cells("minus")) and torch.equal(facet_calls[1], tr.cells("plus"))
    assert torch.equal(facet_calls[2], law.boundary["a"].cells("minus"))
    assert torch.equal(facet_calls[3], law.boundary["b"].cells("minus"))
    # the boundary state once per non-empty group in the fused path (viscous_boundary_state is not overridden)
    assert law.calls["boundary_state"] == 2
    # split methods called from residual / rhs receive the outer context; direct calls make their own
    for name in ("context", "boundary_state"):
        law.calls[name] = 0
    split = _SplitHeat.from_space(V, boundary={"a": b[:5], "empty": [], "b": b[5:]})
    split.rhs(u)
    assert split.calls["context"] == 1
    split.viscous_volume_residual(u)
    split.lifted_gradient(u)                                                   # computes no context
    split.time_step(u)
    assert split.calls["context"] == 3
    assert len(law_module._VISCOUS_CALLS.get()) == 0                           # nothing left after the calls

    def failing(u, grad_u, x, t):
        raise RuntimeError("an error inside a call")
    split.viscous_flux = failing                                               # instance attribute: called by the hook
    with pytest.raises(RuntimeError):
        split.residual(u)
    assert len(law_module._VISCOUS_CALLS.get()) == 0                           # the call state is cleared
    del split.viscous_flux
    split.residual(u)


@pytest.mark.filterwarnings("ignore:.*is not tangential to the wall:UserWarning")   # walls of several orientations
def test_navier_stokes_boundary_states_once_and_walls_through_the_hook():
    NS = CompressibleNavierStokes
    calls = {"boundary_state": 0, "viscous_boundary_state": 0, "wall_cells": []}

    class Counting(NS):
        def boundary_state(self, name, u, n, x, t):
            calls["boundary_state"] += 1
            return super().boundary_state(name, u, n, x, t)

        def viscous_boundary_state(self, name, u, n, x, t):
            calls["viscous_boundary_state"] += 1
            return super().viscous_boundary_state(name, u, n, x, t)

        def _viscous_flux_at(self, u, grad_u, x, t, cells, context):
            if cells is not None and cells.shape[0] == self.boundary["walls"].facets.shape[0]:
                calls["wall_cells"].append(cells.clone())
            return super()._viscous_flux_at(u, grad_u, x, t, cells, context) + 0 * grad_u

    mesh = _mesh(2, n=2, seed=14)
    V = FunctionSpace(mesh, "DG", 1)
    b = mesh.entities.boundary_facets
    far = NS.conservative(torch.tensor(1.0, dtype=DT), torch.tensor([0.2, 0.0], dtype=DT), torch.tensor(1.0, dtype=DT))
    law = Counting.from_space(V, mu=0.1, boundary={"walls": b[:3], "far": b[3:]},
                              conditions={"walls": NS.wall(velocity=[0.1, 0.0]), "far": far})
    rho = 1 + 0.1 * torch.rand(V.n_dofs, generator=torch.Generator().manual_seed(1), dtype=DT)
    u = NS.conservative(rho, 0.1 * torch.ones(V.n_dofs, 2, dtype=DT), torch.ones(V.n_dofs, dtype=DT))
    law.residual(u)
    # each group: one inviscid exterior state (through the default boundary_flux) and one viscous state
    assert calls["boundary_state"] == 2 + 1          # "far": the viscous state of an exterior state is boundary_state
    assert calls["viscous_boundary_state"] == 2
    assert len(calls["wall_cells"]) == 1 and torch.equal(calls["wall_cells"][0], law.boundary["walls"].cells("minus"))


def test_physical_flag_and_machinery():
    """has_viscous without a physical viscous flux (what shock capturing will do): the BR2 machinery runs, no
    physical term, no viscous boundary state or diffusivity required, time step from the inviscid part."""

    class Machinery(LinearAdvection):
        @property
        def has_viscous(self):
            return True

    mesh = _mesh(2, n=2, seed=15)
    V = FunctionSpace(mesh, "DG", 1)
    law = Machinery.from_space(V, [1.0, 0.5], inflow=0.2)
    plain = LinearAdvection.from_space(V, [1.0, 0.5], inflow=0.2)
    assert law.has_viscous and not law._has_physical_viscous()
    u = _state(V, 1, seed=5)
    _close(law.residual(u), plain.residual(u), 1e-13)
    _close(law.viscous_volume_residual(u), torch.zeros_like(u), 0)
    _close(law.viscous_facet_residual(u), torch.zeros_like(u), 0)
    _close(law.time_step(u), plain.time_step(u), 1e-14)
    # the p = 0 check keys on the physical flag: the machinery alone is allowed at p = 0
    Machinery.from_space(FunctionSpace(mesh, "DG", 0), [1.0, 0.5])
    # LinearAdvection overrides the physical flag, not has_viscous
    assert "has_viscous" not in LinearAdvection.__dict__ and "_has_physical_viscous" in LinearAdvection.__dict__


def test_inviscid_law_never_calls_the_hooks():
    calls = []

    class Spy(CompressibleEuler):
        def _viscous_context(self, u, t):
            calls.append("context")

        def _diffusivity_at(self, u, x, t, cells, context):
            calls.append("diffusivity")
            return super()._diffusivity_at(u, x, t, cells, context)

    V = FunctionSpace(_mesh(2, n=2, seed=16), "DG", 1)
    law = Spy.from_space(V, conditions={"boundary": "wall"})
    assert not law.has_viscous
    rho = 1 + 0.1 * torch.rand(V.n_dofs, generator=torch.Generator().manual_seed(2), dtype=DT)
    u = CompressibleEuler.conservative(rho, 0.1 * torch.ones(V.n_dofs, 2, dtype=DT), torch.ones(V.n_dofs, dtype=DT))
    law.rhs(u), law.volume_residual(u), law.facet_residual(u), law.time_step(u)
    law.lifted_gradient(u)                                                      # available on any law, no context
    assert calls == []


# ----------------------------------------------------------------------------
# time step, validation, state
# ----------------------------------------------------------------------------
def test_time_step_reads_the_factor_and_the_penalty(monkeypatch):
    mesh = _mesh(3, n=1, seed=17)
    V = FunctionSpace(mesh, "DG", 2)
    u = _state(V, 1, seed=1)
    heat = LinearAdvection.from_space(V, [0.0, 0.0, 0.0], inflow=0.0, diffusion=0.3)
    h = heat.h
    s = 3 * 5 / h
    expected = 0.5 / (heat.viscous_step_factor * max(1.0, 5 / 4) * 0.3 * s * s).max()
    _close(heat.time_step(u), expected, 1e-13)
    monkeypatch.setattr(ConservationLaw, "viscous_step_factor", 2 * ConservationLaw.viscous_step_factor)
    _close(heat.time_step(u), expected / 2, 1e-13)
    monkeypatch.undo()
    for eta, factor in ((1.0, 1.0), (4.0, 1.0), (10.0, 2.5)):                  # max(1, η / (D + 1))
        heat.viscous_penalty = eta
        _close(heat.time_step(u), expected * max(1.0, 5 / 4) / factor, 1e-13)
    with pytest.raises(TypeError):
        heat.viscous_penalty = True
    with pytest.raises(ValueError):
        heat.viscous_penalty = 0
    assert heat.viscous_penalty == 10.0 and isinstance(heat.viscous_penalty, float)


def test_validation_helpers():
    check = law_module._check_penalty
    assert check(3) == 3.0 and isinstance(check(np.float32(2.5)), float)
    for bad, error in ((True, TypeError), (np.bool_(True), TypeError), (torch.tensor(2.0), TypeError), (1j, TypeError),
                       ("2", TypeError), (None, TypeError), (0.0, ValueError), (-1, ValueError),
                       (math.inf, ValueError), (math.nan, ValueError)):
        with pytest.raises(error):
            check(bad)
    scalar = law_module._scalar_constant
    assert scalar("x", 0.0, 0.0, strict=False) == 0.0
    t = torch.tensor(-5.0)
    assert scalar("x", t, 0.0) is t                                             # tensors: shape only
    for bad, error in ((lambda: 1.0, TypeError), (True, TypeError), (torch.tensor(True), TypeError),
                       (torch.ones(1), ValueError), ([1.0], ValueError), (0.0, ValueError), (math.nan, ValueError),
                       (math.inf, ValueError), ("a", ValueError)):
        with pytest.raises(error):
            scalar("x", bad, 0.0)
    with pytest.raises(ValueError):
        scalar("gamma", 1.0, 1.0)


@pytest.mark.filterwarnings("ignore:.*curved cells have a scaled Jacobian:RuntimeWarning")   # random edge nodes: distorted or folded cells
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("dim,order,family", [(2, 1, "DG"), (2, 2, "DG"), (2, 1, "sorted"), (2, 2, "sorted"),
                                              (3, 1, "DG"), (3, 2, "DG"), (3, 1, "sorted")])
def test_viscous_terms_on_cuda(dim, order, family):
    NS = CompressibleNavierStokes
    mesh = _mesh(dim, order=order, n=2, seed=19, curved=0.1 if dim == 2 else 0.04)
    V = FunctionSpace(mesh, _SortedDG() if family == "sorted" else "DG", 2 if dim == 2 else 1)
    b = mesh.entities.boundary_facets
    law = NS.from_space(V, mu=0.05, boundary={"lid": b[:3], "walls": b[3:]},
                        conditions={"lid": NS.wall(velocity=lambda x, t: 0.1 * torch.ones_like(x),
                                                   temperature=1.1), "walls": NS.wall()})
    rho = 1 + 0.1 * torch.rand(2, V.n_dofs, generator=torch.Generator().manual_seed(4), dtype=DT)
    u = NS.conservative(rho, 0.1 * torch.ones(2, V.n_dofs, dim, dtype=DT), torch.ones(2, V.n_dofs, dtype=DT))
    reference = (law.rhs(u, 0.2), law.lifted_gradient(u), law.time_step(u))
    law.cuda()
    uc = u.cuda()
    for got, want in zip((law.rhs(uc, 0.2), law.lifted_gradient(uc), law.time_step(uc)), reference):
        assert got.device.type == "cuda"
        _close(got.cpu(), want, 1e-12)
    _close(law.volume_residual(uc).cpu() + law.facet_residual(uc).cpu(), law.cpu().residual(u), 1e-12)


def test_state_dict_and_copies():
    NS = CompressibleNavierStokes
    V = FunctionSpace(_mesh(2, n=2, seed=18), "DG", 1)
    law = NS.from_space(V, mu=0.05, conditions={"boundary": NS.wall(temperature=1.2)})
    keys = set(law.state_dict())
    assert {"gamma", "mu", "prandtl", "gas_constant", "_wall_temperature_0"} <= keys
    rho = 1 + 0.1 * torch.rand(V.n_dofs, generator=torch.Generator().manual_seed(3), dtype=DT)
    u = NS.conservative(rho, 0.1 * torch.ones(V.n_dofs, 2, dtype=DT), torch.ones(V.n_dofs, dtype=DT))
    reference = law.rhs(u)
    law.lifted_gradient(u), law.time_step(u), law.viscous_volume_residual(u), law.viscous_facet_residual(u)
    assert set(law.state_dict()) == keys
    for other in (copy.deepcopy(law), pickle.loads(pickle.dumps(law))):
        _close(other.rhs(u), reference, 1e-13)
        assert other.viscous_penalty == law.viscous_penalty
    wall = NS.wall(velocity=[0.1, 0.0])
    assert pickle.loads(pickle.dumps(wall)).velocity == (0.1, 0.0)
    with pytest.raises(AttributeError):
        wall.velocity = (0.0, 0.0)


# ----------------------------------------------------------------------------
# regression tests
# ----------------------------------------------------------------------------
def _advection_diffusion(order=1, p=1, seed=21, **kwargs):
    mesh = _mesh(2, order=order, n=2, seed=seed, curved=0.15 if order > 1 else 0.0)
    return mesh, LinearAdvection.from_space(FunctionSpace(mesh, "DG", p), [1.0, 0.5], diffusion=0.1, **kwargs)


@pytest.mark.filterwarnings("ignore:.*curved cells have a scaled Jacobian:RuntimeWarning")   # random edge nodes: folded cells
def test_inference_tensors_forward_ad_and_torch_func():
    """The lifted gradients are summed out of place, so inference tensors outside inference mode,
    forward-mode tangents (on the state, or on a boundary constant only), torch.func.jvp and torch.func.vmap (over
    states, and over a boundary constant, which an in-place sum into an unbatched gradient broke) all work."""
    import torch.autograd.forward_ad as fwAD
    mesh, law = _advection_diffusion(order=2, p=2, inflow=0.3)
    u = law.project(lambda x: torch.sin(x[..., 0]) + x[..., 1])
    reference = (law.rhs(u), law.lifted_gradient(u))
    with torch.inference_mode():
        u_inference, points = u.clone(), mesh.points.clone()
        inside = (law.rhs(u_inference), law.lifted_gradient(u_inference))
    for got in (inside, (law.rhs(u_inference), law.lifted_gradient(u_inference))):
        for a, b in zip(got, reference):
            _close(a, b, 1e-12)
    with torch.no_grad():
        _close(law.rhs(u_inference), reference[0], 1e-12)
    law.update_points(points)                                                   # inference points
    for a, b in zip((law.rhs(u), law.lifted_gradient(u)), reference):
        _close(a, b, 1e-12)
    law.update_points(mesh.points)
    # derivatives along the state and along the inflow constant, by finite differences (the rhs is affine)
    tangent = torch.randn(u.shape, generator=torch.Generator().manual_seed(1), dtype=DT)
    du = (law.rhs(u + 1e-6 * tangent) - law.rhs(u - 1e-6 * tangent)) / 2e-6
    values = []
    for g in (0.3 + 1e-6, 0.3 - 1e-6):
        law.inflow = g
        values.append(law.rhs(u))
    law.inflow = 0.3
    dg = (values[0] - values[1]) / 2e-6
    g0, one = torch.tensor(0.3, dtype=DT), torch.tensor(1.0, dtype=DT)

    def at_inflow(g):
        law.inflow = g
        return law.rhs(u)
    with fwAD.dual_level():
        jvp_u = fwAD.unpack_dual(law.rhs(fwAD.make_dual(u, tangent))).tangent.clone()
        law.inflow = fwAD.make_dual(g0, one)                                    # a plain tensor constant
        jvp_g = fwAD.unpack_dual(law.rhs(u)).tangent.clone()
    for got, want in ((jvp_u, du), (jvp_g, dg), (torch.func.jvp(law.rhs, (u,), (tangent,))[1], du),
                      (torch.func.jvp(at_inflow, (g0,), (one,))[1], dg)):
        _close(got, want, 1e-6)
    gs = torch.tensor([0.2, 0.3, 0.5], dtype=DT)
    batched = torch.func.vmap(at_inflow)(gs)
    for i, g in enumerate(gs.tolist()):
        law.inflow = g
        _close(batched[i], law.rhs(u), 1e-12)
    law.inflow = 0.3
    states = torch.stack([u, 2 * u, u + 1])
    _close(torch.func.vmap(law.rhs)(states), law.rhs(states), 1e-12)


def test_call_state_is_per_thread_and_restored():
    """The calls in progress are kept per thread and context, never on the law. Two threads forced
    through T1 enter / T2 enter / T1 exit / T2 exit get their own results and leave nothing behind, and a later
    call with the first (u, t) after update_points uses the new points; a nested call with another state restores
    the entry of the outer call."""
    import threading
    mesh = _mesh(2, n=2, seed=22)
    V = FunctionSpace(mesh, "DG", 1)
    entered = {"T1": threading.Event(), "T2": threading.Event()}
    t1_done = threading.Event()
    first = {}

    class Held(LinearAdvection):
        def _viscous_flux_at(self, u, grad_u, x, t, cells, context):
            name = threading.current_thread().name
            if first.pop(name, False):                                          # hold the first evaluation
                entered[name].set()
                (entered["T2"] if name == "T1" else t1_done).wait(30)
            return super()._viscous_flux_at(u, grad_u, x, t, cells, context)
    law = Held.from_space(V, [1.0, 0.5], diffusion=0.1)
    u1, u2 = _state(V, 1, seed=1), _state(V, 1, seed=2)
    t1, t2 = torch.tensor(0.1, dtype=DT), torch.tensor(0.2, dtype=DT)
    expected = {"T1": law.residual(u1, t1).clone(), "T2": law.residual(u2, t2).clone()}
    results, errors, left = {}, [], {}

    def run(name, u, t):
        try:
            if name == "T2":
                entered["T1"].wait(30)
            first[name] = True
            results[name] = law.residual(u, t)
            left[name] = len(law_module._VISCOUS_CALLS.get())                    # in the thread's own context
        except BaseException as error:                                          # noqa: BLE001 (reported below)
            errors.append(error)
        finally:
            if name == "T1":
                t1_done.set()
    threads = [threading.Thread(target=run, args=("T1", u1, t1), name="T1"),
               threading.Thread(target=run, args=("T2", u2, t2), name="T2")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert not errors and entered["T1"].is_set() and entered["T2"].is_set()
    assert left == {"T1": 0, "T2": 0}
    for name in ("T1", "T2"):
        _close(results[name], expected[name], 1e-13)
    assert len(law_module._VISCOUS_CALLS.get()) == 0 and "_viscous_call" not in law.__dict__
    law.update_points(2 * mesh.points)
    fresh = LinearAdvection.from_space(V, [1.0, 0.5], diffusion=0.1)
    fresh.update_points(2 * mesh.points)
    _close(law.residual(u1, t1), fresh.residual(u1, t1), 1e-12)
    # a nested call with another state gets its own context, and the outer entry is restored after it; a copy made
    # during a call carries no call state
    contexts, copies = [], []

    class Nested(LinearAdvection):
        def _viscous_context(self, u, t):
            context = object()
            contexts.append((u, context))
            return context

        def viscous_volume_residual(self, u, t=0.0):
            self.viscous_facet_residual(2 * u, t)
            outer = [c for v, c in contexts if v is u][-1]                     # the context of this call
            active = law_module._VISCOUS_CALLS.get()[id(self)]
            assert active.law is self and active.u is u and active.t is t and active.context is outer
            copies.append(copy.deepcopy(self))
            return super().viscous_volume_residual(u, t)
    nested = Nested.from_space(V, [1.0, 0.5], diffusion=0.1)
    plain = LinearAdvection.from_space(V, [1.0, 0.5], diffusion=0.1)
    _close(nested.residual(u1, t1), plain.residual(u1, t1), 1e-12)
    assert len(contexts) == 2 and contexts[0][0] is u1 and contexts[1][0] is not u1   # the outer call, the nested
    assert len(law_module._VISCOUS_CALLS.get()) == 0 and "_viscous_call" not in copies[0].__dict__
    _close(copies[0].residual(u1, t1), plain.residual(u1, t1), 1e-12)
    assert len(contexts) == 4                                                   # the copy computes its own


@pytest.mark.filterwarnings("ignore:.*curved cells have a scaled Jacobian:RuntimeWarning")   # random edge nodes: folded cells
def test_copied_context_holds_a_dead_entry():
    """B2: a context copied during a call (what asyncio.create_task does) holds a closed entry afterwards, with no
    tensor in it: run later, the law computes a new context (after a change of the diffusion too), another law runs
    normally in it, and an entry of another law under the id of a law (what the reuse of a freed id gives) is
    ignored, its memo included."""
    import contextvars
    mesh = _mesh(2, order=2, n=2, seed=31, curved=0.15)
    V1, V2 = FunctionSpace(mesh, "DG", 1), FunctionSpace(mesh, "DG", 2)
    captured, contexts = [], []

    class Hook(LinearAdvection):
        def _viscous_context(self, u, t):
            contexts.append(float(self.diffusion))
            return float(self.diffusion)

        def _viscous_flux_at(self, u, grad_u, x, t, cells, context):
            assert context == float(self.diffusion)                             # the context of this call
            if not captured:
                captured.append(contextvars.copy_context())
            return super()._viscous_flux_at(u, grad_u, x, t, cells, context)
    law = Hook.from_space(V1, [1.0, 0.5], diffusion=0.1)
    u, t = _state(V1, 1, seed=12), torch.tensor(0.0, dtype=DT)
    law.residual(u, t)
    ctx = captured[0]
    dead = ctx.run(lambda: law_module._VISCOUS_CALLS.get()[id(law)])
    assert all(getattr(dead, name) is None for name in ("law", "u", "t", "context", "memo"))
    law.diffusion = 0.5
    _close(ctx.run(law.residual, u, t), LinearAdvection.from_space(V1, [1.0, 0.5], diffusion=0.5).residual(u, t),
           1e-12)
    assert contexts == [0.1, 0.5]
    other = LinearAdvection.from_space(V2, [1.0, 0.5], diffusion=0.1)
    u2 = _state(V2, 1, seed=13)
    reference = (other.residual(u2, t), other.lifted_gradient(u2, t), other.rhs(u2, t))

    def run_other():
        return other.residual(u2, t), other.lifted_gradient(u2, t), other.rhs(u2, t)
    for got, want in zip(ctx.run(run_other), reference):
        _close(got, want, 1e-13)

    def foreign():
        points = other.evaluator.points
        bogus = (points, law_module._version_counter(points), (torch.zeros(1, dtype=DT), None))
        memo = {key: bogus for key in itertools.product((False, True), repeat=3)}
        entry = law_module._Call(law, u2, t, memo)                              # an entry of another law ...
        entry.context = "foreign"
        law_module._VISCOUS_CALLS.set({id(other): entry})                       # ... under the id of `other`
        return run_other()
    for got, want in zip(contextvars.copy_context().run(foreign), reference):
        _close(got, want, 1e-13)


@pytest.mark.filterwarnings("ignore:.*curved cells have a scaled Jacobian:RuntimeWarning")   # random edge nodes: folded cells
@pytest.mark.parametrize("mode", ["no_grad", "inference_mode"])
def test_mass_factor_memo_follows_the_modes(mode):
    """A lifted gradient computed under no_grad / inference_mode inside a split method (same state and
    time, so the same call) does not hand its detached factor to the outer call: d residual / d points equals the
    plain law's gradient and finite differences, and the inference variant backpropagates."""
    mesh = _mesh(2, order=2, n=2, seed=23, curved=0.15)
    V = FunctionSpace(mesh, "DG", 1)

    class Sub(LinearAdvection):
        def viscous_volume_residual(self, u, t=0.0):
            with torch.no_grad() if mode == "no_grad" else torch.inference_mode():
                self.lifted_gradient(u, t)
            return super().viscous_volume_residual(u, t)
    law = Sub.from_space(V, [1.0, 0.5], diffusion=0.1)
    plain = LinearAdvection.from_space(V, [1.0, 0.5], diffusion=0.1)
    u, w = _state(V, 1, seed=3), _state(V, 1, seed=4)
    t = torch.tensor(0.0, dtype=DT)
    base = mesh.points.detach().clone()
    d = torch.randn(base.shape, generator=torch.Generator().manual_seed(5), dtype=DT)

    def gradient(lw):
        p = base.clone().requires_grad_(True)
        lw.update_points(p)
        g = torch.autograd.grad((w * lw.residual(u, t)).sum(), p)[0]
        lw.update_points(base)
        return g
    g = gradient(law)
    _close(g, gradient(plain), 1e-12)
    values = []
    for s in (1.0, -1.0):
        law.update_points(base + s * 1e-6 * d)
        values.append(float((w * law.residual(u, t)).sum()))
    law.update_points(base)
    fd = (values[0] - values[1]) / 2e-6
    assert abs(float((g * d).sum()) - fd) <= 1e-6 * max(1.0, abs(fd)), (float((g * d).sum()), fd)


@pytest.mark.filterwarnings("ignore:.*curved cells have a scaled Jacobian:RuntimeWarning")   # random edge nodes: folded cells
def test_one_inverse_mass_factor_per_call(monkeypatch):
    """B4/C3: one ``_mass_factor(inverse=True)`` per outermost call on a curved mesh with two boundary groups, for
    residual, rhs and lifted_gradient, with a context that calls lifted_gradient, and with points that require grad
    or inference points (the law caches nothing between such calls). Without the memo of the call the liftings of
    every side and group, the boundary part of lifted_gradient and the inverse mass of rhs compute their own."""
    calls = []
    original = ConservationLaw._mass_factor

    def counting(self, inverse):
        calls.append(inverse)
        return original(self, inverse)
    monkeypatch.setattr(ConservationLaw, "_mass_factor", counting)
    mesh = _mesh(2, order=2, n=2, seed=32, curved=0.15)
    V = FunctionSpace(mesh, "DG", 2)
    b = mesh.entities.boundary_facets
    groups = {"a": b[:4], "b": b[4:]}

    class Sensor(LinearAdvection):
        def _viscous_context(self, u, t):
            return self.lifted_gradient(u, t).abs().amax()
    u = _state(V, 1, seed=14)
    base = mesh.points.detach().clone()
    with torch.inference_mode():
        inference = base.clone()
    for points in (base, base.clone().requires_grad_(True), inference):
        for cls in (LinearAdvection, Sensor):
            law = cls.from_space(V, [1.0, 0.5], diffusion=0.1, boundary=groups)
            law.update_points(points)
            for method in ("residual", "rhs", "lifted_gradient"):
                calls.clear()
                getattr(law, method)(u)
                assert calls.count(True) == 1, (cls.__name__, method, points.requires_grad, points.is_inference())


@pytest.mark.filterwarnings("ignore:.*curved cells have a scaled Jacobian:RuntimeWarning")   # random edge nodes: folded cells
def test_mass_factor_memo_follows_requires_grad():
    """B5: points that start to require grad during a call (``requires_grad_`` keeps the version counter) receive a
    factor with a graph: d residual / d points equals that of a law whose points required grad from the start."""
    mesh = _mesh(2, order=2, n=2, seed=33, curved=0.15)
    V = FunctionSpace(mesh, "DG", 1)
    holder = {}

    class Sub(LinearAdvection):
        def viscous_volume_residual(self, u, t=0.0):
            self.lifted_gradient(u, t)                                          # a factor without a graph ...
            holder["points"].requires_grad_(True)                               # ... then the points require grad
            return super().viscous_volume_residual(u, t)
    law = Sub.from_space(V, [1.0, 0.5], diffusion=0.1)
    plain = LinearAdvection.from_space(V, [1.0, 0.5], diffusion=0.1)
    u, w = _state(V, 1, seed=15), _state(V, 1, seed=16)
    t = torch.tensor(0.0, dtype=DT)
    points = mesh.points.detach().clone()
    holder["points"] = points
    law.update_points(points)
    g = torch.autograd.grad((w * law.residual(u, t)).sum(), points)[0]
    reference = mesh.points.detach().clone().requires_grad_(True)
    plain.update_points(reference)
    _close(g, torch.autograd.grad((w * plain.residual(u, t)).sum(), reference)[0], 1e-12)


class _UpwindDiffusion(ConservationLaw):
    """A numerical flux without a physical flux (the inviscid laws allow it), with diffusion."""
    components = 1

    def numerical_flux(self, um, up, n, x, t):
        an = n[..., :1]
        return torch.where(an > 0, um, up) * an

    def max_speed(self, u, n, x, t):
        return n[..., 0].abs()

    def boundary_state(self, name, u, n, x, t):
        return torch.zeros_like(u)

    def viscous_flux(self, u, grad_u, x, t):
        return 0.01 * grad_u

    def diffusivity(self, u, x, t):
        return torch.full(u.shape[:-1], 0.01, dtype=u.dtype)


def test_numerical_flux_only_viscous_law():
    """A viscous law with numerical_flux and no flux keeps the facet fluxes, their requirements and the
    wave speed in time_step."""
    mesh = _mesh(2, n=2, seed=24)
    V = FunctionSpace(mesh, "DG", 1)
    law = _UpwindDiffusion.from_space(V)
    u = _state(V, 1, seed=6, batch=(2,))
    t = torch.tensor(0.0, dtype=DT)
    inviscid = law._inviscid_facets(u, t)                                       # the inviscid facet terms
    assert float(inviscid.abs().max()) > 1e-2
    _close(law.facet_residual(u), inviscid + law.viscous_facet_residual(u), 1e-13)
    _close(law.volume_residual(u), law.viscous_volume_residual(u), 1e-13)        # no flux: no inviscid cell term
    _close(law.residual(u), law.volume_residual(u) + law.facet_residual(u), 1e-12)
    s = 2 * 3 / law.h
    with torch.no_grad():
        lam = law._cell_speeds(u, t)
    c = law.viscous_step_factor * max(1.0, law.viscous_penalty / 3)
    _close(law.time_step(u), 0.5 * (1 / (lam * s + c * 0.01 * s * s)).min(), 1e-13)

    class NoExterior(_UpwindDiffusion):
        boundary_state = ConservationLaw.boundary_state

        def viscous_boundary_state(self, name, u, n, x, t):
            return torch.zeros_like(u)
    bad = NoExterior.from_space(V)
    for method in ("facet_residual", "residual", "rhs"):
        with pytest.raises(NotImplementedError):
            getattr(bad, method)(u)
    _close(bad.viscous_facet_residual(u), law.viscous_facet_residual(u), 1e-13)

    class NoSpeed(_UpwindDiffusion):                                            # as for the inviscid laws, time_step
        max_speed = ConservationLaw.max_speed                                   # needs max_speed or cell_speed
    slow = NoSpeed.from_space(V)
    _close(slow.rhs(u), law.rhs(u), 1e-13)                                      # the facet fluxes need no speed
    with pytest.raises(NotImplementedError):
        slow.time_step(u)


class _Switch(ConservationLaw):
    """has_viscous overridden by the public property: viscous terms only with a viscosity."""
    components = 1

    def __post_init__(self, nu=None):
        self.nu = nu

    @property
    def has_viscous(self):
        return self.nu is not None

    def flux(self, u, x, t):
        return u[..., None] * torch.ones_like(x)[..., None, :]

    def max_speed(self, u, n, x, t):
        return n.sum(-1).abs()

    def boundary_state(self, name, u, n, x, t):
        return torch.zeros_like(u)

    def viscous_flux(self, u, grad_u, x, t):
        return self.nu * grad_u

    def diffusivity(self, u, x, t):
        return torch.full(u.shape[:-1], self.nu, dtype=u.dtype)


def test_has_viscous_overridden_by_the_public_property():
    """has_viscous False (overridden) allows p = 0 although the class overrides viscous_flux."""
    mesh = _mesh(2, n=2, seed=25)
    V0, V1 = FunctionSpace(mesh, "DG", 0), FunctionSpace(mesh, "DG", 1)
    law0 = _Switch.from_space(V0)
    assert not law0.has_viscous
    u0 = _state(V0, 1, seed=7)
    assert law0.residual(u0).shape == u0.shape and float(law0.time_step(u0)) > 0
    with pytest.raises(NotImplementedError):
        _Switch.from_space(V0, nu=0.1)
    inviscid, viscous = _Switch.from_space(V1), _Switch.from_space(V1, nu=0.1)
    u1 = _state(V1, 1, seed=8)
    with pytest.raises(NotImplementedError):
        inviscid.viscous_volume_residual(u1)
    _close(viscous.residual(u1) - inviscid.residual(u1),
           viscous.viscous_volume_residual(u1) + viscous.viscous_facet_residual(u1), 1e-12)
    assert "_has_physical_viscous" not in ConservationLaw.has_viscous.__doc__


def test_overridden_split_methods_need_no_viscous_state():
    """With volume_residual / facet_residual overridden on a viscous law too: the viscous boundary
    state is required only by the methods that run."""
    mesh = _mesh(2, n=2, seed=26)
    V = FunctionSpace(mesh, "DG", 1)
    u = _state(V, 1, seed=9)

    class Custom(ConservationLaw):                                               # a boundary group, no boundary state
        components = 1

        def viscous_flux(self, u, grad_u, x, t):
            return grad_u

        def volume_residual(self, u, t=0.0):
            return 2 * u

        def facet_residual(self, u, t=0.0):
            return 3 * u
    _close(Custom.from_space(V).residual(u), 5 * u, 1e-15)

    class CustomViscous(ConservationLaw):
        components = 1

        def viscous_flux(self, u, grad_u, x, t):
            return grad_u

        def viscous_volume_residual(self, u, t=0.0):
            return 2 * u

        def viscous_facet_residual(self, u, t=0.0):
            return 3 * u
    law = CustomViscous.from_space(V)
    _close(law.volume_residual(u), 2 * u, 1e-15)
    _close(law.facet_residual(u), 3 * u, 1e-15)
    _close(law.residual(u), 5 * u, 1e-15)
    for method in ("lifted_gradient", "time_step"):                              # the base methods still need it
        with pytest.raises(NotImplementedError):
            getattr(law, method)(u)

    class OneSide(ConservationLaw):                                              # the facet part still checks
        components = 1

        def viscous_flux(self, u, grad_u, x, t):
            return grad_u

        def viscous_volume_residual(self, u, t=0.0):
            return 2 * u
    law = OneSide.from_space(V)
    _close(law.volume_residual(u), 2 * u, 1e-15)
    for method in ("facet_residual", "residual"):
        with pytest.raises(NotImplementedError):
            getattr(law, method)(u)

    class Doubled(_Heat):                                                        # overrides on a complete viscous law
        def volume_residual(self, u, t=0.0):
            return 2 * super().volume_residual(u, t)

        def facet_residual(self, u, t=0.0):
            return -super().facet_residual(u, t)
    heat, doubled = _Heat.from_space(V), Doubled.from_space(V)
    w = _state(V, 2, seed=10)
    _close(doubled.residual(w), 2 * heat.volume_residual(w) - heat.facet_residual(w), 1e-12)


def test_context_may_use_lifted_gradient():
    """_viscous_context may call lifted_gradient (which computes no context): no recursion."""
    mesh = _mesh(2, n=2, seed=27)
    V = FunctionSpace(mesh, "DG", 1)
    seen = []

    class Sensor(LinearAdvection):
        def _viscous_context(self, u, t):
            g = self.lifted_gradient(u, t)
            seen.append(tuple(g.shape))
            return g.abs().amax()
    law = Sensor.from_space(V, [1.0, 0.5], diffusion=0.1)
    plain = LinearAdvection.from_space(V, [1.0, 0.5], diffusion=0.1)
    u = _state(V, 1, seed=11, batch=(2,))
    _close(law.residual(u), plain.residual(u), 1e-13)
    _close(law.time_step(u), plain.time_step(u), 1e-14)
    assert len(seen) == 2


def test_complex_constants_raise_type_errors():
    """Complex NumPy values, complex numbers, tensors and parameters are rejected at construction and
    assignment (instead of dropping the imaginary part); complex wall temperatures from a callable too."""
    NS = CompressibleNavierStokes
    mesh = _mesh(2, n=2, seed=28)
    V = FunctionSpace(mesh, "DG", 1)
    values = (np.complex128(0.1 + 2j), np.array(0.1 + 2j), 0.1 + 2j, torch.tensor(0.1 + 2j, dtype=torch.complex128),
              torch.nn.Parameter(torch.tensor(0.1 + 2j, dtype=torch.complex128)))
    for value in values:
        with pytest.raises(TypeError):
            LinearAdvection.from_space(V, [1.0, 0.0], diffusion=value)
        with pytest.raises(TypeError):
            NS.from_space(V, mu=value, conditions={"boundary": NS.wall()})
        with pytest.raises(TypeError):
            NS.wall(temperature=value)
    law = LinearAdvection.from_space(V, [1.0, 0.0], diffusion=0.1)
    with pytest.raises(TypeError):
        law.diffusion = np.complex128(0.2 + 1j)
    assert float(law.diffusion) == pytest.approx(0.1)                          # unchanged
    for bad in (dict(velocity=np.array([0.1 + 1j, 0.0])), dict(velocity=[0.1 + 1j, 0.0])):
        with pytest.raises(TypeError):
            NS.wall(**bad)
    import warnings
    with warnings.catch_warnings():                                             # B6/C4: rejected before any check
        warnings.filterwarnings("error", message=".*imaginary part.*")          # or conversion that drops 1j
        for gamma in (np.complex128(1.4 + 1j), 1.4 + 1j, np.complex128(0.5 + 1j), torch.tensor([1.4 + 1j])):
            with pytest.raises(TypeError):
                CompressibleEuler.from_space(V, gamma=gamma, conditions={"boundary": "wall"})
        for condition in (np.array([1.0, 0.1j, 0.0, 2.5]), [1.0 + 1j], np.complex128(1.0 + 1j)):
            with pytest.raises(TypeError):
                CompressibleEuler.from_space(V, conditions={"boundary": condition})
            with pytest.raises(TypeError):
                NS.from_space(V, mu=0.1, conditions={"boundary": condition})
        for velocity in (np.array([1.0 + 1j, 0.0]), [1.0 + 1j]):
            with pytest.raises(TypeError):
                LinearAdvection.from_space(V, velocity)
        w = _state(V, 1, seed=17)
        for inflow in (lambda x, t: np.complex128(1.0 + 2j), lambda x, t: 1.0 + 2j,
                       lambda x, t: torch.full(x.shape[:-1], 1.0 + 2j, dtype=torch.complex128)):
            with pytest.raises(TypeError):
                LinearAdvection.from_space(V, [1.0, 0.5], inflow=inflow, diffusion=0.1).rhs(w)
        u = NS.conservative(torch.ones(V.n_dofs, dtype=DT), torch.zeros(V.n_dofs, 2, dtype=DT),
                            torch.ones(V.n_dofs, dtype=DT))
        for temperature in (lambda x, t: 1.0 + 2j, lambda x, t: np.complex128(1.0 + 2j),
                            lambda x, t: torch.ones(x.shape[:-1], dtype=torch.complex128)):
            ns = NS.from_space(V, mu=0.1, conditions={"boundary": NS.wall(temperature=temperature)})
            with pytest.raises(TypeError):
                ns.rhs(u)


def test_stress_takes_the_dtype_of_mu():
    """Non-tensor states take the dtype (and device) of a tensor mu."""
    NS = CompressibleNavierStokes
    u, g = [1.0, 0.0, 0.0, 2.5], [[0.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]]          # ∂_y v_x = 1
    tau = NS.stress(u, g, torch.tensor(0.1, dtype=torch.float32))
    assert tau.dtype == torch.float32 and tuple(tau.shape) == (2, 2)
    reference = NS.stress(u, g, 0.1)
    assert reference.dtype == DT
    _close(tau.double(), reference, 1e-7)
    _close(reference, torch.tensor([[0.0, 0.1], [0.1, 0.0]], dtype=DT), 1e-15)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_stress_takes_the_device_of_mu():
    NS = CompressibleNavierStokes
    u, g = [1.0, 0.0, 0.0, 2.5], [[0.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]]
    tau = NS.stress(u, g, torch.tensor(0.1, dtype=torch.float32, device="cuda"))
    assert tau.device.type == "cuda" and tau.dtype == torch.float32
    _close(tau.cpu().double(), NS.stress(u, g, 0.1), 1e-7)


def test_empty_batches_and_meshes_without_groups():
    """Batches of size zero on a mesh with boundary groups, and boundary={} on a mesh without cells."""
    mesh = _mesh(2, n=2, seed=29)
    V = FunctionSpace(mesh, "DG", 2)
    law = _Heat.from_space(V)
    E, Q = V.cell_dofs.shape[0], law.evaluator.n_quadrature
    empty = torch.zeros(0, V.n_dofs, 2, dtype=DT)
    for method in ("residual", "rhs", "volume_residual", "facet_residual", "viscous_volume_residual",
                   "viscous_facet_residual"):
        assert tuple(getattr(law, method)(empty).shape) == (0, V.n_dofs, 2), method
    assert tuple(law.lifted_gradient(empty).shape) == (0, E, Q, 2, 2)
    assert math.isinf(float(law.time_step(empty)))
    nothing = Mesh(meshio.Mesh(points=np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
                               cells=[("triangle", np.zeros((0, 3), dtype=np.int64))]))
    W = FunctionSpace(nothing, "DG", 1)
    law = _Heat.from_space(W, boundary={})
    z = torch.zeros(2, 0, 2, dtype=DT)
    for method in ("residual", "rhs", "viscous_volume_residual", "viscous_facet_residual"):
        assert tuple(getattr(law, method)(z).shape) == (2, 0, 2), method
    assert law.lifted_gradient(z).shape[:2] == (2, 0) and math.isinf(float(law.time_step(z)))


@pytest.mark.filterwarnings("ignore:.*is not tangential to the wall:UserWarning")   # walls of several orientations
def test_navier_stokes_subclass_overriding_boundary_viscous_flux():
    """A subclass of CompressibleNavierStokes that overrides boundary_viscous_flux gets it called for
    every group (it replaces the wall treatment); the public method of the base class is the flux the law uses."""
    NS = CompressibleNavierStokes
    mesh = _mesh(2, n=2, seed=30)
    V = FunctionSpace(mesh, "DG", 1)
    b = mesh.entities.boundary_facets
    groups = {"walls": b[:4], "far": b[4:]}
    far = NS.conservative(torch.tensor(1.0, dtype=DT), torch.tensor([0.2, 0.0], dtype=DT), torch.tensor(1.0, dtype=DT))
    conditions = {"walls": NS.wall(velocity=[0.1, 0.0]), "far": far}
    calls = []

    class Passthrough(NS):
        def boundary_viscous_flux(self, name, u, ub, grad_u, n, x, t):
            calls.append(name)
            return super().boundary_viscous_flux(name, u, ub, grad_u, n, x, t)

    class Insulated(NS):
        def boundary_viscous_flux(self, name, u, ub, grad_u, n, x, t):
            return torch.zeros_like(u) if name == "walls" else super().boundary_viscous_flux(name, u, ub, grad_u,
                                                                                               n, x, t)
    base = NS.from_space(V, mu=0.1, boundary=groups, conditions=conditions)
    rho = 1 + 0.1 * torch.rand(V.n_dofs, generator=torch.Generator().manual_seed(12), dtype=DT)
    u = NS.conservative(rho, 0.1 * torch.ones(V.n_dofs, 2, dtype=DT), torch.ones(V.n_dofs, dtype=DT))
    _close(Passthrough.from_space(V, mu=0.1, boundary=groups, conditions=conditions).residual(u), base.residual(u),
           1e-13)
    assert sorted(set(calls)) == ["far", "walls"]
    insulated = Insulated.from_space(V, mu=0.1, boundary=groups, conditions=conditions)
    assert float((insulated.residual(u) - base.residual(u)).abs().max()) > 1e-6
