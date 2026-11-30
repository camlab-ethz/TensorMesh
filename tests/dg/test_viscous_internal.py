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


@pytest.mark.parametrize("dim,order,family", [(2, 1, "DG"), (2, 2, "DG"), (3, 1, "DG"), (3, 2, "DG"),
                                              (2, 1, "sorted"), (2, 2, "sorted"), (3, 1, "sorted")])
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
    split.lifted_gradient(u)
    split.time_step(u)
    assert split.calls["context"] == 4
    assert "_viscous_call" not in split.__dict__

    def failing(u, grad_u, x, t):
        raise RuntimeError("an error inside a call")
    split.viscous_flux = failing                                               # instance attribute: called by the hook
    with pytest.raises(RuntimeError):
        split.residual(u)
    assert "_viscous_call" not in split.__dict__                               # the call state is cleared
    del split.viscous_flux
    split.residual(u)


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
    assert calls == []
    law.lifted_gradient(u)                                                      # available on any law
    assert calls == ["context"]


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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("order,family", [(1, "DG"), (2, "DG"), (1, "sorted")])
def test_viscous_terms_on_cuda(order, family):
    NS = CompressibleNavierStokes
    mesh = _mesh(2, order=order, n=2, seed=19, curved=0.1)
    V = FunctionSpace(mesh, _SortedDG() if family == "sorted" else "DG", 2)
    b = mesh.entities.boundary_facets
    law = NS.from_space(V, mu=0.05, boundary={"lid": b[:3], "walls": b[3:]},
                        conditions={"lid": NS.wall(velocity=lambda x, t: 0.1 * torch.ones_like(x),
                                                   temperature=1.1), "walls": NS.wall()})
    rho = 1 + 0.1 * torch.rand(2, V.n_dofs, generator=torch.Generator().manual_seed(4), dtype=DT)
    u = NS.conservative(rho, 0.1 * torch.ones(2, V.n_dofs, 2, dtype=DT), torch.ones(2, V.n_dofs, dtype=DT))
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
