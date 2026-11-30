"""Reference machinery of the tests of ``tensormesh.dg`` (unit 5), written from the mathematics only.

Specification: sections 1 to 4 and 9 of the DG design (draft 3, "discontinuous Galerkin residuals of
conservation laws"). Nothing in this module calls ``tensormesh.dg``, the ``load`` methods of the
evaluators or the new Runge-Kutta tableaux; the guards below only record whether they exist, so that
the self-tests in ``test_reference_dg.py`` run before the feature does. The geometry, the bases, the
facet matching points and normals, the quadrature of my own and the mesh fixtures come from
``tests/space/_reference.py`` (self-tested in ``tests/space/test_reference.py``); the library's
quadrature rules (``Element.get_quadrature``) are existing infrastructure, used where a test must
integrate with the very rule the design prescribes.

Contents
--------
* Guards: ``tensormesh.dg`` (missing while ``import tensormesh.dg`` raises ImportError and there is no
  ``tensormesh/dg/``), ``SSPRK3`` / ``RK4`` in ``tensormesh.ode``, the example file.
* ``P(q)`` of section 2.2 (the smallest order >= q whose rule has positive weights) and the default
  orders of the residual, the mass, ``project`` and ``error``.
* Meshes from connectivity: hand-made meshes of three cells of different sizes and both
  orientations (straight or curved), squares ``[-L, L]^2``.
* The dense residual of section 3.1 (my own bases, matching points, facet geometry and normals),
  dense mass blocks, my own L2 projection, integral and error, my own ``time_step`` formula
  (section 2.2 with the rules of section 9, item 1).
* The compressible Euler equations: primitive / conservative variables, the flux, the speeds, the
  Rusanov flux, the wall state, HLLC twice -- the vector formulas of section 2.3 and an independent
  implementation in the rotated frame of Toro, *Riemann Solvers and Numerical Methods for Fluid
  Dynamics* (3rd ed., 2009), sections 10.4 to 10.6, with the tangential velocities as passive scalars.
* Exact solutions: the isentropic vortex of section 2.5, a density wave, translated and rotated
  advection profiles, and the residual of the PDE at any point by autograd (to check that they are
  solutions before using them).
* Runge-Kutta steps of my own: SSPRK3 in the Shu-Osher form, the classical RK4, a generic Butcher step.
"""
import math
import os
from pathlib import Path

import meshio
import numpy as np
import pytest
import torch

import tensormesh
import tensormesh.ode as tm_ode
from tensormesh import Mesh
from tensormesh.element import Line, Tetrahedron, Triangle

from ..space import _reference as R
from ..space._reference import DT, close  # noqa: F401  (re-exported for the test modules)

GAMMA = 1.4


# ======================================================================================
# guards: the feature is guarded part by part
# ======================================================================================
def _find_dg():
    """(module, None), or (None, None) while the feature does not exist, or (None, error).

    Section 4 puts the feature in ``tensormesh/dg/``. An ImportError of ``import tensormesh.dg`` while
    that directory does not exist means "not implemented yet"; with the directory present it is the
    feature's failure, kept to fail every test that asks for the feature. Any other exception
    propagates (a collection error)."""
    try:
        import tensormesh.dg as module
    except ImportError as error:
        if os.path.exists(os.path.join(os.path.dirname(tensormesh.__file__), "dg")):
            return None, error
        return None, None
    return module, None


DG_MODULE, DG_ERROR = _find_dg()
HAVE_DG = DG_MODULE is not None or DG_ERROR is not None
needs_dg = pytest.mark.skipif(
    not HAVE_DG, reason="feature not implemented yet: `import tensormesh.dg` raises ImportError and there is no "
                        "tensormesh/dg/")


def dg(name):
    """An export of ``tensormesh.dg``; a missing export or a package that does not import fails the test."""
    if DG_ERROR is not None:
        pytest.fail("tensormesh/dg/ exists, but `import tensormesh.dg` fails: %r" % (DG_ERROR,))
    if not hasattr(DG_MODULE, name):
        pytest.fail("tensormesh.dg does not export %r (section 2)" % name)
    return getattr(DG_MODULE, name)


HAVE_SSPRK3 = hasattr(tm_ode, "SSPRK3")
needs_ssprk3 = pytest.mark.skipif(not HAVE_SSPRK3,
                                  reason="feature not implemented yet: tensormesh.ode has no SSPRK3")


def ode(name):
    """``SSPRK3`` / ``RK4`` / ``ExplicitRungeKutta`` from tensormesh.ode; a missing one fails the test."""
    if not hasattr(tm_ode, name):
        pytest.fail("tensormesh.ode does not export %r (section 2.4)" % name)
    return getattr(tm_ode, name)


EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "fluid" / "dg_euler" / "isentropic_vortex.py"
needs_example = pytest.mark.skipif(not EXAMPLE.exists(),
                                   reason="feature not implemented yet: there is no %s" % EXAMPLE.name)


# ======================================================================================
# quadrature orders of section 2.2
# ======================================================================================
def cell_element(D):
    return Triangle if D == 2 else Tetrahedron


def facet_element(D):
    return Line if D == 2 else Triangle


def positive_order(element, q):
    """``P(q)``: the smallest order >= max(1, q) whose rule ``element.get_quadrature`` has only positive
    weights (computed from the rules, section 9)."""
    k = max(1, int(q))
    while True:
        w, _ = element.get_quadrature(k, DT)
        if bool((w > 0).all()):
            return k
        k += 1


def default_orders(D, p, m):
    """The orders of section 2.2 / 9, item 9, for a space of degree p on a mesh of order m."""
    cell = positive_order(cell_element(D), max(1, 2 * p, p - 1 + (D - 1) * (m - 1)))
    facet = positive_order(facet_element(D), max(2 * p + 1, p + (D - 1) * (m - 1)))
    mass = positive_order(cell_element(D), max(cell, 2 * p + D * (m - 1)))
    return dict(cell=cell, facet=facet, mass=mass,
                project=positive_order(cell_element(D), max(mass, 2 * p + 2)),
                error=positive_order(cell_element(D), max(mass, 2 * p + 4)))


def library_rule(D, order):
    """(xi [Q, D], w [Q]): ``Element.get_quadrature(order)`` of the cell in float64."""
    return R.library_rule(D, order)


# ======================================================================================
# meshes from connectivity
# ======================================================================================
#: three triangles around an interior point: |K| = 0.6, 0.75, 3.15; det J > 0, < 0, > 0; cell 2 (the
#: largest) shares an edge with each of the two small ones
HAND_2D = (np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 3.0], [0.5, 0.4]]), [[0, 1, 3], [0, 2, 3], [1, 2, 3]])
#: three tetrahedra in a chain: |K| = 1/6, 1/3, 1/10; det J < 0, > 0, < 0
HAND_3D = (np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0],
                     [-0.6, 0.3, 0.4]]),
           [[1, 0, 2, 3], [1, 2, 3, 4], [0, 2, 3, 5]])


def mesh_from_cells(coords, cells, order=1, curved=False, seed=0, eps=None):
    """A mesh of the corner coordinates [V, D] and the cells (D + 1 corner ids each, local order as
    given): order 1, or order 2 with one mid-edge node per edge, in TensorMesh slot order
    (classify_nodes), shared by the cells of the edge; ``curved`` displaces every mid-edge node
    (R._displace_mid_edge_nodes, which keeps the cells valid)."""
    coords = np.asarray(coords, dtype=float)
    D = coords.shape[1]
    element = R.cell_class(D)
    if order == 1:
        return Mesh(meshio.Mesh(points=coords, cells=[(R.ELEMENT_TYPE[D, 1], np.asarray(cells, dtype=np.int64))]))
    assert order == 2
    slots, n_interior = element.classify_nodes(2)
    assert n_interior == 0
    ledges = R.local_edges(D)
    points = [c for c in coords]
    shared, rows = {}, []
    for c in cells:
        row = []
        for kind, a, _ in slots:
            if kind == "vertex":
                row.append(int(c[a]))
                continue
            ga, gb = int(c[ledges[a][0]]), int(c[ledges[a][1]])
            key = (min(ga, gb), max(ga, gb))
            if key not in shared:
                shared[key] = len(points)
                points.append((coords[ga] + coords[gb]) / 2)
            row.append(shared[key])
        rows.append(row)
    points = np.array(points, dtype=float)
    if curved:
        R._displace_mid_edge_nodes(points, rows, element, np.random.default_rng(seed),
                                   R._default_eps(D) if eps is None else eps)
    return Mesh(meshio.Mesh(points=points, cells=[(R.ELEMENT_TYPE[D, 2], np.array(rows, dtype=np.int64))]))


def hand_mesh(D, order=1, curved=False, seed=11):
    coords, cells = HAND_2D if D == 2 else HAND_3D
    return mesh_from_cells(coords, cells, order=order, curved=curved, seed=seed)


def square_mesh(L, k, seed=0, order=1):
    """[-L, L]^2 as k x k squares, two triangles each (grid_mesh: cells shuffled, local orders covering
    every permutation, point ids scattered)."""
    return R.grid_mesh(2, order, seed, n=(k, k), affine=(np.diag([2.0 * L / k, 2.0 * L / k]), np.array([-L, -L])))


def cube_mesh(L, k, seed=0):
    """[-L, L]^3 as k^3 cubes, six Kuhn tetrahedra each."""
    return R.grid_mesh(3, 1, seed, n=(k,), affine=(np.eye(3) * (2.0 * L / k), np.array([-L, -L, -L])))


# ======================================================================================
# DG tables, states, the dense residual
# ======================================================================================
def broadcast(value, shape, what="result"):
    """A result of a user function broadcast to ``shape`` (right-aligned), in float64."""
    value = torch.as_tensor(value)
    return torch.broadcast_to(value.to(torch.promote_types(value.dtype, DT)), tuple(shape))


def nodal_state(mesh, degree, cell_dofs, n_dofs, fn, points=None):
    """DG DOFs [n_dofs, C] by the nodal property (section 3.3 of the foundation design): u[cell_dofs[K,
    i]] = fn(F_K(node_i)) [C]; a polynomial of degree <= p in physical coordinates is reproduced
    exactly on straight cells."""
    D = mesh.entities.dim
    E = mesh.entities.n_cell
    nodes = R.lagrange_nodes(D, degree)
    x, _ = R.Geometry(mesh, points=points).map(nodes)                       # [E, nb, D]
    values = torch.as_tensor(fn(x)).to(DT)                                   # [E, nb, C]
    C = values.shape[-1]
    u = torch.zeros(n_dofs, C, dtype=DT)
    u[torch.as_tensor(cell_dofs).cpu().reshape(-1)] = values.reshape(E * nodes.shape[0], C)
    return u


def cell_values(T, U, cell_dofs):
    """sum_i U[..., cell_dofs[e, i], c] T["value"][e, q, i] -> [..., E, Q, C]."""
    cd = torch.as_tensor(cell_dofs).cpu().long()
    return torch.einsum("eqn,...enc->...eqc", T["value"].to(DT), torch.as_tensor(U, dtype=DT)[..., cd, :])


def side_values(B, cells, U, cell_dofs):
    """The trace from the cells ``cells`` [F] of tables B["value"] [F, Q, nb]: [..., F, Q, C]."""
    cd = torch.as_tensor(cell_dofs).cpu().long()[torch.as_tensor(cells).cpu().long()]
    return torch.einsum("fqn,...fnc->...fqc", B["value"].to(DT), torch.as_tensor(U, dtype=DT)[..., cd, :])


def _scatter(out, dofs, local):
    """out[..., dofs[n, i], :] += local[..., n, i, :]."""
    lead = tuple(local.shape[:-3])
    idx = torch.as_tensor(dofs).cpu().long().reshape(-1)
    out.index_add_(len(lead), idx, local.reshape(lead + (idx.shape[0], local.shape[-1])))
    return out


def rusanov(flux, max_speed):
    """The Rusanov flux of section 2.2 built from plain functions flux(u, x, t) [..., C, D] and
    max_speed(u, n, x, t) [...] (broadcast)."""
    def numerical_flux(um, up, n, x, t):
        Fm = (flux(um, x, t) * n[..., None, :]).sum(-1)
        Fp = (flux(up, x, t) * n[..., None, :]).sum(-1)
        lam = torch.maximum(broadcast(max_speed(um, n, x, t), um.shape[:-1]),
                            broadcast(max_speed(up, n, x, t), up.shape[:-1]))
        return 0.5 * (Fm + Fp) - 0.5 * lam[..., None] * (up - um)
    return numerical_flux


def dense_residual(mesh, degree, cell_dofs, U, t, flux, numerical_flux, source=None, groups=(), orders=(2, 3),
                   points=None):
    """The residual of section 3.1 with my own bases, geometry, matching points and normals, at the
    library's rules of the given orders (cell, facet), for a state U [..., n_dofs, C]:

        R[i, c] = sum_K int_K (F_c . grad phi_i + S_c phi_i) - sum_int int_f Fhat_c (phi_i^- - phi_i^+)
                  - sum_bnd int_f B_c phi_i^-

    ``groups``: [(facet ids, B(u, n, x, t) -> [..., F, Q, C])]. Returns (volume, facet), each
    [..., n_dofs, C]."""
    ent = mesh.entities
    D = ent.dim
    U = torch.as_tensor(U, dtype=DT)
    lead, (n_dofs, C) = tuple(U.shape[:-2]), tuple(U.shape[-2:])
    cd = torch.as_tensor(cell_dofs).cpu().long()
    t = torch.as_tensor(t, dtype=DT)
    qo, fqo = orders
    volume = torch.zeros(lead + (n_dofs, C), dtype=DT)
    facet = torch.zeros(lead + (n_dofs, C), dtype=DT)
    if ent.n_cell:
        T = R.tables(mesh, "DG", degree, library_rule(D, qo), points=points)
        uq = cell_values(T, U, cd)
        F = broadcast(flux(uq, T["x"], t), uq.shape + (D,))
        local = torch.einsum("eqnd,...eqcd,eq->...enc", T["der"], F, T["JxW"])
        if source is not None:
            S = source(uq, T["x"], t)
            if S is not None:
                local = local + torch.einsum("eqn,...eqc,eq->...enc", T["value"], broadcast(S, uq.shape), T["JxW"])
        _scatter(volume, cd, local)
    fi = ent.interior_facets.cpu()
    if len(fi):
        G = R.trace_geometry(mesh, fi, fqo, points=points)
        Bm, cm = R.trace_basis(mesh, "DG", degree, fi, "minus", fqo, points=points)
        Bp, cp = R.trace_basis(mesh, "DG", degree, fi, "plus", fqo, points=points)
        um, up = side_values(Bm, cm, U, cd), side_values(Bp, cp, U, cd)
        Fh = broadcast(numerical_flux(um, up, G["normal"], G["x"], t), um.shape)
        _scatter(facet, cd[cm], -torch.einsum("fqn,...fqc,fq->...fnc", Bm["value"], Fh, G["FxW"]))
        _scatter(facet, cd[cp], torch.einsum("fqn,...fqc,fq->...fnc", Bp["value"], Fh, G["FxW"]))
    for facets, boundary_flux in groups:
        facets = torch.as_tensor(facets, dtype=torch.long).cpu().reshape(-1)
        if len(facets) == 0:
            continue
        G = R.trace_geometry(mesh, facets, fqo, points=points)
        Bm, cm = R.trace_basis(mesh, "DG", degree, facets, "minus", fqo, points=points)
        um = side_values(Bm, cm, U, cd)
        B = broadcast(boundary_flux(um, G["normal"], G["x"], t), um.shape)
        _scatter(facet, cd[cm], -torch.einsum("fqn,...fqc,fq->...fnc", Bm["value"], B, G["FxW"]))
    return volume, facet


def boundary_integrals(mesh, degree, cell_dofs, U, t, groups, fqo, points=None):
    """sum over the groups of int_f B_c, [..., C], with the library's facet rule of order fqo."""
    U = torch.as_tensor(U, dtype=DT)
    total = torch.zeros(tuple(U.shape[:-2]) + (U.shape[-1],), dtype=DT)
    for facets, boundary_flux in groups:
        facets = torch.as_tensor(facets, dtype=torch.long).cpu().reshape(-1)
        if len(facets) == 0:
            continue
        G = R.trace_geometry(mesh, facets, fqo, points=points)
        Bm, cm = R.trace_basis(mesh, "DG", degree, facets, "minus", fqo, points=points)
        um = side_values(Bm, cm, U, cell_dofs)
        B = broadcast(boundary_flux(um, G["normal"], G["x"], torch.as_tensor(t, dtype=DT)), um.shape)
        total = total + torch.einsum("...fqc,fq->...c", B, G["FxW"])
    return total


def source_integral(mesh, degree, cell_dofs, U, t, source, qo, points=None):
    """int_Omega S_c, [..., C], with the library's cell rule of order qo."""
    D = mesh.entities.dim
    T = R.tables(mesh, "DG", degree, library_rule(D, qo), points=points)
    uq = cell_values(T, U, cell_dofs)
    S = broadcast(source(uq, T["x"], torch.as_tensor(t, dtype=DT)), uq.shape)
    return torch.einsum("...eqc,eq->...c", S, T["JxW"])


# --------------------------------------------------------------------------------------
# mass, projection, integral, error
# --------------------------------------------------------------------------------------
def exact_mass_rule(mesh, degree):
    """My own rule, exact for phi_i phi_j |det J| (degree 2p + D (m - 1))."""
    D = mesh.entities.dim
    m = R.element_type2order[mesh.default_element_type]
    return R.own_rule_for(D, 2 * degree + D * (m - 1))


def mass_blocks(mesh, degree, rule=None, points=None):
    """[E, nb, nb]: int_K phi_i phi_j with |det J| (my own exact rule by default)."""
    T = R.tables(mesh, "DG", degree, exact_mass_rule(mesh, degree) if rule is None else rule, points=points)
    return torch.einsum("eqi,eq,eqj->eij", T["value"], T["JxW"], T["value"])


def apply_blocks(M, cell_dofs, U):
    """The block-diagonal matrix of the blocks M [E, nb, nb] applied to U [..., n_dofs, C], per component."""
    cd = torch.as_tensor(cell_dofs).cpu().long()
    U = torch.as_tensor(U, dtype=DT)
    local = torch.einsum("eij,...ejc->...eic", M, U[..., cd, :])
    out = torch.zeros_like(U)
    out[..., cd.reshape(-1), :] = local.reshape(tuple(U.shape[:-2]) + (cd.numel(), U.shape[-1]))
    return out


def solve_blocks(M, cell_dofs, R_):
    """The inverse of apply_blocks."""
    cd = torch.as_tensor(cell_dofs).cpu().long()
    R_ = torch.as_tensor(R_, dtype=DT)
    local = torch.linalg.solve(M, R_[..., cd, :])
    out = torch.zeros_like(R_)
    out[..., cd.reshape(-1), :] = local.reshape(tuple(R_.shape[:-2]) + (cd.numel(), R_.shape[-1]))
    return out


def own_projection(mesh, degree, cell_dofs, n_dofs, fn, rule, mass_rule=None, points=None):
    """M^{-1} b, b_i = sum_q JxW fn(x_q) phi_i(x_q) at ``rule`` (xi, w), M at ``mass_rule`` (my exact rule by
    default); fn(x [E, Q, D]) -> [E, Q, C]. Returns [n_dofs, C]."""
    T = R.tables(mesh, "DG", degree, rule, points=points)
    f = torch.as_tensor(fn(T["x"])).to(DT)
    if f.dim() == 2:
        f = f[..., None]
    b = torch.zeros(n_dofs, f.shape[-1], dtype=DT)
    _scatter(b, cell_dofs, torch.einsum("eqi,eq,eqc->eic", T["value"], T["JxW"], f))
    return solve_blocks(mass_blocks(mesh, degree, mass_rule, points), cell_dofs, b)


def own_integral(mesh, degree, cell_dofs, U, rule, points=None):
    T = R.tables(mesh, "DG", degree, rule, points=points)
    return torch.einsum("...eqc,eq->...c", cell_values(T, U, cell_dofs), T["JxW"])


def own_error(mesh, degree, cell_dofs, U, fn, rule, points=None):
    """sqrt(int |u_h - fn|^2) per component, [..., C], at ``rule``."""
    T = R.tables(mesh, "DG", degree, rule, points=points)
    uq = cell_values(T, U, cell_dofs)
    f = torch.as_tensor(fn(T["x"])).to(DT)
    if f.dim() == 2:
        f = f[..., None]
    return torch.sqrt(torch.einsum("...eqc,eq->...c", (uq - f) ** 2, T["JxW"]))


# --------------------------------------------------------------------------------------
# time step (section 2.2 and section 9, item 1)
# --------------------------------------------------------------------------------------
def cell_sizes(mesh, mass_order, facet_order, points=None):
    """h_K = 2 D |K| / |dK|: |K| with the rule of mass_order, |dK| from the facet weights of the facet rule
    of facet_order (section 9, item 8), [E]."""
    ent = mesh.entities
    D = ent.dim
    vol = R.tables(mesh, "DG", 0, library_rule(D, mass_order), points=points)["JxW"].sum(1)
    G = R.trace_geometry(mesh, torch.arange(ent.n_facet), facet_order, points=points)
    fm = G["FxW"].sum(1)
    fc = ent.facet_cells.cpu()
    per = torch.zeros(ent.n_cell, dtype=DT).index_add_(0, fc[:, 0], fm)
    inner = fc[:, 1] >= 0
    per.index_add_(0, fc[inner, 1], fm[inner])
    return 2 * D * vol / per


def default_cell_speed(max_speed, D):
    """sqrt(D) times the largest max_speed(u, e_d, x, t) over the coordinate directions (section 2.2)."""
    def cell_speed(u, x, t):
        out = None
        for d in range(D):
            e = torch.zeros(tuple(x.shape), dtype=DT)
            e[..., d] = 1.0
            s = broadcast(max_speed(u, e, x, t), u.shape[:-1])
            out = s if out is None else torch.maximum(out, s)
        return math.sqrt(D) * out
    return cell_speed


def time_step_reference(mesh, degree, cell_dofs, U, t, cfl, orders, max_speed=None, cell_speed=None, groups=(),
                        points=None, neighbours=True):
    """cfl min_K h_K / ((p + 1)(p + D) lambda_K) of section 2.2 with the rules of section 9, item 1.

    ``orders`` = (cell, facet, mass); ``max_speed`` / ``cell_speed``: the user functions the class
    overrides (None if not; at least one), the default cell_speed derived from max_speed when only that
    is given; ``groups``: [(facet ids, exterior(u, n, x, t) or None)], the exterior state counted where
    the class overrides boundary_state and not boundary_flux. The minimum runs over the batch.
    ``neighbours=False`` (a control only): each side of an interior facet counts its own state only."""
    ent = mesh.entities
    D, E, p = ent.dim, ent.n_cell, degree
    qo, fqo, mo = orders
    U = torch.as_tensor(U, dtype=DT)
    lead = tuple(U.shape[:-2])
    t = torch.as_tensor(t, dtype=DT)
    cd = torch.as_tensor(cell_dofs).cpu().long()
    if cell_speed is None:
        cell_speed = default_cell_speed(max_speed, D)

    def facet_speed(u, n, x):
        s = max_speed(u, n, x, t) if max_speed is not None else cell_speed(u, x, t)
        return broadcast(s, u.shape[:-1])

    lam = torch.zeros(lead + (E,), dtype=DT)
    T = R.tables(mesh, "DG", p, library_rule(D, qo), points=points)
    uq = cell_values(T, U, cd)
    lam = torch.maximum(lam, broadcast(cell_speed(uq, T["x"], t), uq.shape[:-1]).amax(-1))

    def raise_cells(lam, cells, s):
        for f, K in enumerate(torch.as_tensor(cells).tolist()):
            lam[..., K] = torch.maximum(lam[..., K], s[..., f])
        return lam

    fi = ent.interior_facets.cpu()
    if len(fi):
        G = R.trace_geometry(mesh, fi, fqo, points=points)
        Bm, cm = R.trace_basis(mesh, "DG", p, fi, "minus", fqo, points=points)
        Bp, cp = R.trace_basis(mesh, "DG", p, fi, "plus", fqo, points=points)
        sm = facet_speed(side_values(Bm, cm, U, cd), G["normal"], G["x"]).amax(-1)
        sp = facet_speed(side_values(Bp, cp, U, cd), G["normal"], G["x"]).amax(-1)
        if neighbours:
            s = torch.maximum(sm, sp)
            lam = raise_cells(raise_cells(lam, cm, s), cp, s)
        else:
            lam = raise_cells(raise_cells(lam, cm, sm), cp, sp)
    for facets, exterior in groups:
        facets = torch.as_tensor(facets, dtype=torch.long).cpu().reshape(-1)
        if len(facets) == 0:
            continue
        G = R.trace_geometry(mesh, facets, fqo, points=points)
        Bm, cm = R.trace_basis(mesh, "DG", p, facets, "minus", fqo, points=points)
        um = side_values(Bm, cm, U, cd)
        s = facet_speed(um, G["normal"], G["x"])
        if exterior is not None:
            ub = broadcast(exterior(um, G["normal"], G["x"], t), um.shape)
            s = torch.maximum(s, facet_speed(ub, G["normal"], G["x"]))
        lam = raise_cells(lam, cm, s.amax(-1))
    h = cell_sizes(mesh, mo, fqo, points=points)
    dt_K = h / ((p + 1) * (p + D) * lam)                     # inf where the speed is zero
    return cfl * dt_K.min()


# ======================================================================================
# compressible Euler
# ======================================================================================
def euler_primitive(U, gamma=GAMMA):
    U = torch.as_tensor(U)
    rho = U[..., 0]
    v = U[..., 1:-1] / rho[..., None]
    p = (gamma - 1) * (U[..., -1] - 0.5 * rho * (v * v).sum(-1))
    return rho, v, p


def euler_conservative(rho, v, p, gamma=GAMMA):
    rho, v, p = torch.as_tensor(rho), torch.as_tensor(v), torch.as_tensor(p)
    E = p / (gamma - 1) + 0.5 * rho * (v * v).sum(-1)
    return torch.cat([rho[..., None], rho[..., None] * v, E[..., None]], -1)


def euler_flux(U, gamma=GAMMA):
    """F [..., D + 2, D]: F[0, d] = rho v_d, F[1 + i, d] = rho v_i v_d + p delta_id, F[D + 1, d] = (E + p) v_d."""
    rho, v, p = euler_primitive(U, gamma)
    D = v.shape[-1]
    eye = torch.eye(D, dtype=v.dtype)
    rows = [rho[..., None] * v]
    for i in range(D):
        rows.append(rho[..., None] * v[..., i:i + 1] * v + p[..., None] * eye[i])
    rows.append((U[..., -1] + p)[..., None] * v)
    return torch.stack(rows, -2)


def euler_normal_flux(U, n, gamma=GAMMA):
    return (euler_flux(U, gamma) * n[..., None, :]).sum(-1)


def sound_speed(rho, p, gamma=GAMMA):
    return torch.sqrt(gamma * p / rho)


def euler_max_speed(U, n, gamma=GAMMA):
    rho, v, p = euler_primitive(U, gamma)
    return (v * n).sum(-1).abs() + sound_speed(rho, p, gamma)


def euler_cell_speed(U, gamma=GAMMA):
    rho, v, p = euler_primitive(U, gamma)
    return torch.linalg.vector_norm(v, dim=-1) + sound_speed(rho, p, gamma)


def euler_rusanov(UL, UR, n, gamma=GAMMA):
    lam = torch.maximum(euler_max_speed(UL, n, gamma), euler_max_speed(UR, n, gamma))
    return 0.5 * (euler_normal_flux(UL, n, gamma) + euler_normal_flux(UR, n, gamma)) - 0.5 * lam[..., None] * (UR - UL)


def euler_wall_state(U, n):
    """(rho, rho v - 2 (rho v . n) n, E): the normal momentum reflected (section 2.3)."""
    m = U[..., 1:-1]
    m = m - 2 * (m * n).sum(-1, keepdim=True) * n
    return torch.cat([U[..., :1], m, U[..., -1:]], -1)


def hllc_wave_speeds(UL, UR, n, gamma=GAMMA):
    """(S_L, S*, S_R) of section 2.3 (Davis estimates)."""
    rL, vL, pL = euler_primitive(UL, gamma)
    rR, vR, pR = euler_primitive(UR, gamma)
    qL, qR = (vL * n).sum(-1), (vR * n).sum(-1)
    cL, cR = sound_speed(rL, pL, gamma), sound_speed(rR, pR, gamma)
    SL = torch.minimum(qL - cL, qR - cR)
    SR = torch.maximum(qL + cL, qR + cR)
    Ss = (pR - pL + rL * qL * (SL - qL) - rR * qR * (SR - qR)) / (rL * (SL - qL) - rR * (SR - qR))
    return SL, Ss, SR


def hllc_design(UL, UR, n, gamma=GAMMA):
    """HLLC by the vector formulas of section 2.3 (L the minus state)."""
    SL, Ss, SR = hllc_wave_speeds(UL, UR, n, gamma)

    def star(U, S):
        rho, v, p = euler_primitive(U, gamma)
        q = (v * n).sum(-1)
        coef = rho * (S - q) / (S - Ss)
        vs = v + (Ss - q)[..., None] * n
        e = U[..., -1] / rho + (Ss - q) * (Ss + p / (rho * (S - q)))
        return torch.cat([coef[..., None], coef[..., None] * vs, (coef * e)[..., None]], -1)

    FL, FR = euler_normal_flux(UL, n, gamma), euler_normal_flux(UR, n, gamma)
    FsL = FL + SL[..., None] * (star(UL, SL) - UL)
    FsR = FR + SR[..., None] * (star(UR, SR) - UR)
    return torch.where((SL >= 0)[..., None], FL,
                       torch.where((Ss >= 0)[..., None], FsL, torch.where((SR >= 0)[..., None], FsR, FR)))


def orthonormal_frame(n):
    """[..., D, D]: rows n, t_1 (, t_2), an orthonormal frame with the unit normal first."""
    D = n.shape[-1]
    if D == 2:
        return torch.stack([n, torch.stack([-n[..., 1], n[..., 0]], -1)], -2)
    k = torch.argmin(n.abs(), dim=-1)
    a = torch.nn.functional.one_hot(k, 3).to(n.dtype)
    t1 = a - (a * n).sum(-1, keepdim=True) * n
    t1 = t1 / torch.linalg.vector_norm(t1, dim=-1, keepdim=True)
    t2 = torch.linalg.cross(n, t1)
    return torch.stack([n, t1, t2], -2)


def hllc_toro(UL, UR, n, gamma=GAMMA):
    """HLLC in the rotated frame (Toro 2009, eqs. 10.37 to 10.39 and 10.26): the momentum rotated into
    (normal, tangential) components, the one-dimensional HLLC flux with the tangential velocities as
    passive scalars, the momentum flux rotated back. Wave speeds: the Davis estimates of the design."""
    frame = orthonormal_frame(n)                                           # [..., D, D]
    D = n.shape[-1]

    def rotated(U):
        rho, E = U[..., 0], U[..., -1]
        w = torch.einsum("...ij,...j->...i", frame, U[..., 1:-1]) / rho[..., None]   # (u, w_t...)
        p = (gamma - 1) * (E - 0.5 * rho * (w * w).sum(-1))
        return rho, w, E, p

    rL, wL, EL, pL = rotated(UL)
    rR, wR, ER, pR = rotated(UR)
    uL, uR = wL[..., 0], wR[..., 0]
    cL, cR = torch.sqrt(gamma * pL / rL), torch.sqrt(gamma * pR / rR)
    SL = torch.minimum(uL - cL, uR - cR)
    SR = torch.maximum(uL + cL, uR + cR)
    Ss = (pR - pL + rL * uL * (SL - uL) - rR * uR * (SR - uR)) / (rL * (SL - uL) - rR * (SR - uR))

    def flux_1d(rho, w, E, p):
        u = w[..., 0]
        mom = rho[..., None] * u[..., None] * w
        mom = torch.cat([(mom[..., 0] + p)[..., None], mom[..., 1:]], -1)
        return torch.cat([(rho * u)[..., None], mom, (u * (E + p))[..., None]], -1)

    def state_1d(rho, w, E):
        return torch.cat([rho[..., None], rho[..., None] * w, E[..., None]], -1)

    def star_1d(rho, w, E, p, S):
        u = w[..., 0]
        coef = rho * (S - u) / (S - Ss)
        vel = torch.cat([Ss[..., None], w[..., 1:]], -1)
        energy = E / rho + (Ss - u) * (Ss + p / (rho * (S - u)))
        return torch.cat([coef[..., None], coef[..., None] * vel, (coef * energy)[..., None]], -1)

    FL, FR = flux_1d(rL, wL, EL, pL), flux_1d(rR, wR, ER, pR)
    FsL = FL + SL[..., None] * (star_1d(rL, wL, EL, pL, SL) - state_1d(rL, wL, EL))
    FsR = FR + SR[..., None] * (star_1d(rR, wR, ER, pR, SR) - state_1d(rR, wR, ER))
    F = torch.where((0 <= SL)[..., None], FL,
                    torch.where((SL < 0)[..., None] & (0 <= Ss)[..., None], FsL,
                                torch.where((0 <= SR)[..., None], FsR, FR)))
    mom = torch.einsum("...ji,...j->...i", frame, F[..., 1:1 + D])       # back: sum_j frame[j] F_j
    return torch.cat([F[..., :1], mom, F[..., -1:]], -1)


def random_euler_states(shape, D, gen, rho=(0.5, 2.0), speed=1.0, pressure=(0.4, 2.5), gamma=GAMMA):
    """Admissible conservative states [*shape, D + 2] (rho, p in the given ranges, |v_i| <= speed)."""
    shape = tuple(shape)
    r = rho[0] + (rho[1] - rho[0]) * torch.rand(shape, generator=gen, dtype=DT)
    v = speed * (2 * torch.rand(shape + (D,), generator=gen, dtype=DT) - 1)
    p = pressure[0] + (pressure[1] - pressure[0]) * torch.rand(shape, generator=gen, dtype=DT)
    return euler_conservative(r, v, p, gamma)


def random_unit_vectors(shape, D, gen):
    n = torch.randn(tuple(shape) + (D,), generator=gen, dtype=DT)
    return n / torch.linalg.vector_norm(n, dim=-1, keepdim=True)


def random_rotation(D, gen):
    Q, Rm = torch.linalg.qr(torch.randn(D, D, generator=gen, dtype=DT))
    Q = Q * torch.sign(torch.diagonal(Rm))
    if torch.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q


def rotate_state(U, Q):
    """The state with its momentum rotated by Q [D, D]."""
    return torch.cat([U[..., :1], U[..., 1:-1] @ Q.T, U[..., -1:]], -1)


# ======================================================================================
# exact solutions
# ======================================================================================
def vortex(x, t, gamma=GAMMA, beta=5.0):
    """The isentropic vortex of section 2.5: x' = x - t, y' = y - t, r^2 = x'^2 + y'^2,
    v = (1, 1) + beta / (2 pi) e^{(1 - r^2) / 2} (-y', x'), T = 1 - (gamma - 1) beta^2 / (8 gamma pi^2)
    e^{1 - r^2}, rho = T^{1 / (gamma - 1)}, p = rho^gamma. x [..., 2], t broadcast; returns [..., 4]."""
    x = torch.as_tensor(x)
    t = torch.as_tensor(t, dtype=x.dtype)
    xp, yp = x[..., 0] - t, x[..., 1] - t
    r2 = xp * xp + yp * yp
    f = beta / (2 * math.pi) * torch.exp((1 - r2) / 2)
    v = torch.stack([1 - f * yp, 1 + f * xp], -1)
    T = 1 - (gamma - 1) * beta ** 2 / (8 * gamma * math.pi ** 2) * torch.exp(1 - r2)
    rho = T ** (1 / (gamma - 1))
    return euler_conservative(rho, v, rho ** gamma, gamma)


def density_wave(x, t, k, velocity, pressure=1.0, amplitude=0.2, gamma=GAMMA):
    """rho = 1 + amplitude sin(2 pi k . (x - v t)), constant v and p: an exact solution of Euler."""
    x = torch.as_tensor(x)
    t = torch.as_tensor(t, dtype=x.dtype)
    k = torch.as_tensor(k, dtype=x.dtype)
    v = torch.as_tensor(velocity, dtype=x.dtype)
    phase = 2 * math.pi * ((x - t[..., None] * v) * k).sum(-1) if t.dim() else \
        2 * math.pi * ((x - t * v) * k).sum(-1)
    rho = 1 + amplitude * torch.sin(phase)
    return euler_conservative(rho, v.expand(x.shape), torch.full_like(rho, pressure), gamma)


def euler_pde_residual(solution, x, t, gamma=GAMMA):
    """d_t U + div F(U) of ``solution(x [N, D], t [N]) -> [N, C]`` at the points, by autograd, [N, C]."""
    x = x.detach().clone().requires_grad_(True)
    t = t.detach().clone().requires_grad_(True)
    U = solution(x, t)
    F = euler_flux(U, gamma)
    out = []
    for c in range(U.shape[-1]):
        dt = torch.autograd.grad(U[:, c].sum(), t, retain_graph=True)[0]
        div = sum(torch.autograd.grad(F[:, c, d].sum(), x, retain_graph=True)[0][:, d] for d in range(x.shape[-1]))
        out.append(dt + div)
    return torch.stack(out, -1)


def advection_pde_residual(solution, velocity, x, t):
    """d_t u + div(a u) of a scalar solution(x [N, D], t [N]) -> [N] with a(x [N, D], t [N]) -> [N, D]."""
    x = x.detach().clone().requires_grad_(True)
    t = t.detach().clone().requires_grad_(True)
    u = solution(x, t)
    flux = velocity(x, t) * u[:, None]
    dt = torch.autograd.grad(u.sum(), t, retain_graph=True)[0]
    div = sum(torch.autograd.grad(flux[:, d].sum(), x, retain_graph=True)[0][:, d] for d in range(x.shape[-1]))
    return dt + div


# ======================================================================================
# Runge-Kutta steps of my own
# ======================================================================================
SSPRK3_TABLEAU = ([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.25, 0.25, 0.0]], [1 / 6, 1 / 6, 2 / 3], [0.0, 1.0, 0.5])
RK4_TABLEAU = ([[0.0, 0.0, 0.0, 0.0], [0.5, 0.0, 0.0, 0.0], [0.0, 0.5, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
               [1 / 6, 1 / 3, 1 / 3, 1 / 6], [0.0, 0.5, 0.5, 1.0])
#: Heun's third-order scheme and Kutta's: third order, three stages, not Shu-Osher's (the controls)
HEUN3_TABLEAU = ([[0.0, 0.0, 0.0], [1 / 3, 0.0, 0.0], [0.0, 2 / 3, 0.0]], [0.25, 0.0, 0.75], [0.0, 1 / 3, 2 / 3])
KUTTA3_TABLEAU = ([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [-1.0, 2.0, 0.0]], [1 / 6, 2 / 3, 1 / 6], [0.0, 0.5, 1.0])


def ssprk3_shu_osher(f, t, u, dt):
    """One step of SSPRK(3,3) in the Shu-Osher form: u1 = u + dt f(t, u), u2 = 3/4 u + 1/4 (u1 + dt
    f(t + dt, u1)), u_new = 1/3 u + 2/3 (u2 + dt f(t + dt / 2, u2))."""
    u1 = u + dt * f(t, u)
    u2 = 0.75 * u + 0.25 * (u1 + dt * f(t + dt, u1))
    return u / 3 + 2.0 / 3.0 * (u2 + dt * f(t + 0.5 * dt, u2))


def rk4_classic(f, t, u, dt):
    k1 = f(t, u)
    k2 = f(t + dt / 2, u + dt / 2 * k1)
    k3 = f(t + dt / 2, u + dt / 2 * k2)
    k4 = f(t + dt, u + dt * k3)
    return u + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def butcher_step(tableau, f, t, u, dt):
    """One explicit Runge-Kutta step of the tableau (a, b, c) with Python-float coefficients, out of place."""
    a, b, c = tableau
    k = []
    for i in range(len(b)):
        ui = u
        for j in range(i):
            if a[i][j] != 0.0:
                ui = ui + dt * a[i][j] * k[j]
        k.append(f(t + c[i] * dt, ui))
    out = u
    for i in range(len(b)):
        if b[i] != 0.0:
            out = out + dt * b[i] * k[i]
    return out


def stability_polynomial(order):
    """R(z) = sum_{k <= order} z^k / k!: SSPRK3 (order 3) and RK4 (order 4) on u' = lambda u."""
    def Rz(z):
        out, term = torch.ones_like(z), torch.ones_like(z)
        for k in range(1, order + 1):
            term = term * z / k
            out = out + term
        return out
    return Rz


def rate(e_coarse, e_fine, factor=2.0):
    return math.log(e_coarse / e_fine) / math.log(factor)
