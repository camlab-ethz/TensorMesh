"""Reference machinery of the tests of the viscous terms of ``tensormesh.dg`` (unit 7b), written from the mathematics.

Specification: sections 1 to 7 of the viscous design ("Unit 7b: viscous fluxes in tensormesh.dg (BR2) and
compressible Navier-Stokes", draft 3; sections 6 and 7 override the earlier ones, 7 over 6), on top of the unit-5
design (sections 9 and 10 normative). Nothing in this module calls ``tensormesh.dg``; the guards below only record
whether the feature exists.

Contents
--------
* Guards: the viscous terms (``ConservationLaw.lifted_gradient``), periodic meshes (``Mesh.make_periodic``, unit 7a),
  the two examples.
* Meshes from connectivity: a chain of three triangles (cells 0 and 2 share a vertex only), the three-tetrahedra chain
  of the unit-5 tests, structured boxes (shuffled cells, local vertex orders of both orientations), Couette strips,
  smoothly curved P2 boxes, facet selections by position, a sorted-frame discontinuous family of my own.
* The BR2 residual of sections 3.1 and 3.2, dense, on any small mesh: my own bases, facet geometry, matching points,
  normals and exact mass matrices (``tests/space/_reference.py``, self-tested there), the local liftings by dense
  solves with those mass matrices, the global lifting as their sum, the volume term with the global lifting, the
  facet terms with eta times the local lifting of each side, the boundary terms; with per-cell viscous fluxes for the
  hooks of section 7.1.
* The consistency identity of 3.3.1 written without liftings, the diffusive time step of 2.1 / 6.3 / 7.6.
* Navier-Stokes from primitive variables: my own primitive map, the gradients of v and T by autograd of a local
  affine field, the stress, the heat flux, the wall states and fluxes of 2.3 / 6.6; manufactured sources by
  automatic differentiation of exact fields.
* Exact solutions: the heat equation, the travelling decaying wave of advection-diffusion, compressible Couette flow,
  the 2-D Taylor-Green vortex.
"""
import importlib.util
import itertools
import math
from pathlib import Path

import meshio
import numpy as np
import pytest
import torch

from tensormesh import Mesh
from tensormesh.element import Tetrahedron, Triangle

from ..space import _reference as R
from . import _reference_dg as G
from ._reference_dg import DT, close  # noqa: F401  (re-exported)


# ======================================================================================
# guards
# ======================================================================================
def _viscous_present():
    """True when the viscous terms exist, or when tensormesh.dg exists but does not import (the tests then fail)."""
    if G.DG_ERROR is not None:
        return True
    if G.DG_MODULE is None:
        return False
    return hasattr(G.DG_MODULE.ConservationLaw, "lifted_gradient")


HAVE_VISCOUS = _viscous_present()
needs_viscous = pytest.mark.skipif(
    not HAVE_VISCOUS,
    reason="feature not implemented yet: ConservationLaw has no lifted_gradient (unit 7b, viscous terms)")
HAVE_PERIODIC = hasattr(Mesh, "make_periodic")
needs_periodic = pytest.mark.skipif(not HAVE_PERIODIC,
                                    reason="feature not implemented yet: periodic meshes (unit 7a)")
HAVE_CUDA = torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not HAVE_CUDA, reason="CUDA is not available")

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "fluid" / "dg_navier_stokes"


def load_example(name):
    """The example module examples/fluid/dg_navier_stokes/<name>.py (a missing file fails the test: the guard of
    the example tests is the viscous feature plus periodic meshes)."""
    path = EXAMPLES / ("%s.py" % name)
    if not path.exists():
        pytest.fail("the example %s does not exist (section 2.4)" % path)
    spec = importlib.util.spec_from_file_location("dg_ns_example_%s" % name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dg(name):
    return G.dg(name)


def law_base():
    return G.dg("ConservationLaw")


def gen(seed):
    return torch.Generator().manual_seed(seed)


# ======================================================================================
# meshes from connectivity
# ======================================================================================
#: three triangles in a chain: K0 = {0, 1, 2} and K1 = {1, 2, 3} share the edge (1, 2), K1 and K2 = {1, 3, 4} share the
#: edge (1, 3), K0 and K2 share the vertex 1 only; det J > 0, < 0, > 0; sizes 1/2, 1/2, 0.4
CHAIN_2D = (np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 0.2]]), [[0, 1, 2], [2, 3, 1], [1, 4, 3]])
#: the three tetrahedra of the unit-5 tests: K0 = {0, 1, 2, 3} shares a face with K1 = {1, 2, 3, 4} and with
#: K2 = {0, 2, 3, 5}; K1 and K2 share the edge (2, 3) only; det J < 0, > 0, < 0
CHAIN_3D = G.HAND_3D
#: (cell whose residual is tested, cell it must not depend on) of the chains
CHAIN_PAIR = {2: (0, 2), 3: (1, 2)}

_MESHES = {}


def chain_mesh(D, curved=False, seed=5):
    key = ("chain", D, curved, seed)
    if key not in _MESHES:
        coords, cells = CHAIN_2D if D == 2 else CHAIN_3D
        _MESHES[key] = G.mesh_from_cells(coords, cells, order=2 if curved else 1, curved=curved, seed=seed)
    return _MESHES[key]


def hand_mesh(D, curved=False):
    """The unit-5 hand meshes: three cells of different sizes and both orientations (G.HAND_2D / HAND_3D)."""
    key = ("hand", D, curved)
    if key not in _MESHES:
        _MESHES[key] = G.hand_mesh(D, order=2 if curved else 1, curved=curved)
    return _MESHES[key]


def fixture(name):
    """A mesh of tests/space/_reference.py (cached): small-tri, small-tri6c, small-tet, small-tet10c, ..."""
    return R.fixture(name)


def _kuhn_topology(nx, ny, nz):
    """Corner coordinates (grid indices) and cells of an nx x ny x nz grid of cubes, six Kuhn tetrahedra each."""
    ids, coords, cells = {}, [], []
    for k in range(nz + 1):
        for j in range(ny + 1):
            for i in range(nx + 1):
                ids[i, j, k] = len(coords)
                coords.append((float(i), float(j), float(k)))
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                for axes in itertools.permutations(range(3)):
                    v = [i, j, k]
                    tet = [ids[tuple(v)]]
                    for ax in axes:
                        v[ax] += 1
                        tet.append(ids[tuple(v)])
                    cells.append(tet)
    return np.array(coords, dtype=float), cells


def structured_mesh(n, lo, hi, seed=0):
    """A box [lo, hi] of n[0] x n[1] squares (two triangles each, alternating diagonals) or n[0] x n[1] x n[2] cubes
    (six Kuhn tetrahedra each; n = (m,) means m x m x m), cells shuffled, local vertex orders permuted at random (both
    orientations), no lower-dimensional block."""
    n = tuple(n)
    D = len(lo)
    if D == 2:
        coords, cells, _ = R._grid_topology(2, n)
    else:
        n = n * 3 if len(n) == 1 else n
        coords, cells = _kuhn_topology(*n)
    scale = np.array([(hi[d] - lo[d]) / n[d] for d in range(D)])
    coords = np.asarray(lo, dtype=float) + coords * scale
    rng = np.random.default_rng(seed)
    cells = [list(cells[i]) for i in rng.permutation(len(cells))]
    cells = [list(np.asarray(c)[rng.permutation(D + 1)]) for c in cells]
    etype = "triangle" if D == 2 else "tetra"
    return Mesh(meshio.Mesh(points=coords, cells=[(etype, np.asarray(cells, dtype=np.int64))]))


def curved_box(D, k, seed=0, lo=0.0, hi=1.0):
    """[lo, hi]^D of k^D boxes as P2 simplices with every node moved by the smooth warp x_i + a sin(2 x_{i+1} + 0.3 i)
    (R.warp): curved cells and boundary, an asymptotically affine family (rates are not spoiled)."""
    n = (k, k) if D == 2 else (k,)
    mesh = R.grid_mesh(D, 2, seed, n=n, affine=(np.eye(D) * (hi - lo) / k, np.full(D, lo)))
    blocks = [(key, value.cpu().numpy()) for key, value in mesh.cells.items() if key in ("triangle6", "tetra10")]
    return Mesh(meshio.Mesh(points=R.warp(mesh.points, 0.04).numpy(), cells=blocks))


def facet_centroids(mesh, facets):
    """[F, D]: the mean of the corner points of each facet (straight or curved: the corners lie on the facet)."""
    ent = mesh.entities
    ids = ent.facets.cpu()[torch.as_tensor(facets, dtype=torch.long).cpu()]
    return mesh.points.detach().cpu().to(DT)[ids].mean(1)


def boundary_facets_where(mesh, predicate):
    """The boundary facets whose centroid c [D] satisfies predicate(c) (no exact coordinate comparison)."""
    bf = mesh.entities.boundary_facets.cpu()
    c = facet_centroids(mesh, bf)
    keep = torch.tensor([bool(predicate(row)) for row in c], dtype=torch.bool)
    return bf[keep].clone()


def two_groups(mesh):
    bf = mesh.entities.boundary_facets.cpu()
    return {"a": bf[0::2].clone(), "b": bf[1::2].clone()}


class SortedDG:
    """A scalar discontinuous family of my own in the sorted frame: the nodal basis of degree ``p`` at the nodes of
    Element.get_basis(p), defined on the sorted reference cell (several table rows per evaluator). The degree is
    fixed by the object (the reference tabulation of tests/space/_reference.py passes a placeholder degree)."""
    frame = "sorted"
    mapping = "identity"
    value_shape = ()
    derivative = "grad"

    def __init__(self, p):
        self.p = int(p)
        self.name = "verifier-7b-sorted-dg-%d" % self.p

    def supports(self, cell, degree):
        return cell in (Triangle, Tetrahedron) and int(degree) == self.p

    def dofs_per_entity(self, cell, degree):
        nb = R.lagrange_nodes(cell.dim, self.p).shape[0]
        return (0,) * cell.dim + (nb,)

    def tabulate(self, cell, degree, points):
        val, grad = R.lagrange_basis(cell.dim, self.p)(torch.as_tensor(points, dtype=DT))
        return {"value": val, "grad": grad}

    def dual(self, cell, degree):
        nodes = R.lagrange_nodes(cell.dim, self.p)
        return [None] * cell.dim + [(nodes, torch.eye(nodes.shape[0], dtype=DT))]


def space(mesh, degree, family="DG"):
    from tensormesh.space import FunctionSpace
    return FunctionSpace(mesh, family, degree)


def family_args(V):
    """(family name, custom) of a space for the reference tabulation."""
    fam = V.family
    name = getattr(fam, "name", fam)
    if name == "DG":
        return "DG", None
    return "custom", fam


# ======================================================================================
# states
# ======================================================================================
def random_state(V, C, seed, scale=1.0, offset=0.0):
    return offset + scale * torch.randn(V.n_dofs, C, generator=gen(seed), dtype=DT)


def nodal_state(V, fn):
    """DOFs by the nodal property (mesh-frame DG): u[cell_dofs[K, i]] = fn(F_K(node_i)) [C]."""
    return G.nodal_state(V.mesh, V.degree, V.cell_dofs, V.n_dofs, fn)


# ======================================================================================
# dense tables
# ======================================================================================
def tables(V, order, points=None):
    """My tables of V at the library's cell rule of ``order``: x, JxW, value [E, Q, nb], der [E, Q, nb, D]."""
    name, custom = family_args(V)
    return R.tables(V.mesh, name, V.degree, G.library_rule(V.dim, order), points=points, custom=custom)


def mass_blocks(V, points=None):
    """[E, nb, nb]: int_K phi_i phi_j |det J| with my own exact rule (degree 2p + D (m - 1))."""
    name, custom = family_args(V)
    rule = G.exact_mass_rule(V.mesh, V.degree)
    T = R.tables(V.mesh, name, V.degree, rule, points=points, custom=custom)
    return torch.einsum("eqi,eq,eqj->eij", T["value"], T["JxW"], T["value"])


def trace_side(V, facets, side, order, points=None):
    """(basis {"value": [F, Qf, nb], "grad": [F, Qf, nb, D]}, cells [F]) of the cell on ``side``."""
    name, custom = family_args(V)
    return R.trace_basis(V.mesh, name, V.degree, facets, side, order, points=points, custom=custom)


def at(B, cells, U, cd):
    """(values [..., F, Q, C], gradients [..., F, Q, C, D]) of U from tables B of the cells."""
    rows = cd[torch.as_tensor(cells).cpu().long()]
    val = torch.einsum("fqn,...fnc->...fqc", B["value"].to(DT), U[..., rows, :])
    grad = torch.einsum("fqnd,...fnc->...fqcd", B["grad"].to(DT), U[..., rows, :])
    return val, grad


def bcast(value, shape):
    return G.broadcast(value, shape)


# ======================================================================================
# the dense BR2 residual (sections 3.1, 3.2)
# ======================================================================================
def dense_br2(V, U, t, vflux, groups, orders, eta, points=None, need_residual=True):
    """The BR2 terms of sections 3.1 / 3.2 with my own tables and exact mass matrices.

    vflux(u, q, x, t, cells) -> [..., C, D]: the viscous flux, ``cells`` the cell of every point row ([E] at the cell
    points, [F] the cells of the side at facet points); groups: [(facet ids, state(u, n, x, t) -> u_b, bflux)] with
    bflux(u, ub, q, n, x, t, cells) -> [..., C] or None (then G(u_b, q) . n); orders = (cell, facet) rule orders.

    Returns a dict: grad [..., E, Q, C, D] (the broken gradient at the cell points), L (the global lifting there),
    lifted = grad + L, volume / facet [..., n_dofs, C] (the viscous volume and facet residuals), bint [..., C] (the
    boundary integral of B^v), sides: per facet set the local liftings at the facet points."""
    mesh = V.mesh
    ent = mesh.entities
    D = ent.dim
    U = torch.as_tensor(U, dtype=DT)
    lead = tuple(U.shape[:-2])
    n_dofs, C = U.shape[-2:]
    cd = torch.as_tensor(V.cell_dofs).cpu().long()
    E, nb = cd.shape
    t = torch.as_tensor(t, dtype=DT)
    qo, fqo = orders
    T = tables(V, qo, points)
    uq = torch.einsum("eqn,...enc->...eqc", T["value"], U[..., cd, :])
    gq = torch.einsum("eqnd,...enc->...eqcd", T["der"], U[..., cd, :])
    Minv = torch.linalg.inv(mass_blocks(V, points))
    Lc = torch.zeros(lead + (E, nb, C, D), dtype=DT)
    sides = []

    def local_lifting(B, cells, W, alpha):
        b = torch.einsum("fqi,...fqcd->...ficd", B["value"], W)
        coef = -alpha * torch.einsum("fij,...fjcd->...ficd", Minv[cells], b)
        return torch.einsum("fqi,...ficd->...fqcd", B["value"], coef), coef

    fi = ent.interior_facets.cpu()
    if len(fi):
        geo = R.trace_geometry(mesh, fi, fqo, points=points)
        Bm, cm = trace_side(V, fi, "minus", fqo, points)
        Bp, cp = trace_side(V, fi, "plus", fqo, points)
        um, gm = at(Bm, cm, U, cd)
        up, gp = at(Bp, cp, U, cd)
        n, fxw = geo["normal"], geo["FxW"]
        W = (um - up)[..., None] * n[..., None, :] * fxw[..., None, None]
        rm, coef_m = local_lifting(Bm, cm, W, 0.5)
        rp, coef_p = local_lifting(Bp, cp, W, 0.5)
        Lc.index_add_(len(lead), cm, coef_m)
        Lc.index_add_(len(lead), cp, coef_p)
        sides.append(dict(kind="interior", facets=fi, geo=geo, Bm=Bm, Bp=Bp, cm=cm, cp=cp, um=um, up=up, gm=gm, gp=gp,
                          rm=rm, rp=rp))
    for facets, state, bflux in groups:
        facets = torch.as_tensor(facets, dtype=torch.long).cpu().reshape(-1)
        if len(facets) == 0:
            continue
        geo = R.trace_geometry(mesh, facets, fqo, points=points)
        Bm, cm = trace_side(V, facets, "minus", fqo, points)
        um, gm = at(Bm, cm, U, cd)
        n, fxw, x = geo["normal"], geo["FxW"], geo["x"]
        ub = bcast(state(um, n, x, t), um.shape)
        W = (um - ub)[..., None] * n[..., None, :] * fxw[..., None, None]
        rm, coef_m = local_lifting(Bm, cm, W, 1.0)
        Lc.index_add_(len(lead), cm, coef_m)
        sides.append(dict(kind="boundary", facets=facets, geo=geo, Bm=Bm, cm=cm, um=um, gm=gm, ub=ub, rm=rm,
                          bflux=bflux))
    L = torch.einsum("eqi,...eicd->...eqcd", T["value"], Lc)
    out = dict(grad=gq, L=L, lifted=gq + L, sides=sides, x=T["x"], JxW=T["JxW"], uq=uq)
    if not need_residual:
        return out
    volume = torch.zeros(lead + (n_dofs, C), dtype=DT)
    facet = torch.zeros(lead + (n_dofs, C), dtype=DT)
    bint = torch.zeros(lead + (C,), dtype=DT)
    Gv = bcast(vflux(uq, gq + L, T["x"], t, torch.arange(E)), uq.shape + (D,))
    G._scatter(volume, cd, -torch.einsum("eqnd,...eqcd,eq->...enc", T["der"], Gv, T["JxW"]))
    for s in sides:
        geo = s["geo"]
        n, fxw, x = geo["normal"], geo["FxW"], geo["x"]
        qm = s["gm"] + eta * s["rm"]
        if s["kind"] == "interior":
            qp = s["gp"] + eta * s["rp"]
            Gm = bcast(vflux(s["um"], qm, x, t, s["cm"]), qm.shape)
            Gp = bcast(vflux(s["up"], qp, x, t, s["cp"]), qp.shape)
            Gh = 0.5 * ((Gm + Gp) * n[..., None, :]).sum(-1)
            G._scatter(facet, cd[s["cm"]], torch.einsum("fqn,...fqc,fq->...fnc", s["Bm"]["value"], Gh, fxw))
            G._scatter(facet, cd[s["cp"]], -torch.einsum("fqn,...fqc,fq->...fnc", s["Bp"]["value"], Gh, fxw))
            s["flux"] = Gh
        else:
            if s["bflux"] is None:
                B = (bcast(vflux(s["ub"], qm, x, t, s["cm"]), qm.shape) * n[..., None, :]).sum(-1)
            else:
                B = bcast(s["bflux"](s["um"], s["ub"], qm, n, x, t, s["cm"]), s["um"].shape)
            G._scatter(facet, cd[s["cm"]], torch.einsum("fqn,...fqc,fq->...fnc", s["Bm"]["value"], B, fxw))
            bint = bint + torch.einsum("...fqc,fq->...c", B, fxw)
            s["flux"] = B
    out.update(volume=volume, facet=facet, bint=bint)
    return out


def scalar_diffusion(nu):
    """G = nu grad u (any number of components), as a reference flux."""
    def vflux(u, q, x, t, cells):
        return nu * q
    return vflux


def nonlinear_vflux(u, q, x, t, cells):
    """A state- and x-dependent nonlinear viscous flux for C = 2 (the dense-reference tests):
    G_c = (1 + 0.3 u_0^2 + 0.1 sin(x_0)) q_c + 0.2 u_c (q_0 . 1) e + 0.05 tanh(q_c) (component c, e = (1, .., 1))."""
    D = q.shape[-1]
    k = 1.0 + 0.3 * u[..., :1] ** 2 + 0.1 * torch.sin(x[..., :1]) * (1 + 0.2 * t)
    lin = k[..., None] * q
    mix = 0.2 * u[..., :, None] * q[..., :1, :].sum(-1, keepdim=True).expand(q.shape)
    return lin + mix + 0.05 * torch.tanh(q)


def consistency_rhs(V, A, U, orders, points=None):
    """3.3.1 without liftings, for a continuous u_h in the space (nodal interpolant on straight cells) and a G = A grad
    u with constant A [C, D, C, D]: R_v[i] = sum_K int_K (div G) phi_i + sum_f int_f (G+ - G-) . n {phi_i}, the cell
    divergence of G being zero for p = 1 (piecewise linear u_h). Valid for p = 1 only."""
    assert V.degree == 1
    mesh = V.mesh
    ent = mesh.entities
    cd = torch.as_tensor(V.cell_dofs).cpu().long()
    U = torch.as_tensor(U, dtype=DT)
    out = torch.zeros_like(U)
    fi = ent.interior_facets.cpu()
    qo, fqo = orders
    geo = R.trace_geometry(mesh, fi, fqo, points=points)
    Bm, cm = trace_side(V, fi, "minus", fqo, points)
    Bp, cp = trace_side(V, fi, "plus", fqo, points)
    _, gm = at(Bm, cm, U, cd)
    _, gp = at(Bp, cp, U, cd)
    Gm = torch.einsum("cdke,...fqke->...fqcd", A, gm)
    Gp = torch.einsum("cdke,...fqke->...fqcd", A, gp)
    jumpn = ((Gp - Gm) * geo["normal"][..., None, :]).sum(-1)                       # [..., F, Q, C]
    G._scatter(out, cd[cm], 0.5 * torch.einsum("fqn,...fqc,fq->...fnc", Bm["value"], jumpn, geo["FxW"]))
    G._scatter(out, cd[cp], 0.5 * torch.einsum("fqn,...fqc,fq->...fnc", Bp["value"], jumpn, geo["FxW"]))
    return out


def projection_rhs(V, fn, order, points=None):
    """b_i = int fn phi_i with the library's rule of ``order``: [n_dofs, C]; fn(x [E, Q, D]) -> [E, Q, C]."""
    T = tables(V, order, points)
    f = torch.as_tensor(fn(T["x"])).to(DT)
    out = torch.zeros(V.n_dofs, f.shape[-1], dtype=DT)
    G._scatter(out, torch.as_tensor(V.cell_dofs).cpu().long(), torch.einsum("eqi,eq,eqc->eic", T["value"], T["JxW"], f))
    return out


# ======================================================================================
# the diffusive time step (2.1, 6.3, 7.6)
# ======================================================================================
def cell_lambdas(V, U, t, orders, max_speed=None, cell_speed=None, groups=()):
    """lambda_K of unit 5 (section 2.2 / 9 item 1 / 10 item 3), [..., E]: my own, by the rules of G.time_step_reference
    (cell_speed at the cell points; at the facets max_speed with the normal (or cell_speed), both states, the
    facet's value for both cells; the exterior state where counted). ``groups``: [(facet ids, exterior or None)]."""
    mesh = V.mesh
    ent = mesh.entities
    D, E, p = ent.dim, ent.n_cell, V.degree
    qo, fqo = orders
    U = torch.as_tensor(U, dtype=DT)
    t = torch.as_tensor(t, dtype=DT)
    cd = torch.as_tensor(V.cell_dofs).cpu().long()
    if cell_speed is None:
        cell_speed = G.default_cell_speed(max_speed, D)

    def facet_speed(u, n, x):
        s = max_speed(u, n, x, t) if max_speed is not None else cell_speed(u, x, t)
        return bcast(s, u.shape[:-1])
    T = tables(V, qo)
    uq = torch.einsum("eqn,...enc->...eqc", T["value"], U[..., cd, :])
    lam = bcast(cell_speed(uq, T["x"], t), uq.shape[:-1]).amax(-1).clone()
    return _raise_from_facets(V, U, t, fqo, lam, lambda u, n, x, cells: facet_speed(u, n, x), groups)


def _raise_from_facets(V, U, t, fqo, val, point_value, groups):
    """val [..., E] raised by point_value(u, n, x, cells) [..., F, Q] at the facets: the larger of the two states of an
    interior facet for both cells; on a boundary facet the state of the cell and, where groups give a function
    state(u, n, x, t), that state too."""
    mesh = V.mesh
    ent = mesh.entities
    cd = torch.as_tensor(V.cell_dofs).cpu().long()

    def raise_cells(val, cells, s):
        for f, K in enumerate(torch.as_tensor(cells).tolist()):
            val[..., K] = torch.maximum(val[..., K], s[..., f])
        return val
    fi = ent.interior_facets.cpu()
    if len(fi):
        geo = R.trace_geometry(mesh, fi, fqo)
        Bm, cm = trace_side(V, fi, "minus", fqo)
        Bp, cp = trace_side(V, fi, "plus", fqo)
        um, _ = at(Bm, cm, U, cd)
        up, _ = at(Bp, cp, U, cd)
        s = torch.maximum(point_value(um, geo["normal"], geo["x"], cm),
                          point_value(up, geo["normal"], geo["x"], cp)).amax(-1)
        val = raise_cells(raise_cells(val, cm, s), cp, s)
    for facets, exterior in groups:
        facets = torch.as_tensor(facets, dtype=torch.long).cpu().reshape(-1)
        if len(facets) == 0:
            continue
        geo = R.trace_geometry(mesh, facets, fqo)
        Bm, cm = trace_side(V, facets, "minus", fqo)
        um, _ = at(Bm, cm, U, cd)
        s = point_value(um, geo["normal"], geo["x"], cm)
        if exterior is not None:
            ub = bcast(exterior(um, geo["normal"], geo["x"], torch.as_tensor(t, dtype=DT)), um.shape)
            s = torch.maximum(s, point_value(ub, geo["normal"], geo["x"], cm))
        val = raise_cells(val, cm, s.amax(-1))
    return val


def cell_nus(V, U, t, orders, diffusivity, groups=()):
    """nu_K of 2.1 / 6.3, [..., E]: the largest diffusivity(u, x, t, cells) at the cell points, at the facet points of
    the cell (both states, the facet's value for both cells) and at the viscous boundary state on boundary facets.
    ``groups``: [(facet ids, viscous boundary state(u, n, x, t))]."""
    mesh = V.mesh
    ent = mesh.entities
    qo, fqo = orders
    U = torch.as_tensor(U, dtype=DT)
    t = torch.as_tensor(t, dtype=DT)
    cd = torch.as_tensor(V.cell_dofs).cpu().long()
    T = tables(V, qo)
    uq = torch.einsum("eqn,...enc->...eqc", T["value"], U[..., cd, :])
    E = ent.n_cell
    nu = bcast(diffusivity(uq, T["x"], t, torch.arange(E)), uq.shape[:-1]).amax(-1).clone()

    def point_value(u, n, x, cells):
        return bcast(diffusivity(u, x, t, cells), u.shape[:-1])
    return _raise_from_facets(V, U, t, fqo, nu, point_value, groups)


def viscous_time_step(V, lam, nu, cfl, eta, c_v, mass_order, facet_order):
    """cfl min_K 1 / (lambda_K s_K + c_v max(1, eta / (D + 1)) nu_K s_K^2), s_K = (p + 1)(p + D) / h_K (2.1, 6.3, 7.6);
    the minimum over the batch too; inf where both vanish."""
    D, p = V.dim, V.degree
    h = G.cell_sizes(V.mesh, mass_order, facet_order)
    s = (p + 1) * (p + D) / h
    lam = torch.as_tensor(lam, dtype=DT)
    nu = torch.as_tensor(nu, dtype=DT)
    denominator = lam * s + c_v * max(1.0, eta / (D + 1)) * nu * s * s
    return cfl * (1.0 / denominator).min()


# ======================================================================================
# compressible Navier-Stokes from primitive variables
# ======================================================================================
GAMMA = 1.4


def ns_primitive(U, gamma=GAMMA, gas_constant=1.0):
    """(rho, v, T) of conservative states [..., D + 2]: my own map, p = (gamma - 1)(E - rho |v|^2 / 2), T = p/(rho R)."""
    rho = U[..., 0]
    v = U[..., 1:-1] / rho[..., None]
    p = (gamma - 1) * (U[..., -1] - 0.5 * rho * (v * v).sum(-1))
    return rho, v, p / (rho * gas_constant)


def ns_conservative(rho, v, T, gamma=GAMMA, gas_constant=1.0):
    p = rho * gas_constant * T
    return G.euler_conservative(rho, v, p, gamma)


def conservative_with_gradient(rho, grho, v, gv, T, gT, gamma=GAMMA, gas_constant=1.0):
    """(U [..., C], grad U [..., C, D]) of the local affine primitive fields rho + grho y, v + gv y, T + gT y at y = 0,
    by autograd of my conservative map (gv[..., i, d] = d v_i / d x_d)."""
    shape = rho.shape
    D = v.shape[-1]
    y = torch.zeros(shape + (D,), dtype=DT, requires_grad=True)
    r = rho + (grho * y).sum(-1)
    vel = v + torch.einsum("...id,...d->...i", gv, y)
    temp = T + (gT * y).sum(-1)
    U = ns_conservative(r, vel, temp, gamma, gas_constant)
    grads = torch.stack([torch.autograd.grad(U[..., c].sum(), y, retain_graph=True)[0] for c in range(D + 2)], -2)
    return U.detach(), grads.detach()


def primitive_gradients(U, gradU, gamma=GAMMA, gas_constant=1.0):
    """(rho, v, T, grad v [..., D, D] (row i: grad v_i), grad T [..., D]) of states U [..., C] with conservative
    gradients gradU [..., C, D]: the gradients by autograd of my primitive map applied to the local affine field
    U(y) = U + gradU y at y = 0 (one y per point), independent of the formulas of section 2.3."""
    U = torch.as_tensor(U, dtype=DT)
    gradU = torch.as_tensor(gradU, dtype=DT)
    shape = U.shape[:-1]
    C = U.shape[-1]
    D = C - 2
    Uf = U.reshape(-1, C)
    gf = gradU.reshape(-1, C, D)
    y = torch.zeros(Uf.shape[0], D, dtype=DT, requires_grad=True)
    field = Uf + torch.einsum("ncd,nd->nc", gf, y)
    rho, v, T = ns_primitive(field, gamma, gas_constant)
    gv = torch.stack([torch.autograd.grad(v[:, i].sum(), y, create_graph=True)[0] for i in range(D)], 1)
    gT = torch.autograd.grad(T.sum(), y, create_graph=True)[0]
    return (rho.reshape(shape), v.reshape(shape + (D,)), T.reshape(shape), gv.reshape(shape + (D, D)),
            gT.reshape(shape + (D,)))


def stress_from(gv, mu):
    """tau = mu (grad v + grad v^T - 2/3 (div v) I), gv[..., i, d] = d v_i / d x_d."""
    D = gv.shape[-1]
    div = torch.diagonal(gv, dim1=-2, dim2=-1).sum(-1)
    return mu * (gv + gv.transpose(-1, -2) - (2.0 / 3.0) * div[..., None, None] * torch.eye(D, dtype=gv.dtype))


def ns_viscous_flux(U, gradU, mu, gamma=GAMMA, prandtl=0.72, gas_constant=1.0):
    """G [..., C, D] of 2.3 from my primitive-variable gradients: G[0] = 0, G[1 + i, d] = tau_id,
    G[D + 1, d] = sum_i tau_id v_i + kappa d_d T, kappa = mu c_p / Pr, c_p = gamma R / (gamma - 1)."""
    rho, v, T, gv, gT = primitive_gradients(U, gradU, gamma, gas_constant)
    tau = stress_from(gv, mu)
    kappa = mu * gamma * gas_constant / ((gamma - 1) * prandtl)
    energy = torch.einsum("...id,...i->...d", tau, v) + kappa * gT
    zero = torch.zeros_like(gT)
    return torch.cat([zero[..., None, :], tau, energy[..., None, :]], -2).detach()


def ns_reference_flux(mu, gamma=GAMMA, prandtl=0.72, gas_constant=1.0, cell_factor=None):
    """vflux(u, q, x, t, cells) of the Navier-Stokes law for dense_br2 (cell_factor [E]: a per-cell multiplier)."""
    def vflux(u, q, x, t, cells):
        G_ = ns_viscous_flux(u, q, mu, gamma, prandtl, gas_constant)
        if cell_factor is not None:
            G_ = G_ * cell_factor[torch.as_tensor(cells).long()][:, None, None, None]
        return G_
    return vflux


def ns_diffusivity(U, mu, gamma=GAMMA, prandtl=0.72):
    """max(4/3, gamma / Pr) mu / rho (2.3)."""
    return max(4.0 / 3.0, gamma / prandtl) * mu / U[..., 0]


def wall_mirror_state(U, vw):
    """(rho, rho (2 v_w - v), E') with E' = E - rho |v|^2 / 2 + rho |2 v_w - v|^2 / 2 (2.3)."""
    rho = U[..., :1]
    v = U[..., 1:-1] / rho
    vm = 2 * vw - v
    E = U[..., -1:] - 0.5 * rho * (v * v).sum(-1, keepdim=True) + 0.5 * rho * (vm * vm).sum(-1, keepdim=True)
    return torch.cat([rho, rho * vm, E], -1)


def wall_viscous_state(U, vw, Tw=None, gamma=GAMMA, gas_constant=1.0):
    """(rho, rho v_w, E_w): E_w = rho R T_w / (gamma - 1) + rho |v_w|^2 / 2 (isothermal, Tw given) or
    E - rho |v|^2 / 2 + rho |v_w|^2 / 2 (adiabatic, Tw None) (2.3)."""
    rho = U[..., :1]
    vw = torch.as_tensor(vw, dtype=U.dtype).expand(U[..., 1:-1].shape)
    kinetic = 0.5 * rho * (vw * vw).sum(-1, keepdim=True)
    if Tw is None:
        v = U[..., 1:-1] / rho
        E = U[..., -1:] - 0.5 * rho * (v * v).sum(-1, keepdim=True) + kinetic
    else:
        Tw = torch.as_tensor(Tw, dtype=U.dtype)
        E = rho * gas_constant * Tw[..., None] / (gamma - 1) + kinetic
    return torch.cat([rho, rho * vw, E], -1)


def wall_viscous_flux(vflux, vw, adiabatic):
    """B^v of a no-slip wall: G(u_b, q) . n; adiabatic: the energy component replaced by (tau(u_b, q) n) . v_w and
    the mass component zero (6.6)."""
    def bflux(u, ub, q, n, x, t, cells):
        F = (vflux(ub, q, x, t, cells) * n[..., None, :]).sum(-1)
        if not adiabatic:
            return F
        w = torch.as_tensor(vw, dtype=F.dtype)
        work = (F[..., 1:-1] * w).sum(-1, keepdim=True)
        return torch.cat([torch.zeros_like(F[..., :1]), F[..., 1:-1], work], -1)
    return bflux


def random_ns_states(shape, D, g, rho=(0.6, 1.6), speed=0.6, temperature=(0.7, 1.4), gamma=GAMMA, gas_constant=1.0):
    shape = tuple(shape)
    r = rho[0] + (rho[1] - rho[0]) * torch.rand(shape, generator=g, dtype=DT)
    v = speed * (2 * torch.rand(shape + (D,), generator=g, dtype=DT) - 1)
    T = temperature[0] + (temperature[1] - temperature[0]) * torch.rand(shape, generator=g, dtype=DT)
    return ns_conservative(r, v, T, gamma, gas_constant)


def ns_state(V, seed, speed=0.3, rho=(0.8, 1.2), temperature=(0.8, 1.2), gas_constant=1.0):
    """Admissible conservative DOFs (for p <= 2 the interpolated states stay admissible)."""
    return random_ns_states((V.n_dofs,), V.dim, gen(seed), rho=rho, speed=speed, temperature=temperature,
                            gas_constant=gas_constant)


def derivative(y, x, create_graph=False):
    """d(sum y) / dx by autograd, zeros where y does not depend on x (constant fields of the exact solutions)."""
    if not y.requires_grad:
        return torch.zeros_like(x)
    g, = torch.autograd.grad(y.sum(), x, create_graph=create_graph, retain_graph=True, allow_unused=True)
    return torch.zeros_like(x) if g is None else g


def ns_flux_divergence(fields, x, t, mu, gamma=GAMMA, prandtl=0.72, gas_constant=1.0):
    """The manufactured source S = d_t U + div F(U) - div G(U) of exact primitive fields
    fields(x [N, D], t [N]) -> (rho [N], v [N, D], T [N]), all derivatives by autograd: [N, C]."""
    x = x.detach().clone().requires_grad_(True)
    t = t.detach().clone().requires_grad_(True)
    rho, v, T = fields(x, t)
    N, D = x.shape
    U = ns_conservative(rho, v, T, gamma, gas_constant)
    F = G.euler_flux(U, gamma)                                                  # [N, C, D]
    gv = torch.stack([derivative(v[:, i], x, create_graph=True) for i in range(D)], 1)
    gT = derivative(T, x, create_graph=True)
    tau = stress_from(gv, mu)
    kappa = mu * gamma * gas_constant / ((gamma - 1) * prandtl)
    Gv = torch.cat([torch.zeros(N, 1, D, dtype=DT), tau,
                    (torch.einsum("nid,ni->nd", tau, v) + kappa * gT)[:, None, :]], 1)
    out = []
    for c in range(U.shape[-1]):
        dUdt = derivative(U[:, c], t)
        div = 0
        for d in range(D):
            div = div + derivative(F[:, c, d] - Gv[:, c, d], x)[:, d]
        out.append(dUdt + div)
    return torch.stack(out, -1).detach()


# ======================================================================================
# exact solutions
# ======================================================================================
def heat_solution(k, nu, phase=0.3, velocity=None, offset=0.0):
    """u = offset + exp(-nu |k|^2 t) sin(k . (x - a t) + phase): the heat equation (a = 0) or the travelling decaying
    wave of advection-diffusion (constant a). fn(x [..., D], t) -> [...]."""
    k = torch.as_tensor(k, dtype=DT)
    a = None if velocity is None else torch.as_tensor(velocity, dtype=DT)

    def fn(x, t):
        t = torch.as_tensor(t, dtype=x.dtype)                    # 0-d, or one time per point ([...] of x)
        y = x if a is None else x - (t if t.dim() == 0 else t[..., None]) * a.to(x.dtype)
        return offset + torch.exp(-nu * (k * k).sum() * t) * torch.sin((y * k.to(x.dtype)).sum(-1) + phase)
    return fn


def heat_pde_residual(fn, nu, x, t, velocity=None):
    """d_t u + div(a u) - nu lap u of fn at the points (autograd), to check that the exact solutions are exact."""
    x = x.detach().clone().requires_grad_(True)
    t = t.detach().clone().requires_grad_(True)
    u = fn(x, t)
    ut = torch.autograd.grad(u.sum(), t, create_graph=True)[0]
    g = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
    lap = sum(torch.autograd.grad(g[:, d].sum(), x, retain_graph=True)[0][:, d] for d in range(x.shape[1]))
    adv = 0 if velocity is None else (g * torch.as_tensor(velocity, dtype=DT)).sum(-1)
    return ut + adv - nu * lap


COUETTE = dict(gamma=1.4, prandtl=0.72, gas_constant=1.0, p_c=1.0, T_w=1.0, mach=0.4, reynolds=3.0, H=1.0)


def couette_parameters():
    c = dict(COUETTE)
    c["U_w"] = c["mach"] * math.sqrt(c["gamma"] * c["gas_constant"] * c["T_w"])
    c["mu"] = c["U_w"] * c["H"] / c["reynolds"]
    c["c_p"] = c["gamma"] * c["gas_constant"] / (c["gamma"] - 1)
    c["tau_d"] = c["H"] ** 2 / c["mu"]
    return c


def couette_exact(x):
    """The exact Couette state of 2.4 / 7.2 at x [..., 2]: v_1 = U_w y / H, p = p_c,
    T = T_w + Pr U_w^2 / (2 c_p) (y/H)(1 - y/H), rho = p_c / (R T)."""
    c = couette_parameters()
    y = x[..., 1] / c["H"]
    T = c["T_w"] + c["prandtl"] * c["U_w"] ** 2 / (2 * c["c_p"]) * y * (1 - y)
    rho = c["p_c"] / (c["gas_constant"] * T)
    v = torch.stack([c["U_w"] * y, torch.zeros_like(y)], -1)
    return G.euler_conservative(rho, v, torch.full_like(rho, c["p_c"]), c["gamma"])


def taylor_green_2d(x, mach=0.1, gamma=GAMMA):
    """The 2-D Taylor-Green state of 6.9: v = (sin x cos y, -cos x sin y), rho = 1,
    p = p_0 + (cos 2x + cos 2y) / 4, p_0 = 1 / (gamma M_0^2)."""
    X, Y = x[..., 0], x[..., 1]
    v = torch.stack([torch.sin(X) * torch.cos(Y), -torch.cos(X) * torch.sin(Y)], -1)
    p = 1.0 / (gamma * mach ** 2) + (torch.cos(2 * X) + torch.cos(2 * Y)) / 4
    return G.euler_conservative(torch.ones_like(X), v, p, gamma)


def kinetic_energy(V, U, order):
    """(1 / |Omega|) int rho |v|^2 / 2 of a conservative DG state with my tables at the library rule ``order``."""
    T = tables(V, order)
    cd = torch.as_tensor(V.cell_dofs).cpu().long()
    uq = torch.einsum("eqn,enc->eqc", T["value"], torch.as_tensor(U, dtype=DT).detach().cpu()[cd])
    rho, m = uq[..., 0], uq[..., 1:-1]
    return float(((m * m).sum(-1) / (2 * rho) * T["JxW"]).sum() / T["JxW"].sum())


# ======================================================================================
# time stepping (my own SSPRK3)
# ======================================================================================
def integrate(rhs, u, t0, t_end, dt_of, max_steps=100000):
    """SSPRK3 (Shu-Osher form, G.ssprk3_shu_osher) from t0 to t_end with steps dt_of(t, u) (the last one shortened).
    Returns (u, steps)."""
    t, steps = float(t0), 0
    while t < t_end * (1 - 1e-12) - 1e-15:
        dt = min(float(dt_of(t, u)), t_end - t)
        u = G.ssprk3_shu_osher(rhs, t, u, dt)
        t += dt
        steps += 1
        assert steps <= max_steps, "too many steps"
    return u, steps


def rate(e_coarse, e_fine, factor=2.0):
    return math.log(e_coarse / e_fine) / math.log(factor)
