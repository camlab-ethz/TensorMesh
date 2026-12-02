"""My own references for the tests of unit 8.0: ``WavePort`` normalised by the discrete mode it launches.

Specification: the em-port-normalisation design (draft 1, 2026-12-02); its section 7 is normative and overrides
sections 1 to 6. Nothing here calls ``WavePort``. What is used of TensorMesh: ``Mesh``, ``mesh.entities`` and the
``Element`` node tables (mesh infrastructure, tested in tests/mesh), ``FunctionSpace.entity_dofs`` / ``cell_dofs``
(the global numbering that the port's vectors live in) and the hand-made assemblers of ``_reference.py`` for the
volume matrices. Everything about the port is mine:

* Rectangular guides built from connectivity (no gmsh): Kuhn tetrahedra of a tensor grid, optionally shuffled
  (cells, local vertex orders, point ids), warped (non-congruent port meshes) or of geometry order 2 with displaced
  mid-edge nodes, with side sets ``port1`` (z = 0), ``port2`` (z = L), ``pec`` (the walls), ``pec_x`` / ``pec_y`` (the
  walls x = const / y = const) or, for the half guide, ``pec`` and ``magnetic`` (x = a / 2); 2-D parallel-plate
  guides of triangles.
* The port's DOFs P (the DOFs of the edges and faces of the port's facets), its dense operator T over P, its vector c
  and the analytic norm m, from my own facet geometry and my own mapped N1curl basis (``_reference.facet_space_tables``
  at the library's facet rule of the port's order), and m_P = c_F^T T_FF^{-1} c_F for any Dirichlet set by a dense
  float64 solve (sections 2.1, 7.1.1).
* An independent second reference of m_P on planar ports: my own 2-D Nedelec basis on the port's triangles (Whitney
  forms; at degree 2 also the gradients of the edge bubbles and two face bubbles per triangle), numbered by my own
  edges, constrained on the edges that a geometric predicate names; on 2-D ports the L2 projection of the scalar
  trace onto P_{k-1} on every port edge.
* My rim classification (7.3): rim edges = edges of the port's facets that belong to a boundary facet outside the
  port; ratio = ||e . t||_L2(edge) / (max |n x e| sqrt(|edge|)) with a 2k + 2 point Gauss rule on the edge's own
  curve, max |n x e| over the port's facet quadrature points; Dirichlet when ratio <= sqrt(eps).
* A sparse bordered rank-one reference (7.6, test 3): the condensed system with the port terms gamma_p c_F c_F^T /
  m_P (the launched mode only) written as K E + sum_p gamma_p c_p lambda_p = 2 gamma_1 a_1 c_1,
  c_p^T E - m_P,p lambda_p = 0, solved by SciPy's sparse LU; lambda_p is the modal amplitude.
* The energy identity of 7.1.2: for lossless ports, E_D = 0 and incident amplitude a_1 at port 1,
  1 - |S11|^2 - sum_{q != 1} |S_q1|^2 = sum_p Im(gamma_p) ||E_t - t_p P_h e_p||^2_{T_p} / (Im(gamma_1) m_P,1 |a_1|^2)
  with t_p = (E_F . c_F) / m_P (no conjugation), ||E_t - t P_h e||^2_T = E_F^H T_FF E_F - |t|^2 m_P, and
  S_q1 = sqrt(Im(gamma_q) m_P,q / (Im(gamma_1) m_P,1)) t_q / a_1.
"""
import itertools
import math

import meshio
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

from tensormesh import Mesh
from tensormesh.element import Tetrahedron, Triangle

from . import _reference as R
from ._reference import DT

#: the short guide of the tests: integer cell counts for n = 1, 2, 4, 8 cells along a (h = a / n)
A, B, L = 0.02, 0.01, 0.03
#: TE10 cut-off c / (2a) = 7.49 GHz; TE20 and TE01 14.99 GHz (TE20 12.24 GHz in the plug of eps_r = 1.5)
FREQS = (9e9, 10e9, 11e9)
PLUG, PLUG_EPS = (0.005, 0.015), 1.5
C0 = R.C0
EPS64 = torch.finfo(torch.float64).eps
EPS32 = torch.finfo(torch.float32).eps


def k0_of(f):
    return 2 * math.pi * f / C0


def beta_of(f, a=A, eps_r=1.0):
    """The TE10 propagation constant sqrt(eps_r k0^2 - (pi / a)^2) (real, above cut-off)."""
    return math.sqrt(eps_r * k0_of(f) ** 2 - (math.pi / a) ** 2)


def te10(a=A, b=B, corner=(0.0, 0.0, 0.0)):
    """My TE10 profile e = -(1/a) sin(pi s / a) v^ of the rectangle at ``corner`` with edges a x^, b y^."""
    return R.te_profile(1, 0, corner, (a, 0.0, 0.0), (0.0, b, 0.0))[0]


def te(m, n, a=A, b=B, corner=(0.0, 0.0, 0.0)):
    return R.te_profile(m, n, corner, (a, 0.0, 0.0), (0.0, b, 0.0))[0]


# ======================================================================================
# meshes
# ======================================================================================
def counts(length, h):
    """max(1, round(length / h)) equal intervals (the integer-ratio guides give exact integers)."""
    return max(1, int(math.floor(length / h + 0.5)))


def axis(lo, hi, planes, h):
    """Grid coordinates from lo to hi with the given planes, each interval divided into counts(l, h) layers."""
    stops = [lo] + sorted(float(p) for p in planes) + [hi]
    out = [lo]
    for s0, s1 in zip(stops[:-1], stops[1:]):
        k = counts(s1 - s0, h)
        out += [s0 + (s1 - s0) * j / k for j in range(1, k)] + [s1]
    return np.array(out, dtype=float)


def _kuhn(shape):
    """Cells [n, 4] (grid point ids, row-major over shape) of the Kuhn split of every grid cell along its diagonal
    (0,0,0) -> (1,1,1): conforming."""
    base = np.stack(np.meshgrid(*(np.arange(s - 1) for s in shape), indexing="ij"), -1).reshape(-1, 3)
    tets = []
    for axes in itertools.permutations(range(3)):
        corner = base.copy()
        ids = [np.ravel_multi_index(corner.T, shape)]
        for ax in axes:
            corner[:, ax] += 1
            ids.append(np.ravel_multi_index(corner.T, shape))
        tets.append(np.stack(ids, 1))
    return np.stack(tets, 1).reshape(-1, 4)


def full_sides(shape):
    """Side sets of the full guide by grid indices g [m, 3, 3] of the facets' vertices."""
    top = np.array(shape) - 1

    def on(g, d, v):
        return (g[..., d] == v).all(-1)
    return {
        "port1": lambda g: on(g, 2, 0),
        "port2": lambda g: on(g, 2, top[2]),
        "pec": lambda g: on(g, 0, 0) | on(g, 0, top[0]) | on(g, 1, 0) | on(g, 1, top[1]),
        "pec_x": lambda g: on(g, 0, 0) | on(g, 0, top[0]),
        "pec_y": lambda g: on(g, 1, 0) | on(g, 1, top[1]),
    }


def half_sides(shape):
    """Side sets of the half guide x in [0, a/2]: PEC on x = 0, y = 0, y = b; natural ("magnetic") on x = a/2."""
    top = np.array(shape) - 1

    def on(g, d, v):
        return (g[..., d] == v).all(-1)
    return {
        "port1": lambda g: on(g, 2, 0),
        "port2": lambda g: on(g, 2, top[2]),
        "pec": lambda g: on(g, 0, 0) | on(g, 1, 0) | on(g, 1, top[1]),
        "magnetic": lambda g: on(g, 0, top[0]),
    }


class Guide:
    """A tetrahedral guide [x0, x1] x [y0, y1] x [z0, z1] on the grid xs x ys x zs, with side sets.

    Attributes: ``mesh``; ``grid`` [n_corner_points, 3] the grid index of every corner point (by point id, -1 rows
    for the mid-edge nodes of order 2); ``shape``; ``xs``, ``ys``, ``zs``; ``h`` = the largest grid step along x.
    ``warp(points [P, 3]) -> [P, 3]`` moves the corner points before anything else (the side sets are by grid
    index, so a warp that keeps the box keeps them). ``seed``: cells shuffled, local vertex orders permuted at
    random, point ids scattered. ``order = 2``: tetra10 with the mid-edge nodes at the edge midpoints, then
    ``curve(gu, gv, position) -> displacement [3] or None`` for each mid-edge node (gu, gv the grid indices of the
    edge's ends, position its midpoint).
    """

    def __init__(self, xs, ys, zs, sides="full", seed=None, warp=None, order=1, curve=None):
        xs, ys, zs = (np.asarray(v, dtype=float) for v in (xs, ys, zs))
        self.xs, self.ys, self.zs = xs, ys, zs
        shape = (len(xs), len(ys), len(zs))
        self.shape = shape
        self.h = float(np.max(np.diff(xs)))
        grid = np.stack(np.meshgrid(*(np.arange(s) for s in shape), indexing="ij"), -1).reshape(-1, 3)
        points = np.stack([xs[grid[:, 0]], ys[grid[:, 1]], zs[grid[:, 2]]], 1)
        if warp is not None:
            points = np.asarray(warp(points), dtype=float)
        cells = _kuhn(shape)
        rng = np.random.default_rng(seed) if seed is not None else None
        n_pts = len(points)
        if rng is not None:
            relabel = rng.permutation(n_pts)                 # old id -> new id
            new_points = np.empty_like(points)
            new_points[relabel] = points
            new_grid = np.empty_like(grid)
            new_grid[relabel] = grid
            points, grid = new_points, new_grid
            cells = relabel[cells][rng.permutation(len(cells))]
            cells = np.stack([row[rng.permutation(4)] for row in cells])
        side_fns = full_sides(shape) if sides == "full" else half_sides(shape) if sides == "half" else sides(shape)
        pairs = {name: [] for name in side_fns}
        for m in range(4):
            g = grid[cells[:, [q for q in range(4) if q != m]]]            # [n_cell, 3, 3]
            for name, fn in side_fns.items():
                ids = np.nonzero(fn(g))[0]
                pairs[name].append(np.stack([ids, np.full_like(ids, m)], 1))
        et = "tetra"
        if order == 2:
            points, cells, grid = self._p2(points, cells, grid, curve)
            et = "tetra10"
        elif order != 1:
            raise ValueError("order 1 or 2")
        self.grid = grid
        self.mesh = Mesh(meshio.Mesh(points=points, cells=[(et, cells)]))
        for name, p in pairs.items():
            self.mesh.register_side_set(name, {et: torch.from_numpy(np.concatenate(p)).long()})

    @staticmethod
    def _p2(points, cells, grid, curve):
        """tetra10 in TensorMesh order (Tetrahedron.classify_nodes(2)), mid-edge nodes shared by their edge."""
        slots, n_interior = Tetrahedron.classify_nodes(2)
        assert n_interior == 0
        ref = Tetrahedron.get_basis(2, DT).numpy()
        ledges = R.local_edges(3)
        pts = [p for p in points]
        grid_rows = [g for g in grid]
        shared = {}
        rows = []
        for c in cells:
            Xc = points[c]
            row = []
            for slot, (kind, a, j) in enumerate(slots):
                if kind == "vertex":
                    row.append(int(c[a]))
                    continue
                assert kind == "edge"
                ga, gb = int(c[ledges[a][0]]), int(c[ledges[a][1]])
                key = (min(ga, gb), max(ga, gb))
                if key not in shared:
                    xi = ref[slot]
                    lam = np.concatenate([[1.0 - xi.sum()], xi])
                    position = lam @ Xc
                    if curve is not None:
                        shift = curve(grid[key[0]], grid[key[1]], position)
                        if shift is not None:
                            position = position + np.asarray(shift, dtype=float)
                    shared[key] = len(pts)
                    pts.append(position)
                    grid_rows.append(np.array([-1, -1, -1]))
                row.append(shared[key])
            rows.append(row)
        return np.array(pts), np.array(rows, dtype=np.int64), np.array(grid_rows)

    def facets(self, name):
        return self.mesh.entities.side_set_facets(name).cpu()


def guide(n, *, half=False, planes=(), seed=None, warp=None, order=1, curve=None, length=L):
    """The short guide a = 2 cm, b = 1 cm, L = 3 cm (or the half x in [0, a/2]) with h = a / n."""
    h = A / n
    xs = axis(0.0, A / 2 if half else A, (), h)
    ys = axis(0.0, B, (), h)
    zs = axis(0.0, length, planes, h)
    return Guide(xs, ys, zs, sides="half" if half else "full", seed=seed, warp=warp, order=order, curve=curve)


def graded_warp(kx=0.5, ky=0.4):
    """Points of the box [0, A] x [0, B] x [0, L] moved by x = A g(x / A, z / L, kx), y = B g(y / B, z / L, ky),
    g(s, tau, k) = s + k tau s (1 - s): the box and its walls stay; port1 (tau = 0) keeps its grid, port2 (tau = 1)
    is graded, so the two port meshes are not congruent."""
    def warp(p):
        p = p.copy()
        tau = p[:, 2] / L
        s, t = p[:, 0] / A, p[:, 1] / B
        p[:, 0] = A * (s + kx * tau * s * (1 - s))
        p[:, 1] = B * (t + ky * tau * t * (1 - t))
        return p
    return warp


def plate(nx, ny, length, width, seed=None):
    """2-D parallel-plate guide [0, length] x [0, width]: nx x ny squares, each cut into two triangles (alternating
    diagonals), side sets port1 (x = 0), port2 (x = length), pec (y = 0 and y = width)."""
    xs, ys = np.linspace(0.0, length, nx + 1), np.linspace(0.0, width, ny + 1)
    ids, coords, grid = {}, [], []
    for j in range(ny + 1):
        for i in range(nx + 1):
            ids[i, j] = len(coords)
            coords.append((xs[i], ys[j]))
            grid.append((i, j))
    cells = []
    for j in range(ny):
        for i in range(nx):
            a, b, c, d = ids[i, j], ids[i + 1, j], ids[i, j + 1], ids[i + 1, j + 1]
            cells += [[a, b, d], [a, d, c]] if (i + j) % 2 == 0 else [[a, b, c], [b, d, c]]
    coords, cells, grid = np.array(coords), np.array(cells, dtype=np.int64), np.array(grid)
    if seed is not None:
        rng = np.random.default_rng(seed)
        relabel = rng.permutation(len(coords))
        c2, g2 = np.empty_like(coords), np.empty_like(grid)
        c2[relabel], g2[relabel] = coords, grid
        coords, grid = c2, g2
        cells = relabel[cells][rng.permutation(len(cells))]
        cells = np.stack([row[rng.permutation(3)] for row in cells])
    sides = {"port1": lambda g: (g[..., 0] == 0).all(-1), "port2": lambda g: (g[..., 0] == nx).all(-1),
             "pec": lambda g: (g[..., 1] == 0).all(-1) | (g[..., 1] == ny).all(-1)}
    pairs = {name: [] for name in sides}
    for m in range(3):
        g = grid[cells[:, [q for q in range(3) if q != m]]]
        for name, fn in sides.items():
            idx = np.nonzero(fn(g))[0]
            pairs[name].append(np.stack([idx, np.full_like(idx, m)], 1))
    mesh = Mesh(meshio.Mesh(points=coords, cells=[("triangle", cells)]))
    for name, p in pairs.items():
        mesh.register_side_set(name, {"triangle": torch.from_numpy(np.concatenate(p)).long()})
    return mesh


# ======================================================================================
# volume matrices (hand-made integrands on the assemblers of unit 2; tested there)
# ======================================================================================
def _mass(E, F):
    return (E * F).sum()


def _mass_eps(E, F, epsc):
    return epsc * (E * F).sum()


def volume(V, eps_cell=None):
    """(vol, S, M): S = int curl E . curl F, M = int eps E . F (eps per cell, 1 without eps_cell)."""
    vol = R.form_class([R.sfield("E", "F")], forward=R._curlcurl).from_spaces({"E": V})
    S = vol()
    if eps_cell is None:
        M = vol(func=_mass)
    else:
        M = vol(func=_mass_eps, element_data={"epsc": eps_cell})
    return vol, S, M


def plug_cells(mesh, z1, z2):
    """Bool [E]: the cells whose corners all lie in [z1, z2] (the grid has planes there)."""
    et = mesh.default_element_type
    z = mesh.points.detach().cpu().to(DT)[mesh.cells[et].cpu().long()[:, :4], 2]
    tol = 1e-9 * L
    inside = ((z >= z1 - tol) & (z <= z2 + tol)).all(1)
    outside = (z <= z1 + tol).all(1) | (z >= z2 - tol).all(1)
    assert bool((inside | outside).all()), "a cell straddles a plane of the plug"
    return inside


def to_scipy(K):
    """A SparseMatrix as a SciPy CSR matrix (duplicate entries summed)."""
    vals = K.values.detach().cpu().numpy()
    rows = K.row_indices.detach().cpu().numpy()
    cols = K.col_indices.detach().cpu().numpy()
    return sp.coo_matrix((vals, (rows, cols)), shape=tuple(K.shape)).tocsr()


# ======================================================================================
# the port's DOFs, rim and dense reference (sections 2.1, 7.1.1, 7.3)
# ======================================================================================
def _edge_lookup(mesh):
    return {(int(a), int(b)): i for i, (a, b) in enumerate(mesh.entities.edges.cpu().tolist())}


def facet_edges(mesh, facets, lookup=None):
    """[F, 3] my edge ids of 3-D facets: their corner pairs looked up in mesh.entities.edges."""
    lookup = _edge_lookup(mesh) if lookup is None else lookup
    tri = mesh.entities.facets.cpu()[torch.as_tensor(facets).long().cpu()]
    out = [[lookup[(min(row[i], row[j]), max(row[i], row[j]))] for i, j in ((1, 2), (0, 2), (0, 1))]
           for row in tri.tolist()]
    return torch.tensor(out, dtype=torch.long).reshape(-1, 3)


def port_dofs(V, facets, offset=0, N=None):
    """Bool [N]: P, the DOFs of the edges and faces of the port's facets (3-D), of the facets (2-D)."""
    mesh = V.mesh
    D = mesh.entities.dim
    N = offset + V.n_dofs if N is None else N
    facets = torch.as_tensor(facets).long().cpu()
    mask = torch.zeros(N, dtype=torch.bool)
    if D == 3:
        edges = torch.unique(facet_edges(mesh, facets).reshape(-1))
        mask[offset + V.entity_dofs(1)[edges].reshape(-1)] = True
        faces = V.entity_dofs(2)[facets]
        if faces.numel():
            mask[offset + faces.reshape(-1)] = True
    else:
        mask[offset + V.entity_dofs(1)[facets].reshape(-1)] = True
    return mask


def edge_dofs(V, edges, offset=0, N=None):
    """Bool [N]: the DOFs of the given edges."""
    N = offset + V.n_dofs if N is None else N
    mask = torch.zeros(N, dtype=torch.bool)
    edges = torch.as_tensor(edges).long().cpu().reshape(-1)
    if edges.numel():
        mask[offset + V.entity_dofs(1)[edges].reshape(-1)] = True
    return mask


def rim_edges(mesh, facets):
    """Ascending ids of the rim edges of 3-D facets: the edges of the facets that also belong to a boundary facet
    outside them (7.3.1)."""
    ent = mesh.entities
    facets = torch.as_tensor(facets).long().cpu()
    bnd = ent.boundary_facets.cpu()
    others = bnd[~torch.isin(bnd, facets)]
    lookup = _edge_lookup(mesh)
    mine = set(facet_edges(mesh, facets, lookup).reshape(-1).tolist())
    theirs = set(facet_edges(mesh, others, lookup).reshape(-1).tolist()) if len(others) else set()
    return torch.tensor(sorted(mine & theirs), dtype=torch.long)


def edge_ends(mesh, edges, points=None):
    """[R, 2, 3] the end points of edges (from their rows of mesh.entities.edges)."""
    pts = (mesh.points if points is None else points).detach().cpu().to(DT)
    ends = mesh.entities.edges.cpu()[torch.as_tensor(edges).long()]
    return pts[ends]


def classify_rim(mesh, facets, mode, degree, order, eps, points=None, chord=False):
    """My rim classification of 7.3.2.

    For every rim edge: ratio = ||e . t||_L2(edge) / (max |n x e| sqrt(|edge|)), with a Gauss rule of 2 k + 2 points
    on the edge's own curve (``_reference.edge_curve``: P1 or P2 from its nodes; ``chord=True``: the straight chord
    between its ends, the control), max |n x e| over the port's facet quadrature points (the library's facet rule of
    ``order`` at my facet geometry); Dirichlet where ratio <= sqrt(eps). ``mode`` a callable, evaluated in float64
    (its own dtype counts through its values). Returns {"edges", "ratio", "dirichlet", "length"}.
    """
    facets = torch.as_tensor(facets).long().cpu()
    rim = rim_edges(mesh, facets)
    geo = R.facet_geometry(mesh, facets, R.library_facet_rule(3, order), points=points)
    e_f = mode(geo["x"]).detach().cpu().to(DT)
    top = R.tangential(geo["normal"], e_f).norm(dim=-1).max()
    r, w = R.gauss_01(2 * degree + 2)
    nodes = R.edge_nodes(mesh)[rim]
    if chord:
        nodes = nodes[:, :2]
    x, t = R.edge_curve(mesh.points if points is None else points, nodes, r)
    e = mode(x).detach().cpu().to(DT)
    jac = t.norm(dim=-1)
    et = (e * t).sum(-1) / jac
    l2 = torch.sqrt((w * et * et * jac).sum(-1))
    length = (w * jac).sum(-1)
    ratio = l2 / (top * torch.sqrt(length))
    return {"edges": rim, "ratio": ratio, "dirichlet": ratio <= math.sqrt(eps), "length": length}


def dense_port(V, facets, mode, order=None, points=None, offset=0, N=None):
    """My dense reference of one port on the global numbering of ``V`` (lifted by ``offset`` into [N]).

    c [N] = sum FxW (n x e) . (n x phi_i), T [|P|, |P|] = sum FxW (n x phi_i) . (n x phi_j) over my P, m = sum FxW
    |n x e|^2, from ``_reference.facet_space_tables`` (my facet geometry, curved measure, outward normal and mapped
    N1curl basis of the cell behind each facet) at the library's facet rule of ``order`` (default 2 k), placed with
    ``V.cell_dofs``. ``mode``: a callable at my facet points or a tensor [F, Q, D]. Checks that the local entries
    outside P vanish and that every DOF of P has a trace (T_ii > 0).
    """
    mesh = V.mesh
    D = mesh.entities.dim
    k = V.degree
    order = 2 * k if order is None else order
    N = offset + V.n_dofs if N is None else N
    facets = torch.as_tensor(facets).long().cpu()
    t = R.facet_space_tables(mesh, "N1curl", k, facets, R.library_facet_rule(D, order), points=points)
    e = mode(t["x"]) if callable(mode) else torch.as_tensor(mode)
    e = e.detach().cpu().to(DT)
    assert tuple(e.shape) == tuple(t["x"].shape)
    nrm, w = t["normal"], t["FxW"]
    te_ = R.tangential(nrm, e)
    tp = R.tangential(nrm[:, :, None, :], t["value"])
    if D == 2:
        c_loc = torch.einsum("fq,fq,fqi->fi", w, te_, tp)
        T_loc = torch.einsum("fq,fqi,fqj->fij", w, tp, tp)
        m = (w * te_ * te_).sum()
        top = te_.abs().max()
    else:
        c_loc = torch.einsum("fq,fqd,fqid->fi", w, te_, tp)
        T_loc = torch.einsum("fq,fqid,fqjd->fij", w, tp, tp)
        m = (w * (te_ * te_).sum(-1)).sum()
        top = te_.norm(dim=-1).max()
    dofs = offset + V.cell_dofs.cpu().long()[t["cells"]]                         # [F, nb]
    c = torch.zeros(N, dtype=DT)
    c.index_put_((dofs.reshape(-1),), c_loc.reshape(-1), accumulate=True)
    P = port_dofs(V, facets, offset, N)
    idx = torch.nonzero(P).reshape(-1)
    loc = torch.full((N,), -1, dtype=torch.long)
    loc[idx] = torch.arange(len(idx))
    ld = loc[dofs]
    inside = ld >= 0
    pair = inside[:, :, None] & inside[:, None, :]
    scale = float(T_loc.abs().max())
    if bool((~pair).any()):
        assert float(T_loc[~pair].abs().max()) <= 1e-12 * scale, "a DOF outside my P has a trace on the port"
        assert float(c_loc[~inside].abs().max()) <= 1e-12 * float(c_loc.abs().max()), "c outside my P"
    rows = ld[:, :, None].expand_as(T_loc)
    cols = ld[:, None, :].expand_as(T_loc)
    T = torch.zeros(len(idx), len(idx), dtype=DT)
    T.index_put_((rows[pair], cols[pair]), T_loc[pair], accumulate=True)
    assert bool((torch.diagonal(T) > 1e-12 * scale).all()), "a DOF of my P has no tangential trace"
    return {"c": c, "T": T, "P": P, "idx": idx, "m": float(m), "top": float(top), "x": t["x"], "normal": nrm,
            "FxW": w, "value": t["value"], "cells": t["cells"], "dofs": dofs, "N": N}


def projection(ref, D_mask=None):
    """(m_P, F, u_F): m_P = c_F^T T_FF^{-1} c_F with F = P minus ``D_mask`` (none: m_full); u_F [N] the
    coefficients of P_h e (zero outside F); dense float64 solve."""
    P, idx = ref["P"], ref["idx"]
    D_mask = torch.zeros_like(P) if D_mask is None else D_mask.cpu()
    keep = ~D_mask[idx]
    T_FF = ref["T"][keep][:, keep]
    c_F = ref["c"][idx][keep]
    u = torch.linalg.solve(T_FF, c_F)
    u_full = torch.zeros(ref["N"], dtype=DT)
    u_full[idx[keep]] = u
    return float(c_F @ u), P & ~D_mask, u_full


def readout(ref, D_mask, E):
    """(t, rho, m_P) of a field E [..., N] on the port: t = (E_F . c_F) / m_P (no conjugation),
    rho = ||E_t - t P_h e||^2_T = E_F^H T_FF E_F - |t|^2 m_P (2.2, 7.1.2), with my c, T, m_P."""
    m_P, F, _ = projection(ref, D_mask)
    idx = ref["idx"]
    keep = F[idx]
    E = torch.as_tensor(E).detach().cpu().to(torch.complex128)
    EF = E[..., idx[keep]]
    c_F = ref["c"][idx[keep]].to(torch.complex128)
    T_FF = ref["T"][keep][:, keep].to(torch.complex128)
    t = (EF @ c_F) / m_P
    energy = (EF.conj() * (EF @ T_FF.T)).sum(-1).real
    return t, energy - (t.abs() ** 2) * m_P, m_P


# ======================================================================================
# an independent second reference of m_P on planar 3-D ports and on 2-D ports
# ======================================================================================
def face_projection(mesh, facets, mode, degree, order, constrained, points=None):
    """m, m_P and m_full of a planar port with straight facets from my own 2-D Nedelec basis on its triangles.

    Degree 1: the Whitney forms w_ij = l_i grad l_j - l_j grad l_i of the edges (i < j by point id: one orientation
    per edge). Degree 2: also g_ij = grad(l_i l_j) per edge and the face bubbles l_0 w_12, l_1 w_02 per triangle (8
    per triangle, a basis of the degree-2 first-kind space). Surface gradients from the corners; barycentrics of the
    quadrature points (the library's facet rule of ``order`` at my facet geometry); T and c from the tangential part
    of e. ``constrained(p, q)`` for the end points p, q [3] of an edge: True when its edge functions are removed (a
    Dirichlet edge). Independent of the library's basis, numbering and of my rim classification.
    """
    if degree not in (1, 2):
        raise NotImplementedError("face_projection: degree 1 or 2")
    facets = torch.as_tensor(facets).long().cpu()
    geo = R.facet_geometry(mesh, facets, R.library_facet_rule(3, order), points=points)
    x, w = geo["x"], geo["FxW"]
    e = mode(x) if callable(mode) else torch.as_tensor(mode)
    e = e.detach().cpu().to(DT)
    pts = (mesh.points if points is None else points).detach().cpu().to(DT)
    tri = mesh.entities.facets.cpu()[facets]                                      # [F, 3] ascending point ids
    P0, P1, P2 = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
    E1, E2 = P1 - P0, P2 - P0
    G = torch.stack([torch.stack([(E1 * E1).sum(-1), (E1 * E2).sum(-1)], -1),
                     torch.stack([(E2 * E1).sum(-1), (E2 * E2).sum(-1)], -1)], -2)
    Gi = torch.linalg.inv(G)
    g1 = Gi[:, 0, 0, None] * E1 + Gi[:, 0, 1, None] * E2
    g2 = Gi[:, 1, 0, None] * E1 + Gi[:, 1, 1, None] * E2
    grads = torch.stack([-(g1 + g2), g1, g2], 1)                                  # [F, 3 (vertex), 3]
    d = x - P0[:, None]
    l1, l2 = (d * g1[:, None]).sum(-1), (d * g2[:, None]).sum(-1)
    lam = torch.stack([1 - l1 - l2, l1, l2], -1)                                  # [F, Q, 3]
    back = torch.einsum("fqa,fad->fqd", lam, torch.stack([P0, P1, P2], 1))
    assert float((back - x).abs().max()) <= 1e-12 * float(pts.abs().max()), "the port is not planar / straight"
    nrm = torch.linalg.cross(E1, E2)
    nrm = nrm / nrm.norm(dim=-1, keepdim=True)
    e_t = e - (e * nrm[:, None]).sum(-1, keepdim=True) * nrm[:, None]

    def whitney(i, j):
        return lam[..., i, None] * grads[:, None, j] - lam[..., j, None] * grads[:, None, i]

    keys, values = [], []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        keys.append([("w", int(a), int(b)) for a, b in zip(tri[:, i], tri[:, j])])
        values.append(whitney(i, j))
        if degree == 2:
            keys.append([("g", int(a), int(b)) for a, b in zip(tri[:, i], tri[:, j])])
            values.append(lam[..., i, None] * grads[:, None, j] + lam[..., j, None] * grads[:, None, i])
    if degree == 2:
        for slot, (a, (i, j)) in enumerate(((0, (1, 2)), (1, (0, 2)))):
            keys.append([("b", int(f), slot) for f in facets])
            values.append(lam[..., a, None] * whitney(i, j))
    index = {}
    for col in keys:
        for key in col:
            index.setdefault(key, len(index))
    n = len(index)
    gid = torch.tensor([[index[col[f]] for col in keys] for f in range(len(facets))], dtype=torch.long)
    phi = torch.stack(values, 2)                                                  # [F, Q, nb, 3]
    c_loc = torch.einsum("fq,fqd,fqid->fi", w, e_t, phi)
    T_loc = torch.einsum("fq,fqid,fqjd->fij", w, phi, phi)
    c = torch.zeros(n, dtype=DT).index_put_((gid.reshape(-1),), c_loc.reshape(-1), accumulate=True)
    T = torch.zeros(n, n, dtype=DT)
    T.index_put_((gid[:, :, None].expand_as(T_loc).reshape(-1), gid[:, None, :].expand_as(T_loc).reshape(-1)),
                 T_loc.reshape(-1), accumulate=True)
    m = float((w * (e_t * e_t).sum(-1)).sum())
    fixed = torch.zeros(n, dtype=torch.bool)
    for key, i in index.items():
        if key[0] in ("w", "g") and constrained(pts[key[1]], pts[key[2]]):
            fixed[i] = True
    free = ~fixed
    m_full = float(c @ torch.linalg.solve(T, c))
    m_P = float(c[free] @ torch.linalg.solve(T[free][:, free], c[free]))
    return {"m": m, "m_P": m_P, "m_full": m_full, "n": n, "n_fixed": int(fixed.sum())}


def on_planes(*planes, tol=1e-9):
    """constrained(p, q) for face_projection: both ends on one of the planes (axis, value)."""
    def constrained(p, q):
        return any(abs(float(p[ax]) - v) <= tol * L and abs(float(q[ax]) - v) <= tol * L for ax, v in planes)
    return constrained


PEC_PLANES = ((0, 0.0), (0, A), (1, 0.0), (1, B))


def line_projection(mesh, facets, mode, degree, order, excluded=()):
    """2-D port: (m, m_P) with m_P the sum over the port's edges (minus the ``excluded`` facet ids) of the
    L2(edge) projection of the scalar trace n x e onto P_{k-1} in the edge's parameter, by the library's line rule
    of ``order`` at my facet geometry. The trace space of N1curl of degree k on a 2-D port edge is P_{k-1}."""
    facets = torch.as_tensor(facets).long().cpu()
    geo = R.facet_geometry(mesh, facets, R.library_facet_rule(2, order))
    x, w, nrm, r = geo["x"], geo["FxW"], geo["normal"], geo["r"]
    e = (mode(x) if callable(mode) else torch.as_tensor(mode)).detach().cpu().to(DT)
    te_ = R.tangential(nrm, e)                                                     # [F, Q]
    m = float((w * te_ * te_).sum())
    Vm = torch.stack([(r[:, 0] - 0.5) ** j for j in range(degree)], -1)           # [Q, k]
    G = torch.einsum("fq,qi,qj->fij", w, Vm, Vm)
    b = torch.einsum("fq,fq,qi->fi", w, te_, Vm)
    per_edge = torch.einsum("fi,fi->f", b, torch.linalg.solve(G, b[..., None])[..., 0])
    keep = ~torch.isin(facets, torch.as_tensor(list(excluded), dtype=torch.long))
    return m, float(per_edge[keep].sum()), float(per_edge.sum())


# ======================================================================================
# solves: the port pipeline's system, my bordered rank-one reference, the energy identity
# ======================================================================================
def condensed_solve(A_sparse, rhs, dirichlet_mask):
    """E [N] complex128 of A E = rhs with E = 0 on ``dirichlet_mask`` (static condensation, SciPy sparse LU)."""
    Asp = to_scipy(A_sparse).astype(np.complex128)
    free = ~dirichlet_mask.cpu().numpy()
    Aff = Asp[free][:, free].tocsc()
    b = torch.as_tensor(rhs).detach().cpu().to(torch.complex128).numpy()[free]
    E = np.zeros(Asp.shape[0], dtype=np.complex128)
    E[free] = spla.splu(Aff).solve(b)
    return torch.from_numpy(E)


def bordered_rank_one(S, M, k0, pec_mask, ports, gammas, drive=0, amplitude=1.0):
    """My sparse bordered rank-one reference (7.6 test 3, measurement variant c2).

    K = S - k0^2 M on the free DOFs (``pec_mask`` removed); for every port p, (c_p [N], m_P,p) mine: the port term
    gamma_p c_F c_F^T / m_P (the launched mode alone, no remainder) written with lambda_p = c_p^T E / m_P,p:
    [[K, gamma_p c_p], [c_p^T, -m_P,p]] [E; lambda] = [2 gamma_d a c_d; 0]. Returns (lambda [P] complex128, E [N])."""
    K = to_scipy(S).astype(np.complex128) - (k0 ** 2) * to_scipy(M).astype(np.complex128)
    free = ~pec_mask.cpu().numpy()
    Kff = K[free][:, free]
    nf = int(free.sum())
    cols = [np.asarray(p[0].detach().cpu().numpy(), dtype=np.complex128)[free] for p in ports]
    Bm = sp.csc_matrix(np.stack([g * c for g, c in zip(gammas, cols)], 1))
    Cm = sp.csc_matrix(np.stack(cols, 0))
    Dm = sp.diags([-float(p[1]) for p in ports]).astype(np.complex128)
    big = sp.bmat([[Kff, Bm], [Cm, Dm]], format="csc")
    rhs = np.zeros(nf + len(ports), dtype=np.complex128)
    rhs[:nf] = 2 * gammas[drive] * amplitude * cols[drive]
    sol = spla.splu(big).solve(rhs)
    E = np.zeros(K.shape[0], dtype=np.complex128)
    E[free] = sol[:nf]
    return torch.from_numpy(sol[nf:].copy()), torch.from_numpy(E)


def energy_identity(E, refs, masks, gammas, drive=0, amplitude=1.0):
    """7.1.2 with my quantities: returns (lost, rhs, S) for the field E [N]: S[q] = S_q,drive by the general
    formula (S[drive] = t_drive / a - 1), lost = 1 - sum |S|^2, rhs = sum_p Im(g_p) rho_p / (Im(g_d) m_P,d |a|^2)."""
    ts, rhos, mps = [], [], []
    for ref, mask in zip(refs, masks):
        t, rho, m_P = readout(ref, mask, E)
        ts.append(complex(t))
        rhos.append(float(rho))
        mps.append(m_P)
    gi = [complex(g).imag for g in gammas]
    a = complex(amplitude)
    S = []
    for q in range(len(refs)):
        if q == drive:
            S.append(ts[q] / a - 1)
        else:
            S.append(math.sqrt(gi[q] * mps[q] / (gi[drive] * mps[drive])) * ts[q] / a)
    lost = 1 - sum(abs(s) ** 2 for s in S)
    rhs = sum(g * r for g, r in zip(gi, rhos)) / (gi[drive] * mps[drive] * abs(a) ** 2)
    return lost, rhs, S
