"""My own references for the tests of unit 8a: multi-mode wave ports and bordered port systems.

Specification: em-ports-pml design, 8a only: sections 1, 2, 9.1, 10, 11, 12 (precedence 12 > 11 > 10 > 9.1 > 2).
Nothing here calls the 8a feature (``rectangular_modes``, ``MultiModeWavePort``, ``PortSystem``, ``structured_box``).
What is used of TensorMesh is what the unit-8.0 references use (``Mesh``, ``mesh.entities``, the element tables,
``FunctionSpace`` numbering, the hand-made assemblers of ``_reference.py``). Everything about the ports is mine:

* the TE and TM profiles of a rectangle (9.1.2) and their norms ``norm_hint`` by a Gauss product rule, my own mode
  enumeration (sorted by kc, ties within 1e-12 by TE before TM, then (m, n)); the admittances of 2.2 / 9.1.3;
* guides built from connectivity (``_port_norm_reference.Guide``) and my own Kuhn box with cutouts (iris, step);
* the dense multi-mode port (10.2, 11.3, 11.4): per-mode rim classification of 8.0 (7.3), intersected over the modes
  (11.7); P, T over P, c_k and m_k from my facet geometry and basis; F = P minus the Dirichlet DOFs,
  G = C_F^T T_FF^-1 C_F, the equilibrated G^ and W_F = C^_F G^^-1/2 by my own symmetric eigendecomposition;
* my own bordered solve (unscaled border: corner -1/d, d = gamma_k - gamma_r, a sparse LU) and the S-parameters of
  10.4 / 12: S_(q,l),(p,k) = (t_(q,l) - delta) sqrt(gamma_(q,l)) / sqrt(gamma_(p,k)), t = W^T E.
"""
import cmath
import itertools
import math

import meshio
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

from tensormesh import Mesh

from . import _port_norm_reference as PR
from . import _reference as R
from ._reference import DT

C128 = torch.complex128
C0 = R.C0
WR90_A, WR90_B = 22.86e-3, 10.16e-3


def k0_of(f):
    return 2 * math.pi * f / C0


# ======================================================================================
# modes of a rectangle (2.1, 9.1.2)
# ======================================================================================
def te_profile(m, n, corner, u, v):
    return R.te_profile(m, n, corner, u, v)[0]


def tm_profile(m, n, corner, u, v):
    """e = (m/a) cos(m pi s/a) sin(n pi t/b) u^ + (n/b) sin(m pi s/a) cos(n pi t/b) v^ (9.1.2), any dtype of x."""
    c0 = torch.as_tensor(corner, dtype=DT).reshape(3)
    u = torch.as_tensor(u, dtype=DT).reshape(3)
    v = torch.as_tensor(v, dtype=DT).reshape(3)
    a, b = float(u.norm()), float(v.norm())
    uh, vh = u / a, v / b

    def e(x):
        cc, uu, vv = c0.to(x), uh.to(x), vh.to(x)
        s = ((x - cc) * uu).sum(-1)
        t = ((x - cc) * vv).sum(-1)
        fs = (m / a) * torch.cos(m * math.pi * s / a) * torch.sin(n * math.pi * t / b)
        ft = (n / b) * torch.sin(m * math.pi * s / a) * torch.cos(n * math.pi * t / b)
        return fs[..., None] * uu + ft[..., None] * vv
    return e


def profile(kind, m, n, corner, u, v):
    return te_profile(m, n, corner, u, v) if kind == "TE" else tm_profile(m, n, corner, u, v)


def kc_of(m, n, a, b):
    return math.sqrt((m * math.pi / a) ** 2 + (n * math.pi / b) ** 2)


def norm_hint(kind, m, n, a, b):
    """9.1.2: (ab/4)((m/a)^2 (1 + d_n0) + (n/b)^2 (1 + d_m0)) for TE, (ab/4)((m/a)^2 + (n/b)^2) for TM."""
    if kind == "TE":
        return (a * b / 4) * ((m / a) ** 2 * (1 + (n == 0)) + (n / b) ** 2 * (1 + (m == 0)))
    return (a * b / 4) * ((m / a) ** 2 + (n / b) ** 2)


def rectangle_rule(corner, u, v, n=24, cells=8):
    """(x [Q, 3], w [Q]): a composite Gauss-Legendre product rule (n points on each of cells x cells patches) on
    the rectangle corner + s u + t v, 0 <= s, t <= 1 (weights include |u| |v|)."""
    g, gw = np.polynomial.legendre.leggauss(n)
    e = np.linspace(0, 1, cells + 1)
    s = ((e[:-1, None] + e[1:, None]) / 2 + (e[1:, None] - e[:-1, None]) / 2 * g).reshape(-1)
    ws = ((e[1:, None] - e[:-1, None]) / 2 * gw).reshape(-1)
    S, T = np.meshgrid(s, s, indexing="ij")
    W = np.outer(ws, ws).reshape(-1)
    c0, uu, vv = (np.asarray(x, dtype=float) for x in (corner, u, v))
    x = c0 + S.reshape(-1, 1) * uu + T.reshape(-1, 1) * vv
    return torch.tensor(x, dtype=DT), torch.tensor(W * np.linalg.norm(uu) * np.linalg.norm(vv), dtype=DT)


def my_modes(a, b, n_modes, kinds=("TE", "TM")):
    """My enumeration of 2.1 / 9.1.2: [(kind, m, n, kc)] sorted by kc, ties within relative 1e-12 broken by TE
    before TM, then (m, n)."""
    cand = []
    for m in range(n_modes + 1):
        for n in range(n_modes + 1):
            kc = kc_of(m, n, a, b)
            if "TE" in kinds and (m, n) != (0, 0):
                cand.append((kc, 0, m, n))
            if "TM" in kinds and m >= 1 and n >= 1:
                cand.append((kc, 1, m, n))
    cand.sort()
    out, group = [], []
    for item in cand:
        if group and item[0] - group[0][0] > 1e-12 * group[0][0]:
            out += sorted(group, key=lambda it: (it[1], it[2], it[3]))
            group = []
        group.append(item)
    out += sorted(group, key=lambda it: (it[1], it[2], it[3]))
    return [("TE" if kind == 0 else "TM", m, n, kc) for kc, kind, m, n in out[:n_modes]]


def beta_of(k0, kc, eps=1.0, mu=1.0):
    """beta = sqrt(eps mu k0^2 - kc^2) on the branch Im beta <= 0, Re beta >= 0 when Im beta = 0 (2.2)."""
    z = complex(eps) * complex(mu) * k0 * k0 - kc * kc
    b = cmath.sqrt(z)
    if b.imag > 0 or (b.imag == 0 and b.real < 0):
        b = -b
    return b


def gamma_of(kind, k0, kc, eps=1.0, mu=1.0):
    """TE: i beta / mu; TM: i k0^2 eps / beta (2.2)."""
    b = beta_of(k0, kc, eps, mu)
    if kind == "TE":
        return 1j * b / complex(mu)
    return 1j * k0 * k0 * complex(eps) / b


def sqrt_gamma(g):
    """The principal root of gamma + 0j (11.8): a -0.0 imaginary part never flips the branch."""
    g = complex(g)
    return cmath.sqrt(complex(g.real, g.imag + 0.0))


# ======================================================================================
# meshes
# ======================================================================================
def kuhn_cells(shape, keep=None):
    """[n, 4] grid point ids of the Kuhn tetrahedra of the grid cells (row-major over shape - 1), conforming;
    ``keep`` [n_cells] bool selects grid cells."""
    base = np.stack(np.meshgrid(*(np.arange(s - 1) for s in shape), indexing="ij"), -1).reshape(-1, 3)
    if keep is not None:
        base = base[keep]
    tets = []
    for axes in itertools.permutations(range(3)):
        corner = base.copy()
        ids = [np.ravel_multi_index(corner.T, shape)]
        for ax in axes:
            corner[:, ax] += 1
            ids.append(np.ravel_multi_index(corner.T, shape))
        tets.append(np.stack(ids, 1))
    return np.stack(tets, 1).reshape(-1, 4)


def cut_guide(xs, ys, zs, cutouts=(), warp=None):
    """My own Kuhn mesh of the grid xs x ys x zs minus the grid cells whose centre lies in one of the boxes
    ``cutouts`` ((lo [3], hi [3]), ...), with the side sets port1 (z = zs[0]), port2 (z = zs[-1]) and pec (every
    other boundary facet: the walls and the faces of the cutouts). Unused points are dropped."""
    xs, ys, zs = (np.asarray(v, dtype=float) for v in (xs, ys, zs))
    shape = (len(xs), len(ys), len(zs))
    grid = np.stack(np.meshgrid(*(np.arange(s) for s in shape), indexing="ij"), -1).reshape(-1, 3)
    points = np.stack([xs[grid[:, 0]], ys[grid[:, 1]], zs[grid[:, 2]]], 1)
    base = np.stack(np.meshgrid(*(np.arange(s - 1) for s in shape), indexing="ij"), -1).reshape(-1, 3)
    centre = np.stack([(xs[base[:, 0]] + xs[base[:, 0] + 1]) / 2, (ys[base[:, 1]] + ys[base[:, 1] + 1]) / 2,
                       (zs[base[:, 2]] + zs[base[:, 2] + 1]) / 2], 1)
    keep = np.ones(len(base), dtype=bool)
    for lo, hi in cutouts:
        keep &= ~np.all((centre > np.asarray(lo)) & (centre < np.asarray(hi)), 1)
    cells = kuhn_cells(shape, keep)
    used = np.unique(cells)
    renumber = np.full(len(points), -1, dtype=np.int64)
    renumber[used] = np.arange(len(used))
    points, grid, cells = points[used], grid[used], renumber[cells]
    if warp is not None:
        points = np.asarray(warp(points), dtype=float)
    fv = np.stack([np.sort(cells[:, [q for q in range(4) if q != m]], 1) for m in range(4)], 1)    # [E, 4, 3]
    _, inverse, count = np.unique(fv.reshape(-1, 3), axis=0, return_inverse=True, return_counts=True)
    boundary = (count[inverse.reshape(-1)] == 1).reshape(len(cells), 4)
    g = grid[fv]                                                                                  # [E, 4, 3, 3]
    top = len(zs) - 1
    pairs = {"port1": [], "port2": [], "pec": []}
    for m in range(4):
        bnd = boundary[:, m]
        p1 = bnd & (g[:, m, :, 2] == 0).all(-1)
        p2 = bnd & (g[:, m, :, 2] == top).all(-1)
        for name, sel in (("port1", p1), ("port2", p2), ("pec", bnd & ~p1 & ~p2)):
            ids = np.nonzero(sel)[0]
            pairs[name].append(np.stack([ids, np.full_like(ids, m)], 1))
    mesh = Mesh(meshio.Mesh(points=points, cells=[("tetra", cells)]))
    for name, p in pairs.items():
        mesh.register_side_set(name, {"tetra": torch.from_numpy(np.concatenate(p)).long()})
    return mesh


def layers(stops, h):
    """Grid coordinates through the given stops, every interval divided into max(1, round(length / h)) layers."""
    out = [stops[0]]
    for s0, s1 in zip(stops[:-1], stops[1:]):
        k = max(1, int(math.floor((s1 - s0) / h + 0.5)))
        out += [s0 + (s1 - s0) * j / k for j in range(1, k)] + [s1]
    return np.array(out, dtype=float)


# ======================================================================================
# the dense multi-mode port (10.2, 11.3, 11.4, 11.7)
# ======================================================================================
def inv_sqrt(A):
    """A^-1/2 of a symmetric positive definite float64 matrix by my own eigendecomposition (numpy)."""
    A = np.asarray(A, dtype=float)
    lam, Q = np.linalg.eigh((A + A.T) / 2)
    assert lam.min() > 0, "not positive definite"
    return (Q / np.sqrt(lam)) @ Q.T


class PortRef:
    """My dense reference of a multi-mode port on the numbering of ``V`` (one N1curl field at offset 0).

    ``profiles``: callables; ``dirichlet``: None (per-mode rim classification of 8.0 intersected over the modes,
    11.7), a bool [N] mask (the port's Dirichlet DOFs are its DOFs in the mask), or False; ``points``: other point
    coordinates than the mesh's (my own geometry at them). Attributes: P, D, F
    (bool [N]); idx (ids of P), free (ids of F); T [|P|, |P|]; T_FF, C_F [|F|, K]; c [N, K]; m [K]; G, Ghat, lam;
    W [N, K] (zero outside F); per-mode classifications ``rims``.
    """

    def __init__(self, V, facets, profiles, dirichlet=None, eps=PR.EPS64, points=None):
        mesh = V.mesh
        k = V.degree
        order = 2 * k
        N = V.n_dofs
        facets = torch.as_tensor(facets).long().cpu()
        t = R.facet_space_tables(mesh, "N1curl", k, facets, R.library_facet_rule(3, order), points=points)
        nrm, w = t["normal"], t["FxW"]
        tp = R.tangential(nrm[:, :, None, :], t["value"])                       # [F, Q, nb, 3]
        T_loc = torch.einsum("fq,fqid,fqjd->fij", w, tp, tp)
        dofs = V.cell_dofs.cpu().long()[t["cells"]]
        P = PR.port_dofs(V, facets, 0, N)
        idx = torch.nonzero(P).reshape(-1)
        loc = torch.full((N,), -1, dtype=torch.long)
        loc[idx] = torch.arange(len(idx))
        ld = loc[dofs]
        inside = ld >= 0
        pair = inside[:, :, None] & inside[:, None, :]
        T = torch.zeros(len(idx), len(idx), dtype=DT)
        T.index_put_((ld[:, :, None].expand_as(T_loc)[pair], ld[:, None, :].expand_as(T_loc)[pair]), T_loc[pair],
                     accumulate=True)
        cs, ms = [], []
        for e in profiles:
            ev = e(t["x"]).detach().cpu().to(DT)
            te_ = R.tangential(nrm, ev)
            c_loc = torch.einsum("fq,fqd,fqid->fi", w, te_, tp)
            c = torch.zeros(N, dtype=DT)
            c.index_put_((dofs.reshape(-1),), c_loc.reshape(-1), accumulate=True)
            cs.append(c)
            ms.append(float((w * (te_ * te_).sum(-1)).sum()))
        self.rims = []
        if dirichlet is None:
            D = torch.ones(N, dtype=torch.bool)
            any_rim = False
            for e in profiles:
                cls = PR.classify_rim(mesh, facets, e, k, order, eps, points=points)
                self.rims.append(cls)
                D &= PR.edge_dofs(V, cls["edges"][cls["dirichlet"]], N=N)
                any_rim = any_rim or len(cls["edges"]) > 0
            if not any_rim:
                D = torch.zeros(N, dtype=torch.bool)
        elif dirichlet is False:
            D = torch.zeros(N, dtype=torch.bool)
        else:
            D = torch.as_tensor(dirichlet).cpu().bool()
        D = D & P
        F = P & ~D
        keep = F[idx]
        self.P, self.D, self.F, self.idx = P, D, F, idx
        self.free = idx[keep]
        self.T = T
        self.T_FF = T[keep][:, keep]
        self.c = torch.stack(cs, 1)
        self.C_F = self.c[self.free]
        self.m = np.array(ms)
        T_FF, C_F = self.T_FF.numpy(), self.C_F.numpy()
        self.U = np.linalg.solve(T_FF, C_F)
        G = C_F.T @ self.U
        self.G = (G + G.T) / 2
        dg = np.diag(self.G)
        self.dg = dg
        self.Ghat = self.G / np.sqrt(np.outer(dg, dg))
        self.lam = np.linalg.eigvalsh(self.Ghat) if np.all(dg > 0) else None
        self.N = N
        self.K = len(profiles)
        if np.all(dg > 1e-300) and self.lam is not None and self.lam.min() > 0:
            W_F = (C_F / np.sqrt(dg)) @ inv_sqrt(self.Ghat)
            W = np.zeros((N, self.K))
            W[self.free.numpy()] = W_F
            self.W_F, self.W = W_F, W
        else:
            self.W_F = self.W = None

    def delta(self):
        """delta_k = 1 - m_P,k / m_k with m_P,k = G_kk."""
        return 1 - self.dg / self.m

    def T_sparse(self):
        """T over P as a SciPy sparse [N, N] matrix."""
        ii, jj = np.meshgrid(self.idx.numpy(), self.idx.numpy(), indexing="ij")
        T = self.T.numpy()
        nz = T != 0
        return sp.csr_matrix((T[nz], (ii[nz], jj[nz])), shape=(self.N, self.N))


def orthonormality_defect(W, ref):
    """max |W_F^T T_FF^-1 W_F - I| with my T_FF and the free DOFs of ``ref``; also max |W| outside F."""
    W = np.asarray(torch.as_tensor(W).detach().cpu().to(DT))
    WF = W[ref.free.numpy()]
    M = WF.T @ np.linalg.solve(ref.T_FF.numpy(), WF)
    outside = np.abs(W[~ref.F.numpy()]).max() if (~ref.F).any() else 0.0
    return float(np.abs(M - np.eye(W.shape[1])).max()), float(outside)


# ======================================================================================
# my bordered solve and S-parameters (10.4, 10.5, 12)
# ======================================================================================
def system_solve(S, M, k0, pec, ports, eps_cell_scale=None):
    """My own solve of the multi-mode two- (or more-) port problem, every mode of every port driven once.

    ``ports``: [(ref: PortRef, gammas [K] complex, gamma_r complex)]. The volume matrix S - k0^2 M (SciPy, from the
    hand-made assemblers), plus gamma_r T_p on P, bordered by the columns W_p,k (all modes with d = gamma_k - gamma_r
    != 0) with the corner -1/d (lambda = d W^T E), condensed on ``pec`` (E = 0 there), solved by SciPy's LU with one
    right-hand side per driven mode, rhs = 2 gamma_k W_k. Returns (S_par [K_all, K_all] complex numpy, E [N, K_all],
    gammas [K_all])."""
    A = PR.to_scipy(S).astype(np.complex128) - (k0 * k0) * PR.to_scipy(M).astype(np.complex128)
    N = A.shape[0]
    for ref, g, gr in ports:
        if complex(gr) != 0:
            A = A + complex(gr) * ref.T_sparse()
    cols, corner = [], []
    for ref, g, gr in ports:
        for k in range(ref.K):
            d = complex(g[k]) - complex(gr)
            if d != 0:
                cols.append(ref.W[:, k])
                corner.append(-1.0 / d)
    free = ~pec.cpu().numpy()
    nf = int(free.sum())
    Aff = A.tocsr()[free][:, free]
    if cols:
        B = sp.csc_matrix(np.stack(cols, 1)[free].astype(np.complex128))
        big = sp.bmat([[Aff, B], [B.T, sp.diags(np.array(corner, dtype=np.complex128))]], format="csc")
    else:
        big = Aff.tocsc()
    rhs, gall = [], []
    for ref, g, gr in ports:
        for k in range(ref.K):
            r = np.zeros(big.shape[0], dtype=np.complex128)
            r[:nf] = 2 * complex(g[k]) * ref.W[free, k]
            rhs.append(r)
            gall.append(complex(g[k]))
    sol = spla.splu(big).solve(np.stack(rhs, 1))
    E = np.zeros((N, sol.shape[1]), dtype=np.complex128)
    E[free] = sol[:nf]
    t = np.concatenate([ref.W.T @ E for ref, _, _ in ports], 0)
    K_all = len(gall)
    sg = np.array([sqrt_gamma(g) for g in gall])
    S_par = (t - np.eye(K_all)) * sg[:, None] / sg[None, :]
    return S_par, E, np.array(gall)


def unitarity_defect(S_par, prop):
    """max |S_PP^H S_PP - I| over the propagating block."""
    idx = np.nonzero(np.asarray(prop))[0]
    Sp = np.asarray(S_par)[np.ix_(idx, idx)]
    return float(np.abs(Sp.conj().T @ Sp - np.eye(len(idx))).max())


def dense_solve(A, rhs, mask):
    """A differentiable dense solve of a SparseMatrix system with x = 0 on ``mask`` (a static condensation by
    hand): A [n, n] from its COO entries (duplicates summed), rhs [n] or [n, M]; float64 / complex128."""
    n = A.shape[0]
    dtype = torch.promote_types(A.values.dtype, rhs.dtype)
    dense = torch.zeros(n, n, dtype=dtype).index_put((A.row_indices.cpu(), A.col_indices.cpu()),
                                                     A.values.to(dtype).cpu(), accumulate=True)
    free = torch.nonzero(~mask.cpu()).reshape(-1)
    sub = dense[free][:, free]
    b = rhs.to(dtype).cpu()
    x = torch.zeros_like(b)
    x[free] = torch.linalg.solve(sub, b[free])
    return x
