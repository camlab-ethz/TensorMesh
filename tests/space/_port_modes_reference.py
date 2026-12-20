"""My own references for the tests of numerical port modes (``port_modes``, ``PortModes``), their use in
``MultiModeWavePort`` and the generalised ``PortSystem``. In the names below, "8a" marks a multi-mode port with
analytic profiles and "8b" a port on numerical modes.

Nothing here calls the numerical-mode feature. What is used of TensorMesh is what the references of the normalised
and analytic multi-mode ports use:
``Mesh``, ``mesh.entities``, ``FunctionSpace`` numbering (``cell_dofs``, ``entity_dofs``), my own mapped bases and
facet geometry (``_reference.facet_space_tables``), the hand-made volume forms of ``_port_norm_reference.volume``.
Everything about the modes is mine:

* the bottom-half-loaded guide (E-plane slab: eps1 in 0 < y < d): my own transverse-resonance relations of the
  LSE^y and LSM^y modes, written as entire functions of beta^2 and root-found by bracketing on a fine grid and
  ``brentq``, validated by my own 1-D P2 finite-element solve of the two Sturm-Liouville problems in y
  (``LoadedGuide``); their transverse fields, used by my mode matching (``_loaded_mode_matching.py``);
* analytic TE / TM quantities of a rectangle (``_multimode_reference``), coax and microstrip closed forms;
* meshes from connectivity (Kuhn tetrahedra of tensor grids, my own extruded annulus), side sets by grid index;
* ``DenseModes``: my own dense port eigenproblem (degrees 1, 2) from my own bases at the library's facet rule, the
  reduction to X_t, my own sort, normalisation, scaling (e_z = i beta y, r = i beta (B_tt x + B_tz y)) and sign rule;
* ``PortTrace``: the 3-D N1curl trace space of a port from my own bases: T over the port's DOFs, the functionals
  int F . phi_i of fields given at the port's points, the projection of a profile onto the trace space;
* ``port_sparams``: my own solve with explicit port operators on the port's DOFs (no border): 8b ports
  P = R N^-1 R^T (remainder 0) or gamma_r (I - Pi)^T T (I - Pi) + R N^-1 R^T, 8a ports gamma_r T + W (G - gamma_r) W^T,
  sources 2 R a (2 W Gamma a), read-outs N^-1 R^T E (W^T E), S = (t - delta) sqrt(N_q) / sqrt(N_p).
"""
import cmath
import itertools
import math

import meshio
import numpy as np
import scipy.linalg
import scipy.optimize
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

from tensormesh import Mesh

from . import _multimode_reference as MR
from . import _port_norm_reference as PR
from . import _reference as R
from ._reference import DT

C128 = torch.complex128
C0 = R.C0
ETA0 = 376.730313668


def k0_of(f):
    return 2 * math.pi * f / C0


def sqrt_branch(z):
    """sqrt on the branch Im <= 0, Re >= 0 when Im = 0, of a complex number."""
    b = cmath.sqrt(complex(z))
    if b.imag > 0 or (b.imag == 0 and b.real < 0):
        b = -b
    return b


def principal_sqrt(z):
    """The principal root of z + 0j (a -0.0 imaginary part never flips the branch)."""
    z = complex(z)
    return cmath.sqrt(complex(z.real, z.imag + 0.0))


# ======================================================================================
# stratified guides: the E-plane (bottom-half) loaded rectangular guide
# ======================================================================================
def cosq(kappa, L):
    """cos(sqrt(kappa) L), entire in kappa, real for real kappa (numpy arrays)."""
    kappa = np.asarray(kappa, dtype=float)
    q = np.sqrt(np.abs(kappa))
    with np.errstate(over="ignore"):
        return np.where(kappa >= 0, np.cos(q * L), np.cosh(np.where(kappa >= 0, 0.0, q * L)))


def sinq(kappa, L):
    """sin(sqrt(kappa) L) / sqrt(kappa) (L at kappa = 0), entire in kappa, real for real kappa."""
    kappa = np.asarray(kappa, dtype=float)
    q = np.sqrt(np.abs(kappa))
    small = q * L < 1e-8
    qs = np.where(small, 1.0, q)
    pos = np.where(small, L, np.sin(q * L) / qs)
    with np.errstate(over="ignore"):
        neg = np.where(small | (kappa >= 0), L, np.sinh(np.where(kappa >= 0, 0.0, q * L)) / qs)
    return np.where(kappa >= 0, pos, neg)


class LoadedGuide:
    """The guide 0 < x < a, 0 < y < b with PEC walls, eps1 for y < d and eps2 above, mu = 1.

    Fields ~ e^{-i beta z} (time e^{+i omega t}), x-dependence of index m (kx = m pi / a). LSE^y (E_y = 0):
    phi = g(y) cos(kx x), g(0) = g(b) = 0, g and g' continuous:
        F_LSE = cos(q1 d) sin(q2 d2)/q2 + cos(q2 d2) sin(q1 d)/q1 = 0     (m >= 0, n >= 1);
    LSM^y (H_y = 0): psi = f(y) sin(kx x), f'(0) = f'(b) = 0, f and f'/eps continuous:
        F_LSM = (q1^2/eps1) sin(q1 d)/q1 cos(q2 d2) + (q2^2/eps2) sin(q2 d2)/q2 cos(q1 d) = 0     (m >= 1, n >= 0),
    with q_i^2 = eps_i k0^2 - kx^2 - beta^2, d2 = b - d: both entire and real in beta^2 (cosq, sinq).
    """

    def __init__(self, a, b, d, eps1, eps2=1.0):
        self.a, self.b, self.d, self.eps1, self.eps2 = float(a), float(b), float(d), float(eps1), float(eps2)

    def kx(self, m):
        return m * math.pi / self.a

    def kappas(self, beta2, k0, m):
        kx2 = self.kx(m) ** 2
        return self.eps1 * k0 * k0 - kx2 - beta2, self.eps2 * k0 * k0 - kx2 - beta2

    def F(self, family, beta2, k0, m):
        k1, k2 = self.kappas(np.asarray(beta2, dtype=float), k0, m)
        d1, d2 = self.d, self.b - self.d
        if family == "LSE":
            return cosq(k1, d1) * sinq(k2, d2) + cosq(k2, d2) * sinq(k1, d1)
        return (k1 / self.eps1) * sinq(k1, d1) * cosq(k2, d2) + (k2 / self.eps2) * sinq(k2, d2) * cosq(k1, d1)

    def roots(self, family, k0, m, count):
        """The ``count`` largest roots beta^2 of F (descending): sign changes on a grid uniform in s, beta^2 = top -
        s^2 (s the transverse wavenumber of the denser layer, whose roots are spaced by about pi / b in s), with a
        step of pi / (40 b), refined by brentq."""
        top = max(self.eps1, self.eps2) * k0 * k0 - self.kx(m) ** 2
        step = math.pi / (40 * self.b)
        s_max = (count + 4) * math.pi / min(self.d, self.b - self.d)
        while True:
            s = np.arange(0.0, s_max + step, step)
            x = top - s * s
            f = self.F(family, x, k0, m)
            sg = np.sign(f)
            idx = np.nonzero(sg[:-1] * sg[1:] < 0)[0]
            found = [scipy.optimize.brentq(lambda t: float(self.F(family, t, k0, m)), x[i + 1], x[i], xtol=1e-300,
                                           rtol=1e-15, maxiter=500) for i in idx]
            found += [float(x[i]) for i in np.nonzero(f == 0)[0]]
            if len(found) >= count:
                return np.array(sorted(found, reverse=True)[:count])
            s_max *= 2

    def spectrum(self, k0, count, m_max=None):
        """[(family, m, n, beta^2)] of the ``count`` modes of largest beta^2 (all m), descending; n counts the
        roots of each (family, m) from 0 for LSM and from 1 for LSE."""
        m_max = count + 2 if m_max is None else m_max
        out = []
        for m in range(0, m_max + 1):
            if m >= 1:
                for n, r in enumerate(self.roots("LSM", k0, m, count)):
                    out.append(("LSM", m, n, float(r)))
            for n, r in enumerate(self.roots("LSE", k0, m, count)):
                out.append(("LSE", m, n + 1, float(r)))
        out.sort(key=lambda t: -t[3])
        return out[:count]

    # ---------------------------------------------------------------- the transverse fields (mode matching)
    def fields(self, family, beta2, k0, m, y):
        """The y-profiles of one mode at points y [n] (real beta^2): dict ex, ey, ez, gx, gy (complex), the
        coefficients of cos(kx x), sin(kx x), sin(kx x), cos(kx x), sin(kx x) in e_x, e_y, e_z, g_x, g_y, with
        e_t real and g = i beta e_t + grad_t e_z (mu = 1), beta on the branch Im beta <= 0 (beta > 0 propagating)."""
        y = np.asarray(y, dtype=float)
        kx = self.kx(m)
        k1, k2 = self.kappas(beta2, k0, m)
        d1, d2 = self.d, self.b - self.d
        low = y < d1
        beta = sqrt_branch(beta2)
        if family == "LSM":
            c1, s1 = float(cosq(k1, d1)), float(sinq(k1, d1))
            c2, s2 = float(cosq(k2, d2)), float(sinq(k2, d2))
            # f = cosq(k1, y) below, alpha cosq(k2, b - y) above: continuity of f (alpha = c1 / c2) or of f' / eps,
            # whichever denominator is the larger of cos(q2 d2) and sin(q2 d2) (never a ratio of round-off)
            if abs(c2) >= abs(k2 * s2) / max(math.sqrt(abs(k2)), 1e-300) or k2 < 0:
                alpha = c1 / c2
            else:
                alpha = (-k1 * s1 / self.eps1) / (k2 * s2 / self.eps2)
            f = np.where(low, cosq(k1, y), alpha * cosq(k2, self.b - y))
            fp = np.where(low, -k1 * sinq(k1, y), alpha * k2 * sinq(k2, self.b - y))
            eps = np.where(low, self.eps1, self.eps2)
            ex = kx * fp / eps
            ey = (kx * kx + beta2) * f / eps
            ez = -1j * beta * fp / eps
            gx = np.zeros_like(y, dtype=complex)
            gy = 1j * beta * k0 * k0 * f
        else:
            c1, s1 = float(cosq(k1, d1)), float(sinq(k1, d1))
            c2, s2 = float(cosq(k2, d2)), float(sinq(k2, d2))
            # g = sinq(k1, y) below, alpha sinq(k2, b - y) above: continuity of g (alpha = s1 / s2) or of g'
            # (alpha = -c1 / c2), whichever denominator is the larger of sin(q2 d2) and cos(q2 d2)
            if k2 > 0 and abs(s2) * math.sqrt(k2) >= abs(c2):
                alpha = s1 / s2
            else:
                alpha = -c1 / c2
            g = np.where(low, sinq(k1, y), alpha * sinq(k2, self.b - y))
            gp = np.where(low, cosq(k1, y), -alpha * cosq(k2, self.b - y))
            # the LSE mode scaled by 1 / (i beta): e_x = g real
            ex = g.astype(complex)
            ey = np.zeros_like(y, dtype=complex)
            ez = (1j * kx / beta) * g
            gx = 1j * (beta2 + kx * kx) / beta * g
            gy = (1j * kx / beta) * gp
        return dict(ex=np.asarray(ex, dtype=complex), ey=np.asarray(ey, dtype=complex),
                    ez=np.asarray(ez, dtype=complex), gx=np.asarray(gx, dtype=complex),
                    gy=np.asarray(gy, dtype=complex), beta=beta)


def empty_fields(kind, n, k0, a, b, m, y):
    """The y-profiles of TE_mn / TM_mn of the empty guide (same conventions as LoadedGuide.fields)."""
    y = np.asarray(y, dtype=float)
    kx, ky = m * math.pi / a, n * math.pi / b
    beta2 = k0 * k0 - kx * kx - ky * ky
    beta = sqrt_branch(beta2)
    if kind == "TE":
        ex = -ky * np.sin(ky * y) + 0j
        ey = kx * np.cos(ky * y) + 0j
        ez = np.zeros_like(y, dtype=complex)
        g = 1j * beta
        return dict(ex=ex, ey=ey, ez=ez, gx=g * ex, gy=g * ey, beta=beta, beta2=beta2)
    ex = kx * np.sin(ky * y) + 0j
    ey = ky * np.cos(ky * y) + 0j
    kc2 = kx * kx + ky * ky
    ez = (1j * kc2 / beta) * np.sin(ky * y)
    g = 1j * k0 * k0 / beta
    return dict(ex=ex, ey=ey, ez=ez, gx=g * ex, gy=g * ey, beta=beta, beta2=beta2)


def fem_1d(guide, family, k0, m, n_el=200):
    """My own 1-D P2 finite-element check of the LSE / LSM spectra: beta^2 descending (the Sturm-Liouville
    problems g'' + (eps k0^2 - kx^2) g = beta^2 g, g = 0 at the walls, and (f'/eps)' + (k0^2 - kx^2/eps) f =
    (beta^2/eps) f, f' = 0 at the walls), n_el elements per layer."""
    kx2 = guide.kx(m) ** 2
    xg, wg = np.polynomial.legendre.leggauss(5)
    t = (xg + 1) / 2
    wt = wg / 2
    phi = np.stack([(1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)], 1)       # [5, 3]
    dphi = np.stack([4 * t - 3, 4 - 8 * t, 4 * t - 1], 1)
    edges = np.concatenate([np.linspace(0, guide.d, n_el + 1), np.linspace(guide.d, guide.b, n_el + 1)[1:]])
    ne = len(edges) - 1
    n = 2 * ne + 1
    A = np.zeros((n, n))
    M = np.zeros((n, n))
    for e in range(ne):
        x0, x1 = edges[e], edges[e + 1]
        h = x1 - x0
        eps = guide.eps1 if (x0 + x1) / 2 < guide.d else guide.eps2
        dofs = [2 * e, 2 * e + 1, 2 * e + 2]
        dp = dphi / h
        if family == "LSE":
            Ae = -h * (dp.T * wt) @ dp + h * (eps * k0 * k0 - kx2) * (phi.T * wt) @ phi
            Me = h * (phi.T * wt) @ phi
        else:
            Ae = -h / eps * (dp.T * wt) @ dp + h * (k0 * k0 - kx2 / eps) * (phi.T * wt) @ phi
            Me = h / eps * (phi.T * wt) @ phi
        A[np.ix_(dofs, dofs)] += Ae
        M[np.ix_(dofs, dofs)] += Me
    if family == "LSE":
        keep = np.arange(1, n - 1)
        A, M = A[np.ix_(keep, keep)], M[np.ix_(keep, keep)]
    lam = scipy.linalg.eigh(A, M, eigvals_only=True)
    return np.sort(lam)[::-1]


# ======================================================================================
# meshes from connectivity
# ======================================================================================
def sides_box(shape, natural_x_top=False):
    """Side sets by grid index: port1 (z = 0), port2 (z = top), xmin, xmax, ymin, ymax, and pec (the walls; without
    xmax when ``natural_x_top``)."""
    top = np.array(shape) - 1

    def on(g, d, v):
        return (g[..., d] == v).all(-1)
    out = {
        "port1": lambda g: on(g, 2, 0),
        "port2": lambda g: on(g, 2, top[2]),
        "xmin": lambda g: on(g, 0, 0),
        "xmax": lambda g: on(g, 0, top[0]),
        "ymin": lambda g: on(g, 1, 0),
        "ymax": lambda g: on(g, 1, top[1]),
    }
    if natural_x_top:
        out["pec"] = lambda g: on(g, 0, 0) | on(g, 1, 0) | on(g, 1, top[1])
    else:
        out["pec"] = lambda g: on(g, 0, 0) | on(g, 0, top[0]) | on(g, 1, 0) | on(g, 1, top[1])
    return out


def box(xs, ys, zs, natural_x_top=False, warp=None):
    """A Kuhn tetrahedral box on the grid xs x ys x zs with the side sets of ``sides_box`` (PR.Guide)."""
    return PR.Guide(xs, ys, zs, sides=lambda shape: sides_box(shape, natural_x_top), warp=warp).mesh


def grid(lo, hi, n):
    return np.linspace(float(lo), float(hi), int(n) + 1)


def stops(points, h):
    """Grid coordinates through the given sorted stops, each interval divided into round(length / h) layers."""
    out = [points[0]]
    for s0, s1 in zip(points[:-1], points[1:]):
        k = max(1, int(math.floor((s1 - s0) / h + 0.5)))
        out += [s0 + (s1 - s0) * j / k for j in range(1, k)] + [s1]
    return np.array(out, dtype=float)


def centroids(mesh):
    et = mesh.default_element_type
    return mesh.points.detach().cpu().to(DT)[mesh.cells[et].cpu().long()[:, :4]].mean(1)


def cells_where(mesh, fn):
    """Bool [E]: cells whose centroid satisfies fn(x, y, z)."""
    c = centroids(mesh)
    return fn(c[:, 0], c[:, 1], c[:, 2])


def side_facets(mesh, name):
    return mesh.entities.side_set_facets(name).cpu().long()


def layer_mesh(a, b, nx, ny, length=None, nz=1, ys=None, xs=None, natural_x_top=False):
    """A one-layer (or nz-layer) box [0, a] x [0, b] x [0, length] for mode solves (length default a / nx)."""
    xs = grid(0, a, nx) if xs is None else np.asarray(xs, dtype=float)
    ys = grid(0, b, ny) if ys is None else np.asarray(ys, dtype=float)
    length = (a / nx) if length is None else length
    return box(xs, ys, grid(0, length, nz), natural_x_top=natural_x_top)


def annulus_mesh(ra, rb, n_r, n_t, length, n_z=1):
    """My own circular coax: the annulus ra < r < rb (n_r rings, n_t sectors, vertices on the circles) extruded over
    [0, length] in n_z layers; every prism split into three tetrahedra by the rule of the smallest global vertex
    (conforming). Side sets: port1 (z = 0), port2 (z = length), inner (r = ra), outer (r = rb), pec (both)."""
    r = np.linspace(ra, rb, n_r + 1)
    th = np.linspace(0, 2 * math.pi, n_t, endpoint=False)
    z = np.linspace(0, length, n_z + 1)
    nid = {}
    pts = []
    for k in range(n_z + 1):
        for i in range(n_r + 1):
            for j in range(n_t):
                nid[i, j, k] = len(pts)
                pts.append((r[i] * math.cos(th[j]), r[i] * math.sin(th[j]), z[k]))
    pts = np.array(pts)
    tris = []
    for i in range(n_r):
        for j in range(n_t):
            j1 = (j + 1) % n_t
            a0, a1, b0, b1 = (i, j), (i, j1), (i + 1, j), (i + 1, j1)
            tris += [(a0, b0, b1), (a0, b1, a1)]
    tets = []
    for k in range(n_z):
        for t in tris:
            bot = [nid[v[0], v[1], k] for v in t]
            top = [nid[v[0], v[1], k + 1] for v in t]
            tets += _split_prism(bot, top)
    tets = np.array(tets, dtype=np.int64)
    return _mesh_with_sides(pts, tets, {
        "port1": lambda X: np.abs(X[..., 2]).max(-1) < 1e-12 * length,
        "port2": lambda X: np.abs(X[..., 2] - length).max(-1) < 1e-12 * length,
        "inner": lambda X: np.abs(np.hypot(X[..., 0], X[..., 1]) - ra).max(-1) < 1e-9 * rb,
        "outer": lambda X: np.abs(np.hypot(X[..., 0], X[..., 1]) - rb).max(-1) < 1e-9 * rb,
    }, union={"pec": ("inner", "outer")})


def _split_prism(bot, top):
    """Three tetrahedra of the prism bot (3 ids) / top (3 ids, above bot), split by the smallest-global-vertex rule,
    so that neighbouring prisms share their quadrilateral diagonals."""
    v = list(bot) + list(top)                      # 0, 1, 2 bottom; 3, 4, 5 top
    m = int(np.argmin(v))
    # rotate so that the smallest vertex is bottom 0 (or top 0 by flipping)
    if m >= 3:
        bot, top = top, bot
        m -= 3
    order = [(m + s) % 3 for s in range(3)]
    b = [bot[o] for o in order]
    t = [top[o] for o in order]
    # the face (b1, b2, t2, t1): its diagonal through its smallest vertex
    if min(b[1], t[2]) < min(b[2], t[1]):
        return [[b[0], b[1], b[2], t[2]], [b[0], b[1], t[2], t[1]], [b[0], t[1], t[2], t[0]]]
    return [[b[0], b[1], b[2], t[1]], [b[0], t[1], b[2], t[2]], [b[0], t[1], t[2], t[0]]]


def _mesh_with_sides(pts, tets, tests, union=None):
    """A tetra mesh with side sets of boundary facets selected by predicates on their corners [m, 3, 3]."""
    fv = np.stack([np.sort(tets[:, [q for q in range(4) if q != m]], 1) for m in range(4)], 1)
    _, inverse, count = np.unique(fv.reshape(-1, 3), axis=0, return_inverse=True, return_counts=True)
    boundary = (count[inverse.reshape(-1)] == 1).reshape(len(tets), 4)
    mesh = Mesh(meshio.Mesh(points=pts, cells=[("tetra", tets)]))
    pairs = {name: [] for name in tests}
    for m in range(4):
        X = pts[tets[:, [q for q in range(4) if q != m]]]
        for name, fn in tests.items():
            ids = np.nonzero(boundary[:, m] & fn(X))[0]
            pairs[name].append(np.stack([ids, np.full_like(ids, m)], 1))
    for name, p in pairs.items():
        mesh.register_side_set(name, {"tetra": torch.from_numpy(np.concatenate(p)).long()})
    for name, parts in (union or {}).items():
        mesh.register_side_set(name, {"tetra": torch.from_numpy(np.concatenate(
            [np.concatenate(pairs[p]) for p in parts])).long()})
    return mesh


def plane_facet_ids(mesh, axis, coord, lo, hi, tol=1e-9):
    """Facet ids (any kind) lying in the plane x_axis = coord with all corners inside the box [lo, hi]."""
    ent = mesh.entities
    X = mesh.points.detach().cpu().to(DT)[ent.facets.cpu().long()]            # [n_facet, 3, 3]
    scale = float(mesh.points.detach().abs().max())
    on = (X[..., axis] - coord).abs().max(-1).values <= tol * scale
    lo, hi = torch.as_tensor(lo, dtype=DT), torch.as_tensor(hi, dtype=DT)
    inside = ((X >= lo - tol * scale) & (X <= hi + tol * scale)).all(-1).all(-1)
    return torch.nonzero(on & inside).reshape(-1)


# ======================================================================================
# my 3-D trace space of a port
# ======================================================================================
class PortTrace:
    """The tangential trace of the 3-D N1curl space V on a port, from my own bases at the library facet rule of
    ``order``: points x [F, Q, 3], weights w, outward normal n, the tangential basis vt [F, Q, nb, 3], the port's DOFs
    P (bool [N]) and T over them; functionals int F . phi_i; projections onto the trace space."""

    def __init__(self, V, facets, order):
        mesh = V.mesh
        self.V, self.N = V, V.n_dofs
        self.facets = torch.as_tensor(facets).long().cpu()
        rule = R.library_facet_rule(3, order)
        t = R.facet_space_tables(mesh, "N1curl", V.degree, self.facets, rule)
        self.x, self.w, self.n = t["x"], t["FxW"], t["normal"]
        n = self.n[:, :, None, :]
        self.vt = t["value"] - (t["value"] * n).sum(-1, keepdim=True) * n
        self.dofs = V.cell_dofs.cpu().long()[t["cells"]]
        self.P = PR.port_dofs(V, self.facets)
        self.idx = torch.nonzero(self.P).reshape(-1)
        loc = torch.full((self.N,), -1, dtype=torch.long)
        loc[self.idx] = torch.arange(len(self.idx))
        self.loc = loc
        T_loc = torch.einsum("fq,fqid,fqjd->fij", self.w, self.vt, self.vt)
        ld = loc[self.dofs]
        pair = (ld[:, :, None] >= 0) & (ld[:, None, :] >= 0)
        T = torch.zeros(len(self.idx), len(self.idx), dtype=DT)
        T.index_put_((ld[:, :, None].expand_as(T_loc)[pair], ld[:, None, :].expand_as(T_loc)[pair]), T_loc[pair],
                     accumulate=True)
        self.T = T

    def tangential(self, field):
        field = torch.as_tensor(field).detach().cpu()
        if not field.is_complex():
            field = field.to(DT)
        n = self.n.to(field.dtype)
        return field - (field * n).sum(-1, keepdim=True) * n

    def functional(self, field):
        """c [N] (complex): int field . phi_i over the port (field [F, Q, 3] at the points x)."""
        f = self.tangential(field).to(C128)
        c_loc = torch.einsum("fq,fqd,fqid->fi", self.w.to(C128), f, self.vt.to(C128))
        c = torch.zeros(self.N, dtype=C128)
        c.index_put_((self.dofs.reshape(-1),), c_loc.reshape(-1), accumulate=True)
        return c

    def project(self, field):
        """(X [N] complex, relative residual): the T-projection of field onto the trace space (zero off P)."""
        c = self.functional(field)
        T = self.T.to(C128)
        xP = torch.linalg.solve(T, c[self.idx])
        X = torch.zeros(self.N, dtype=C128)
        X[self.idx] = xP
        back = self.evaluate(X)
        f = self.tangential(field).to(C128)
        err = float(((back - f).abs() ** 2 * self.w[..., None]).sum().sqrt() /
                    max(float((f.abs() ** 2 * self.w[..., None]).sum().sqrt()), 1e-300))
        return X, err

    def evaluate(self, X):
        """The tangential trace of the DOF vector X [N] at the points [F, Q, 3]."""
        X = torch.as_tensor(X).to(C128)
        return torch.einsum("fqid,fi->fqd", self.vt.to(C128), X[self.dofs])

    def gram(self, Xs):
        """X^T T X (unconjugated) for X [N, K]."""
        XP = torch.as_tensor(Xs).to(C128)[self.idx]
        return XP.T @ self.T.to(C128) @ XP

    def T_sparse(self):
        ii, jj = np.meshgrid(self.idx.numpy(), self.idx.numpy(), indexing="ij")
        T = self.T.numpy()
        nz = T != 0
        return sp.csr_matrix((T[nz], (ii[nz], jj[nz])), shape=(self.N, self.N))


# ======================================================================================
# my dense port eigenproblem (degrees 1 and 2)
# ======================================================================================
class DenseModes:
    """My dense reference of the port mode eigenproblem on the 3-D numbering of V (degree <= 2).

    Port DOFs from the closure of the facets; PEC edges: the rim edges (edges shared with boundary facets outside
    the port) minus ``natural_edges``, plus ``pec_edges`` (3-D edge ids); the Lagrange DOFs on those edges (vertices
    and edge interiors) constrained too. Forms with my own bases at the library facet rule of ``order`` and the
    materials of the cells behind the facets; X_t from B [X_t; X_z] = [A_tt; 0]; all eigenvalues sorted by
    (-Re beta^2, |Im beta^2|, Im beta^2) (``beta2``)."""

    def __init__(self, mesh, facets, k0, degree=1, eps_cell=None, mu_cell=None, pec_edges=(), natural_edges=(),
                 order=None):
        assert degree in (1, 2)
        self.mesh, self.k0, self.degree = mesh, float(k0), degree
        order = 2 * degree if order is None else order
        self.order = order
        facets = torch.as_tensor(facets).long().cpu()
        self.facets = facets
        rule = R.library_facet_rule(3, order)
        geo = R.facet_geometry(mesh, facets, rule)
        tt = R.facet_space_tables(mesh, "N1curl", degree, facets, rule, geometry=geo)
        tz = R.facet_space_tables(mesh, "Lagrange", degree, facets, rule, geometry=geo)
        FS = R.api("FunctionSpace")
        V = FS(mesh, family="N1curl", degree=degree)
        Z = FS(mesh, family="Lagrange", degree=degree)
        self.V, self.Z = V, Z
        n = geo["normal"]
        w = geo["FxW"]
        cells = geo["cells"]
        zh = -n
        nn = n[:, :, None, :]
        vt = tt["value"] - (tt["value"] * nn).sum(-1, keepdim=True) * nn
        ct = (tt["der"] * zh[:, :, None, :]).sum(-1)
        vz = tz["value"]
        gz = tz["der"] - (tz["der"] * nn).sum(-1, keepdim=True) * nn
        complex_mat = any(isinstance(v, torch.Tensor) and v.is_complex() for v in (eps_cell, mu_cell))
        dt = C128 if complex_mat else DT

        def per(v):
            if v is None:
                return torch.ones(len(facets), dtype=dt)
            v = torch.as_tensor(v)
            return (v.to(dt)[cells] if v.dim() else v.to(dt).expand(len(facets))).detach().cpu()
        eps, imu = per(eps_cell), 1.0 / per(mu_cell)
        ent = mesh.entities
        fe = PR.facet_edges(mesh, facets)
        port_edges = torch.unique(fe.reshape(-1))
        rim = PR.rim_edges(mesh, facets)
        rim = torch.as_tensor(rim).long().reshape(-1)
        nat = torch.as_tensor(list(natural_edges), dtype=torch.long).reshape(-1)
        pec = torch.as_tensor(list(pec_edges), dtype=torch.long).reshape(-1)
        pec = pec[torch.isin(pec, port_edges)]
        dedges = torch.unique(torch.cat([rim[~torch.isin(rim, nat)], pec]))
        self.dirichlet_edges = dedges
        Pt = PR.port_dofs(V, facets)
        Dt = torch.zeros(V.n_dofs, dtype=torch.bool)
        if len(dedges):
            Dt[V.entity_dofs(1)[dedges].reshape(-1)] = True
        g2l = ent.vertex_g2l.cpu().long()
        fverts = torch.unique(ent.facets.cpu().long()[facets].reshape(-1))
        Pz = torch.zeros(Z.n_dofs, dtype=torch.bool)
        Pz[Z.entity_dofs(0)[g2l[fverts]].reshape(-1)] = True
        e1 = Z.entity_dofs(1)
        if e1.shape[1]:
            Pz[e1[port_edges].reshape(-1)] = True
        Dz = torch.zeros(Z.n_dofs, dtype=torch.bool)
        if len(dedges):
            ev = torch.unique(ent.edges.cpu().long()[dedges].reshape(-1))
            Dz[Z.entity_dofs(0)[g2l[ev]].reshape(-1)] = True
            if e1.shape[1]:
                Dz[e1[dedges].reshape(-1)] = True
        Ft, Fz = Pt & ~Dt, Pz & ~Dz
        self.Pt, self.Dt, self.Ft = Pt, Dt & Pt, Ft
        self.free_t = torch.nonzero(Ft).reshape(-1)
        self.free_z = torch.nonzero(Fz).reshape(-1)
        nt, nz = len(self.free_t), len(self.free_z)
        lt = torch.full((V.n_dofs,), -1, dtype=torch.long)
        lt[self.free_t] = torch.arange(nt)
        lz = torch.full((Z.n_dofs,), -1, dtype=torch.long)
        lz[self.free_z] = torch.arange(nz)
        dofs_t = lt[V.cell_dofs.cpu().long()[cells]]
        dofs_z = lz[Z.cell_dofs.cpu().long()[cells]]

        def assemble(loc, rows, cols, nr, ncol):
            keep = (rows[:, :, None] >= 0) & (cols[:, None, :] >= 0)
            out = torch.zeros(nr, ncol, dtype=loc.dtype)
            out.index_put_((rows[:, :, None].expand_as(loc)[keep], cols[:, None, :].expand_as(loc)[keep]),
                           loc[keep], accumulate=True)
            return out
        wd = w.to(dt)
        T = assemble(torch.einsum("fq,fqid,fqjd->fij", w, vt, vt), dofs_t, dofs_t, nt, nt)
        Btt = assemble(torch.einsum("f,fq,fqid,fqjd->fij", imu, wd, vt.to(dt), vt.to(dt)), dofs_t, dofs_t, nt, nt)
        Ktt = assemble(torch.einsum("f,fq,fqi,fqj->fij", imu, wd, ct.to(dt), ct.to(dt)), dofs_t, dofs_t, nt, nt)
        Mtt = assemble(torch.einsum("f,fq,fqid,fqjd->fij", eps, wd, vt.to(dt), vt.to(dt)), dofs_t, dofs_t, nt, nt)
        Btz = assemble(torch.einsum("f,fq,fqid,fqjd->fij", imu, wd, vt.to(dt), gz.to(dt)), dofs_t, dofs_z, nt, nz)
        Kzz = assemble(torch.einsum("f,fq,fqid,fqjd->fij", imu, wd, gz.to(dt), gz.to(dt)), dofs_z, dofs_z, nz, nz)
        Mzz = assemble(torch.einsum("f,fq,fqi,fqj->fij", eps, wd, vz.to(dt), vz.to(dt)), dofs_z, dofs_z, nz, nz)
        k2 = self.k0 ** 2
        Att = (Ktt - k2 * Mtt).numpy()
        B = np.block([[Btt.numpy(), Btz.numpy()], [Btz.numpy().T, (Kzz - k2 * Mzz).numpy()]])
        X = np.linalg.solve(B, np.vstack([Att, np.zeros((nz, nt))]))
        self.Xt, self.Xz = X[:nt], X[nt:]
        self.T = T.numpy()
        self.Btt, self.Btz = Btt.numpy(), Btz.numpy()
        self.nt, self.nz = nt, nz
        self.complex = complex_mat
        lam, vec = scipy.linalg.eig(self.Xt)
        b2 = -lam
        order_ = np.lexsort((b2.imag, np.abs(b2.imag), -b2.real))
        self.beta2 = b2[order_]
        self.vecs = vec[:, order_]

    def mode(self, i):
        """dict(x, y, beta, r, N, X3, R3, xTx, gamma) of the sorted mode i (a simple mode): x normalised by its
        largest entry; beta on the branch Im beta <= 0. Only with real material tensors (neither eps_cell nor
        mu_cell of a complex dtype): a beta^2 whose imaginary part is at most 1e-10 max(|beta^2|, k0^2) is made
        real (and x with it), and for such a beta^2 > 0 with Im N < 0 the signs of beta, r and N are flipped. With
        complex material tensors neither happens, even when beta^2 is real."""
        b2 = complex(self.beta2[i])
        x = self.vecs[:, i].astype(complex)
        x = x / x[np.argmax(np.abs(x))]
        real = (not self.complex) and abs(b2.imag) <= 1e-10 * max(abs(b2), self.k0 ** 2)
        if real:
            b2, x = complex(b2.real), x.real.astype(complex)
        lam = -b2
        y = (self.Xz @ x) / lam
        beta = sqrt_branch(b2)
        r = 1j * beta * (self.Btt @ x + self.Btz @ y)
        Nk = complex(x @ r)
        if real and b2.real > 0 and Nk.imag < 0:
            beta, r, Nk = -beta, -r, -Nk
        X3 = np.zeros(self.V.n_dofs, dtype=complex)
        X3[self.free_t.numpy()] = x
        R3 = np.zeros(self.V.n_dofs, dtype=complex)
        R3[self.free_t.numpy()] = r
        xTx = complex(x @ self.T @ x)
        return dict(x=x, y=y, beta=beta, beta2=b2, r=r, N=Nk, X3=X3, R3=R3, xTx=xTx, gamma=Nk / xTx, real=real)


# ======================================================================================
# my own solve with explicit port operators (no border)
# ======================================================================================
def port_operator_8b(X3, R3, Nv, trace=None, gamma_r=0.0):
    """(idx, P [p, p]) of an 8b port on its DOFs: R N^-1 R^T, plus gamma_r (I - Pi)^T T (I - Pi) with
    Pi = X N^-1 R^T for a nonzero remainder (``trace`` a PortTrace for T and the DOFs)."""
    X3, R3, Nv = (np.asarray(v, dtype=complex) for v in (X3, R3, Nv))
    if trace is not None:
        idx = trace.idx.numpy()
    else:
        idx = np.nonzero((np.abs(R3) > 0).any(1) | (np.abs(X3) > 0).any(1))[0]
    Rp, Xp = R3[idx], X3[idx]
    P = (Rp / Nv[None, :]) @ Rp.T
    if complex(gamma_r) != 0:
        T = trace.T.numpy()
        Pi = (Xp / Nv[None, :]) @ Rp.T
        I = np.eye(len(idx))
        P = P + complex(gamma_r) * (I - Pi).T @ T @ (I - Pi)
    return idx, P


def port_sparams(S, M, k0, dirichlet, ports):
    """My own S-parameters of a volume problem with explicit port operators.

    ``ports``: list of dicts with ``idx``, ``P`` (the port operator on its DOFs, dense), ``R`` [N, K] (the source
    functionals: 2 R a), ``read`` [N, K] (the read-out t = read^T E), ``norm`` [K] (N for 8b, gamma for 8a ports).
    E = 0 on ``dirichlet`` (bool [N]); SciPy's sparse LU, all modes of all ports driven. Returns S [K_all, K_all]
    (receiver x driver) and E [N, K_all]."""
    A = PR.to_scipy(S).astype(np.complex128) - (k0 * k0) * PR.to_scipy(M).astype(np.complex128)
    N = A.shape[0]
    A = A.tolil()
    for p in ports:
        idx = np.asarray(p["idx"])
        ii, jj = np.meshgrid(idx, idx, indexing="ij")
        A = A + sp.csr_matrix((np.asarray(p["P"]).reshape(-1), (ii.reshape(-1), jj.reshape(-1))), shape=(N, N))
    A = sp.csr_matrix(A)
    free = ~np.asarray(dirichlet)
    lu = spla.splu(A[free][:, free].tocsc())
    rhs = np.concatenate([2 * np.asarray(p["R"], dtype=complex) for p in ports], 1)
    E = np.zeros((N, rhs.shape[1]), dtype=complex)
    E[free] = lu.solve(rhs[free])
    t = np.concatenate([np.asarray(p["read"], dtype=complex).T @ E for p in ports], 0)
    norms = np.concatenate([np.asarray(p["norm"], dtype=complex) for p in ports])
    root = np.array([principal_sqrt(v) for v in norms])
    K = len(norms)
    return (t - np.eye(K)) * root[:, None] / root[None, :], E


def port_8b_dict(X3, R3, Nv, trace=None, gamma_r=0.0, N=None, offset=0):
    """The ``port_sparams`` entry of an 8b port (vectors on the V numbering placed at ``offset`` of [N])."""
    X3, R3, Nv = (np.asarray(v, dtype=complex) for v in (X3, R3, Nv))
    if X3.ndim == 1:
        X3, R3, Nv = X3[:, None], R3[:, None], np.atleast_1d(Nv)
    idx, P = port_operator_8b(X3, R3, Nv, trace, gamma_r)
    n = X3.shape[0] if N is None else N
    Rf = np.zeros((n, R3.shape[1]), dtype=complex)
    Rf[offset:offset + R3.shape[0]] = R3
    return dict(idx=np.asarray(idx) + offset, P=P, R=Rf, read=Rf / Nv[None, :], norm=Nv)


def port_8a_dict(ref, gammas, gamma_r=0.0):
    """The ``port_sparams`` entry of an 8a port from my dense 8a reference (``_multimode_reference.PortRef``)."""
    W = np.asarray(ref.W, dtype=complex)
    g = np.asarray(gammas, dtype=complex)
    idx = ref.idx.numpy()
    Wp = W[idx]
    P = (Wp * (g - complex(gamma_r))[None, :]) @ Wp.T
    if complex(gamma_r) != 0:
        P = P + complex(gamma_r) * ref.T.numpy()
    return dict(idx=idx, P=P, R=W * g[None, :], read=W, norm=g)


def unitarity_defect(S_par, prop):
    idx = np.nonzero(np.asarray(prop))[0]
    Sp = np.asarray(S_par)[np.ix_(idx, idx)]
    return float(np.abs(Sp.conj().T @ Sp - np.eye(len(idx))).max())


# ======================================================================================
# closed forms of transmission lines
# ======================================================================================
def coax_z0(ra, rb, eps=1.0, mu=1.0):
    """Z0 = (eta0 / 2 pi) sqrt(mu / eps) ln(b / a)."""
    return ETA0 / (2 * math.pi) * math.sqrt(mu / eps) * math.log(rb / ra)


def hammerstad_jensen(u, eps_r):
    """(eps_eff, Z0) of an open microstrip of width ratio u = w / h, zero thickness (Hammerstad and Jensen 1980,
    static: eps_eff to 0.2 %, Z0 to 0.01 % of their reference for 0.01 <= u <= 100, eps_r <= 128)."""
    a = 1 + math.log((u ** 4 + (u / 52) ** 2) / (u ** 4 + 0.432)) / 49 + math.log(1 + (u / 18.1) ** 3) / 18.7
    b = 0.564 * ((eps_r - 0.9) / (eps_r + 3)) ** 0.053
    eps_eff = (eps_r + 1) / 2 + (eps_r - 1) / 2 * (1 + 10 / u) ** (-a * b)
    f = 6 + (2 * math.pi - 6) * math.exp(-(30.666 / u) ** 0.7528)
    z01 = ETA0 / (2 * math.pi) * math.log(f / u + math.sqrt(1 + (2 / u) ** 2))
    return eps_eff, z01 / math.sqrt(eps_eff)


def crisscross_box(a, b, nx, ny, length, nz=1):
    """My own C4v-symmetric port mesh (for a square, a = b, nx = ny): the rectangle [0, a] x [0, b] in nx x ny
    rectangles, each cut into four triangles through its centre (both diagonals), extruded over [0, length] in nz
    layers, every prism split into three tetrahedra by the smallest-vertex rule. Side sets port1 (z = 0), port2
    (z = length), xmin, xmax, ymin, ymax and pec (the four walls). The port's triangulation is that of the 2-D
    crisscross mesh, symmetric under every symmetry of the square (TE10 / TE01 exactly degenerate)."""
    xs, ys = np.linspace(0, a, nx + 1), np.linspace(0, b, ny + 1)
    pts2, idx = [], {}
    for i in range(nx + 1):
        for j in range(ny + 1):
            idx[i, j] = len(pts2)
            pts2.append((xs[i], ys[j]))
    tris = []
    for i in range(nx):
        for j in range(ny):
            c = len(pts2)
            pts2.append(((xs[i] + xs[i + 1]) / 2, (ys[j] + ys[j + 1]) / 2))
            v00, v10, v11, v01 = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]
            tris += [(v00, v10, c), (v10, v11, c), (v11, v01, c), (v01, v00, c)]
    n2 = len(pts2)
    zs = np.linspace(0, length, nz + 1)
    pts = np.array([(x, y, z) for z in zs for x, y in pts2])
    tets = []
    for k in range(nz):
        for t in tris:
            tets += _split_prism([v + k * n2 for v in t], [v + (k + 1) * n2 for v in t])
    tets = np.array(tets, dtype=np.int64)
    tol = 1e-12 * max(a, b, length)
    tests = {
        "port1": lambda X: np.abs(X[..., 2]).max(-1) < tol,
        "port2": lambda X: np.abs(X[..., 2] - length).max(-1) < tol,
        "xmin": lambda X: np.abs(X[..., 0]).max(-1) < tol,
        "xmax": lambda X: np.abs(X[..., 0] - a).max(-1) < tol,
        "ymin": lambda X: np.abs(X[..., 1]).max(-1) < tol,
        "ymax": lambda X: np.abs(X[..., 1] - b).max(-1) < tol,
    }
    return _mesh_with_sides(pts, tets, tests, union={"pec": ("xmin", "xmax", "ymin", "ymax")})


def graded(a, b, h0, ratio):
    """Grid coordinates from a to b: first cell h0 at a, then growing by ``ratio``, the cells rescaled to end at b."""
    sizes, total = [], 0.0
    h = h0
    while total + h < abs(b - a) * (1 - 1e-12):
        sizes.append(h)
        total += h
        h *= ratio
    if not sizes:
        return np.array([a, b], dtype=float)
    rest = abs(b - a) - total
    if rest < 0.5 * sizes[-1]:
        sizes[-1] += rest
    else:
        sizes.append(rest)
    sizes = np.array(sizes) * abs(b - a) / sum(sizes)
    return a + np.sign(b - a) * np.concatenate([[0.0], np.cumsum(sizes)])


def square_coax_energy(n_outer, n_inner):
    """G = int |grad phi|^2 (phi = 1 on the inner square conductor, 0 on the outer one) of the square coax with
    outer side n_outer and inner side n_inner grid steps (same centre), by my own 5-point finite differences: the
    discrete Dirichlet energy, the sum over grid edges of (phi_i - phi_j)^2 (independent of the step). Converges
    like h^(4/3) (the re-entrant corners)."""
    import scipy.sparse as sp_
    import scipy.sparse.linalg as spla_
    n = n_outer
    c0 = (n_outer - n_inner) // 2
    assert 2 * c0 + n_inner == n_outer
    fixed = np.zeros((n + 1, n + 1), dtype=bool)
    value = np.zeros((n + 1, n + 1))
    fixed[0, :] = fixed[-1, :] = fixed[:, 0] = fixed[:, -1] = True
    fixed[c0:c0 + n_inner + 1, c0:c0 + n_inner + 1] = True
    value[c0:c0 + n_inner + 1, c0:c0 + n_inner + 1] = 1.0
    free = ~fixed
    num = -np.ones((n + 1, n + 1), dtype=np.int64)
    num[free] = np.arange(int(free.sum()))
    rows, cols, vals = [], [], []
    rhs = np.zeros(int(free.sum()))
    for i, j in zip(*np.nonzero(free)):
        p = num[i, j]
        rows.append(p)
        cols.append(p)
        vals.append(4.0)
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            q = (i + di, j + dj)
            if free[q]:
                rows.append(p)
                cols.append(num[q])
                vals.append(-1.0)
            else:
                rhs[p] += value[q]
    A = sp_.csr_matrix((vals, (rows, cols)), shape=(len(rhs), len(rhs)))
    phi = value.copy()
    phi[free] = spla_.spsolve(A.tocsc(), rhs)
    return float(((phi[1:, :] - phi[:-1, :]) ** 2).sum() + ((phi[:, 1:] - phi[:, :-1]) ** 2).sum())


def square_coax_reference(ratio=3, base=32, rate=4.0 / 3.0):
    """(G, observed rate): my finite-difference G of the square coax with outer / inner side ``ratio`` (an integer),
    Richardson-extrapolated from grids of base, 2 base, 4 base steps along the outer side at the rate 4/3."""
    gs = [square_coax_energy(ratio * base * m, base * m) for m in (1, 2, 4)]
    observed = math.log2((gs[0] - gs[1]) / (gs[1] - gs[2]))
    return gs[2] + (gs[2] - gs[1]) / (2 ** rate - 1), observed
