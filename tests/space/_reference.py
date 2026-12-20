"""Reference machinery of the ``tensormesh.space`` tests, written from the mathematics only.

Specification: sections 3.1 to 3.4 and 6 of the foundation design (draft 5). Nothing in this
module calls ``tensormesh.space``; the import guard below only records whether the module
exists, so that the self-tests in ``test_reference.py`` run before the feature does.

Contents
--------
* Quadrature of my own: Gauss-Legendre on [0, 1] (numpy) and collapsed (Duffy) Gauss rules on
  the reference triangle and tetrahedron.
* Barycentric coordinates of the reference simplex; Whitney forms and the Raviart-Thomas basis
  of section 3.3 in (sorted) reference coordinates; the same functions written directly in
  physical coordinates on straight cells (the polynomial extensions of test 7).
* The geometry map F_K of a cell from its nodes (affine, or P2 = curved); the sorted map
  sigma_K, eta = sigma_K^{-1}(xi), J~ = J_K D sigma; the maps of section 3.2 at arbitrary mesh
  reference points.
* Curved edges and faces from their nodes in their canonical frames: canonical tangent
  t = dx/dr, canonical normal N_c (2-D: (t_y, -t_x); 3-D: dx/dr1 x dx/dr2).
* Incidence matrices G (vertex -> edge, +-1 along canonical edges) and C (edge -> face).
* The degree-4 sorted-frame nodal Lagrange family of test 14, against the family protocol.
* Mesh fixtures: shuffled cells, local vertex orders covering every permutation (hence
  det J_K < 0 in about half the cells), rotated and sheared, curved P2 meshes with displaced
  mid-edge nodes (one displacement per edge, so shared by its cells), generator meshes with
  their lower-dimensional gmsh blocks, scattered corner ids.
* Traces (second half of section 3.4): the facet rule, the matching points of each side from
  facet_embed and EMBEDS, the trace geometry from the facet's own nodes (points, canonical
  normal, FxW = w_q |N_c|, the normal out of the minus cell, the orientation), the mapped bases
  of each side, cell-facet signs, facet measures, per-cell polynomials (fields that jump), a
  protocol family whose facet functional uses the trace's own rule, and the guard that skips
  the trace tests while V.trace raises NotImplementedError.
* The assembler over function spaces (unit 2, assembler design draft 3): the guard that skips
  its tests while ``from tensormesh.space import SpaceAssembler`` raises ImportError; my own
  per-cell tables at my own or the library's quadrature points; a dense reference assembler
  (element matrices placed with cell DOF tables, node-major lifting of fields with
  components, block matrices in a given field order); point data interpolated with my own
  geometry basis; L2 errors; the manufactured solutions of tests 4 and 6; the cavity
  eigenvalues of test 5; unit-square / unit-cube grids, rotated or sheared, for convergence.
* The assembler of boundary-facet forms (unit 3, facet-forms design draft 3): the guard that skips
  its tests while ``from tensormesh.space import SpaceFacetAssembler`` raises ImportError; the
  library's facet rule and my own; my own facet geometry (points, curved surface measure, the outward
  normal at every point) and the mapped bases, point data and fields of the cell behind each facet,
  for a dense reference assembler on facets (facet_place); the tangential trace; parallelotopes with
  known faces and rotated boxes for the identities and the waveguide problems.
* The ready-made electromagnetic forms, wave ports and the waveguide example (unit 4, em-slice design
  draft 3): the guards that skip their tests while ``from tensormesh.space import WavePort`` raises
  ImportError (and neither forms.py nor ports.py exists) or while examples/maxwell/waveguide_sparams.py does
  not exist, and the loader of the example; my own TE_mn profile of a rectangle and finite differences in
  its plane; my own S-parameters of a guide with a dielectric plug (closed form, and an independent solve
  of the interface conditions); my dense reference of the port vector and norm; my own selection of port,
  wall and plug cells by coordinates; the two-port pipeline of section 2.3 written with hand-made
  integrands on the real assemblers of units 2 and 3 (the discrete reference of the S-parameters), of any
  degree of the N1curl space (unit 6).
* Nedelec (first kind) and Raviart-Thomas elements of degree 1 to 4 (unit 6, high-order design draft 3):
  the guard of the unit-6 tests; my own orthonormal test bases of 2.3 (Gram-Schmidt of the ordered
  monomials in exact rational arithmetic under d! int p q); my own functionals of 2.3 on the entities of the
  sorted reference cell (the reference entity tables, canonical parameters, the pull-backs J_e^T g, N_c . g,
  adj(J~) g); my own dual basis from a spanning set of barycentric monomials times the Whitney 1-forms /
  the lowest-order RT functions (and, for the self-tests, the monomial spanning set of 2.4), mapped to
  physical cells; the numbering rule of the protocol for several DOFs per entity; my own DOFs of a field on
  straight and curved meshes (entity integrals through the entities' own nodes); point location on straight
  meshes, Newton inversion of a curved cell; meshes with randomly permuted global vertex ids on which every
  relative position of a shared facet occurs; a single curved cell.

Only mesh infrastructure of TensorMesh is used: ``Mesh``, ``mesh.entities`` (section 3.1, with
its own tests in tests/mesh/test_entities.py), and the ``Element`` tables (``edge``, ``face``,
``classify_nodes``, ``get_basis``, ``get_quadrature``); the unit-4 discrete reference uses the assemblers of
units 2 and 3 through their public interface, with integrands of my own.
"""
import itertools
import math
import os
import sys
from fractions import Fraction

import meshio
import numpy as np
import pytest
import torch

from tensormesh import Mesh
from tensormesh.element import Line, Tetrahedron, Triangle, element_type2element, element_type2order

try:
    import tensormesh.space as tm_space
except ModuleNotFoundError as _error:  # the feature is not implemented yet
    if _error.name != "tensormesh.space":
        raise                            # a broken import inside the module must fail, not skip
    tm_space = None

HAVE_SPACE = tm_space is not None
needs_space = pytest.mark.skipif(
    not HAVE_SPACE, reason="feature not implemented yet: there is no module tensormesh.space")


def api(name):
    """An export of ``tensormesh.space``; a missing export fails the test, it never skips."""
    if not hasattr(tm_space, name):
        pytest.fail("tensormesh.space does not export %r (section 3.3, imports)" % name)
    return getattr(tm_space, name)


DT = torch.float64


# ======================================================================================
# conventions of the design
# ======================================================================================
def perms(D):
    """``PERMS``: permutations of range(D + 1), in the order of itertools."""
    return list(itertools.permutations(range(D + 1)))


def embeds(D):
    """``EMBEDS``: D-permutations of range(D + 1), in the order of itertools."""
    return list(itertools.permutations(range(D + 1), D))


def cell_class(D):
    return Triangle if D == 2 else Tetrahedron


def local_edges(D):
    """``Element.edge`` as tuples (rows ascending)."""
    return [tuple(int(v) for v in e) for e in cell_class(D).edge.tolist()]


def local_faces(D):
    """``Tetrahedron.face`` as tuples (rows ascending); empty in 2-D."""
    return [tuple(int(v) for v in f) for f in Tetrahedron.face] if D == 3 else []


def local_facets(D):
    """Local facet m, opposite local vertex m: ``Element.edge`` (2-D), ``Element.face`` (3-D)."""
    return local_edges(D) if D == 2 else local_faces(D)


def _first(mask):
    """Index tuple and flat position of the first True entry of a boolean tensor."""
    i = int(torch.nonzero(mask.reshape(-1))[0, 0])
    return tuple(int(v) for v in np.unravel_index(i, tuple(mask.shape))), i


def close(actual, expected, rtol=1e-10, atol=1e-10, what="", nonfinite=False):
    """``actual == expected`` to round-off, relative to the size of ``expected``; reports the
    worst entry. Shapes must be equal (no broadcasting). A NaN or an infinity fails: in
    ``actual`` always, in ``expected`` unless ``nonfinite=True``, which instead requires the
    non-finite entries of the two to coincide (NaN with NaN, an infinity with the same
    infinity; componentwise for complex values) and compares the finite ones."""
    actual = torch.as_tensor(actual)
    expected = torch.as_tensor(expected)
    assert tuple(actual.shape) == tuple(expected.shape), \
        "%s: shape %s, expected %s" % (what, tuple(actual.shape), tuple(expected.shape))
    cplx = actual.is_complex() or expected.is_complex()
    # resolve_conj: a lazily conjugated tensor (x.conj(), some autograd results) cannot be viewed as real
    a = actual.detach().cpu().to(torch.complex128 if cplx else DT).resolve_conj()
    b = expected.detach().cpu().to(a.dtype).resolve_conj()
    if a.numel() == 0:
        return
    ra = torch.view_as_real(a.contiguous()) if cplx else a   # componentwise views for the checks
    rb = torch.view_as_real(b.contiguous()) if cplx else b
    fa, fb = torch.isfinite(ra), torch.isfinite(rb)
    if nonfinite:
        same = (fa & fb) | (torch.isnan(ra) & torch.isnan(rb)) | (torch.isinf(rb) & (ra == rb))
        if not bool(same.all()):
            idx, i = _first(~same)
            raise AssertionError("%s: the non-finite entries differ; first at %s: %s vs expected %s"
                                 % (what, idx, ra.reshape(-1)[i].item(), rb.reshape(-1)[i].item()))
        both = fa & fb
        a, b = torch.where(both, ra, torch.zeros_like(ra)), torch.where(both, rb, torch.zeros_like(rb))
    else:
        for name, finite, values in (("the result", fa, ra), ("the expected value", fb, rb)):
            if not bool(finite.all()):
                idx, i = _first(~finite)
                raise AssertionError("%s: %d non-finite entries in %s; first at %s: %s%s"
                                     % (what, int((~finite).sum()), name, idx, values.reshape(-1)[i].item(),
                                        "" if name == "the result" else
                                        " (pass nonfinite=True to compare non-finite values)"))
    scale = float(b.abs().max())
    err = (a - b).abs()
    tol = atol * max(scale, 1.0) + rtol * b.abs()
    bad = ~(err <= tol)                                 # a NaN difference counts as bad
    if bool(bad.any()):
        i = int(torch.argmax(torch.where(bad, err - tol, torch.full_like(err, -1.0)).reshape(-1)))
        idx = np.unravel_index(i, tuple(a.shape))
        raise AssertionError("%s: %d of %d entries differ; worst at %s: %s vs expected %s "
                             "(|diff| %.3e, scale %.3e)"
                             % (what, int(bad.sum()), bad.numel(), tuple(int(v) for v in idx),
                                a.reshape(-1)[i].item(), b.reshape(-1)[i].item(),
                                err.reshape(-1)[i].item(), scale))


# ======================================================================================
# quadrature of my own
# ======================================================================================
def gauss_01(n):
    """n-point Gauss-Legendre rule on [0, 1]: exact through degree 2n - 1; weights sum to 1."""
    x, w = np.polynomial.legendre.leggauss(n)
    return torch.tensor((x + 1) / 2, dtype=DT), torch.tensor(w / 2, dtype=DT)


def triangle_rule(n):
    """Collapsed Gauss rule on the reference triangle (x = u, y = (1 - u) v): exact through
    total degree 2n - 2; weights sum to 1/2."""
    u, wu = gauss_01(n)
    U, V = torch.meshgrid(u, u, indexing="ij")
    W = wu[:, None] * wu[None, :] * (1 - U)
    return torch.stack([U, (1 - U) * V], -1).reshape(-1, 2), W.reshape(-1)


def tetra_rule(n):
    """Collapsed Gauss rule on the reference tetrahedron: exact through total degree 2n - 3;
    weights sum to 1/6."""
    u, wu = gauss_01(n)
    U, V, W = torch.meshgrid(u, u, u, indexing="ij")
    pts = torch.stack([U, (1 - U) * V, (1 - U) * (1 - V) * W], -1).reshape(-1, 3)
    w = wu[:, None, None] * wu[None, :, None] * wu[None, None, :] * (1 - U) ** 2 * (1 - V)
    return pts, w.reshape(-1)


def simplex_rule(D, n):
    return triangle_rule(n) if D == 2 else tetra_rule(n)


# ======================================================================================
# reference simplex
# ======================================================================================
def ref_vertices(D):
    """[D + 1, D]: v0 = 0, va = e_a."""
    return torch.cat([torch.zeros(1, D, dtype=DT), torch.eye(D, dtype=DT)])


def bary(xi):
    """Barycentric coordinates (1 - sum xi, xi_1, ..., xi_D) of points [..., D]."""
    return torch.cat([1 - xi.sum(-1, keepdim=True), xi], -1)


def bary_grad(D):
    """[D + 1, D]: row a is grad_xi lambda_a."""
    return torch.cat([-torch.ones(1, D, dtype=DT), torch.eye(D, dtype=DT)])


def cross2(a, b):
    """2-D cross product a_x b_y - a_y b_x."""
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def random_ref_points(D, n, seed, margin=0.1):
    """n points strictly inside the reference D-simplex (Dirichlet sample pulled towards the
    barycentre); D = 1 gives points of [0, 1]."""
    g = torch.Generator().manual_seed(seed)
    lam = -torch.log(torch.rand(n, D + 1, generator=g, dtype=DT))
    lam = lam / lam.sum(1, keepdim=True)
    lam = (1 - margin) * lam + margin / (D + 1)
    return lam[:, 1:].contiguous()


def embed_points(D, code, r):
    """Section 3.4: xi_q = sum_a lambda_a(r_q) v_{loc[a]}, loc = EMBEDS[code]; r [Q, D - 1]."""
    loc = list(embeds(D)[code])
    return bary(r.to(DT)) @ ref_vertices(D)[loc]


def facet_reference_normal(D, verts):
    """Canonical (unnormalised) normal of the reference sub-simplex with the given vertex
    indices in their canonical (ascending) order: 2-D (t_y, -t_x), 3-D (vb - va) x (vc - va)."""
    V = ref_vertices(D)
    if D == 2:
        t = V[verts[1]] - V[verts[0]]
        return torch.stack([t[1], -t[0]])
    return torch.linalg.cross(V[verts[1]] - V[verts[0]], V[verts[2]] - V[verts[0]])


# ======================================================================================
# reference bases of the shipped lowest-order families (section 3.3)
# ======================================================================================
def whitney_ref(D, eta):
    """Whitney forms mu_a grad mu_b - mu_b grad mu_a of the reference edges (a, b), a < b, in
    the order of Element.edge, at reference points eta [P, D].

    Returns value [P, nE, D] and curl [P, nE] (2-D scalar curl) or [P, nE, 3]."""
    eta = eta.to(DT)
    mu, G = bary(eta), bary_grad(D)
    P = eta.shape[0]
    values, curls = [], []
    for a, b in local_edges(D):
        values.append(mu[:, a, None] * G[b] - mu[:, b, None] * G[a])
        if D == 2:
            curls.append((2 * cross2(G[a], G[b])).expand(P))
        else:
            curls.append((2 * torch.linalg.cross(G[a], G[b])).expand(P, 3))
    return torch.stack(values, 1), torch.stack(curls, 1)


def rt_ref(D, eta):
    """RT basis (-1)^k (eta - v_k) (2-D), (-1)^k 2 (eta - v_k) (3-D), k the opposite vertex,
    at reference points eta [P, D]: value [P, D + 1, D], div [P, D + 1]."""
    eta = eta.to(DT)
    c = 1.0 if D == 2 else 2.0
    V = ref_vertices(D)
    P = eta.shape[0]
    values = [(-1) ** k * c * (eta - V[k]) for k in range(D + 1)]
    divs = [torch.full((P,), (-1) ** k * c * D, dtype=DT) for k in range(D + 1)]
    return torch.stack(values, 1), torch.stack(divs, 1)


# ======================================================================================
# monomials, nodal bases, polynomials
# ======================================================================================
def exponents(D, k):
    """Exponent tuples of the monomials of total degree <= k in D variables."""
    return [e for t in range(k + 1) for e in itertools.product(range(t + 1), repeat=D)
            if sum(e) == t]


def monomials(x, exps):
    """Values [N, M] and gradients [N, M, D] of the monomials ``exps`` at x [N, D]."""
    N, D = x.shape
    vals, grads = [], []
    for e in exps:
        v = torch.ones(N, dtype=x.dtype)
        for d, k in enumerate(e):
            if k:
                v = v * x[:, d] ** k
        vals.append(v)
        g = []
        for d in range(D):
            if e[d] == 0:
                g.append(torch.zeros(N, dtype=x.dtype))
                continue
            w = e[d] * x[:, d] ** (e[d] - 1) if e[d] > 1 else torch.full((N,), float(e[d]), dtype=x.dtype)
            for dd, k in enumerate(e):
                if dd != d and k:
                    w = w * x[:, dd] ** k
            g.append(w)
        grads.append(torch.stack(g, -1))
    return torch.stack(vals, 1), torch.stack(grads, 1)


class NodalBasis:
    """Nodal Lagrange basis of degree ``degree`` on the given nodes: phi_i(node_j) = delta_ij,
    by inversion of the monomial Vandermonde matrix in float64."""

    def __init__(self, nodes, degree):
        self.nodes = torch.as_tensor(nodes, dtype=DT)
        self.D = self.nodes.shape[1]
        self.exps = exponents(self.D, degree)
        assert len(self.exps) == self.nodes.shape[0], "the nodes are not unisolvent for P_k"
        V, _ = monomials(self.nodes, self.exps)
        self.coef = torch.linalg.inv(V)                       # [M, nb]

    def __call__(self, x):
        val, grad = monomials(torch.as_tensor(x, dtype=DT), self.exps)
        return val @ self.coef, torch.einsum("pmd,mn->pnd", grad, self.coef)


def lagrange_basis(D, degree):
    """The mesh-frame nodal basis of "Lagrange" / "DG" of ``degree``: nodal at the rows of
    Element.get_basis(degree) (section 3.3); degree 0 is the constant 1."""
    if degree == 0:
        return lambda xi: (torch.ones(xi.shape[0], 1, dtype=DT),
                           torch.zeros(xi.shape[0], 1, D, dtype=DT))
    return NodalBasis(cell_class(D).get_basis(degree, DT), degree)


def lagrange_nodes(D, degree):
    """Reference nodes of the "Lagrange" / "DG" basis: get_basis(degree), or the barycentre."""
    if degree == 0:
        return torch.full((1, D), 1.0 / (D + 1), dtype=DT)
    return cell_class(D).get_basis(degree, DT).clone()


class Polynomial:
    """A scalar polynomial of total degree ``degree`` in physical coordinates with random
    coefficients; ``__call__`` keeps the dtype of x."""

    def __init__(self, D, degree, seed):
        self.exps = exponents(D, degree)
        g = torch.Generator().manual_seed(seed)
        self.c = torch.randn(len(self.exps), generator=g, dtype=DT)

    def __call__(self, x):
        v, _ = monomials(x.to(DT), self.exps)
        return (v @ self.c).to(x.dtype)

    def grad(self, x):
        _, g = monomials(x.to(DT), self.exps)
        return torch.einsum("nmd,m->nd", g, self.c).to(x.dtype)


# ======================================================================================
# geometry
# ======================================================================================
class Geometry:
    """F_K of every cell from its nodes: affine from the corners (order 1, or the straight
    order-3 fixtures), or P2 from the six / ten nodes, the shape functions written in
    barycentric coordinates and matched to the TensorMesh node order by classify_nodes.
    ``J[c, p, i, j] = dx_i / dxi_j`` (the transpose of Transformation.jacobian)."""

    def __init__(self, mesh, points=None, keep_graph=False):
        et = mesh.default_element_type
        self.element = element_type2element(et)
        self.D = self.element.dim
        self.order = element_type2order[et]
        cells = mesh.cells[et].detach().cpu().long()
        points = mesh.points if points is None else points
        self.points = points.to(DT) if keep_graph else points.detach().cpu().to(DT)
        if keep_graph:
            cells = cells.to(points.device)
        self.corners = cells[:, :self.D + 1]
        if self.order == 2:
            self.slots, n_interior = self.element.classify_nodes(2)
            assert n_interior == 0
            self.cells = cells
        else:
            self.slots = [("vertex", a, 0) for a in range(self.D + 1)]
            self.cells = self.corners

    @property
    def n_cell(self):
        return self.cells.shape[0]

    def shape(self, xi):
        lam, G = bary(xi), bary_grad(self.D)
        P = xi.shape[0]
        N, dN = [], []
        for kind, a, _ in self.slots:
            if kind == "vertex":
                if self.order == 2:
                    N.append(lam[:, a] * (2 * lam[:, a] - 1))
                    dN.append((4 * lam[:, a] - 1)[:, None] * G[a])
                else:
                    N.append(lam[:, a])
                    dN.append(G[a].expand(P, self.D))
            else:
                i, k = local_edges(self.D)[a]
                N.append(4 * lam[:, i] * lam[:, k])
                dN.append(4 * (lam[:, k, None] * G[i] + lam[:, i, None] * G[k]))
        return torch.stack(N, 1), torch.stack(dN, 1)

    def map(self, xi, cells=None):
        """x [C, P, D] and J [C, P, D, D] at reference points xi [P, D] (shared) or
        [C, P, D] (one set per cell)."""
        X = self.points[self.cells[_cell_index(cells)]]
        xi = xi.to(DT)
        if xi.dim() == 2:
            N, dN = self.shape(xi)
            return (torch.einsum("pn,cnd->cpd", N, X), torch.einsum("pnj,cni->cpij", dN, X))
        C, P = xi.shape[:2]
        N, dN = self.shape(xi.reshape(-1, self.D))
        N, dN = N.reshape(C, P, N.shape[1]), dN.reshape(C, P, dN.shape[1], self.D)
        return torch.einsum("cpn,cnd->cpd", N, X), torch.einsum("cpnj,cni->cpij", dN, X)


def _cell_index(cells):
    """None (all cells), a slice, or an integer index tensor / list."""
    if cells is None:
        return slice(None)
    if isinstance(cells, slice):
        return cells
    return torch.as_tensor(cells, dtype=torch.long).cpu()


def sorted_frame(corners):
    """p (p[c, a] = local index of the vertex with the a-th smallest id, i.e.
    PERMS[cell_perm]) and D sigma [C, D, D] with columns v_{p[a]} - v_{p[0]}, a = 1..D."""
    p = torch.argsort(corners, dim=1)
    D = corners.shape[1] - 1
    Vp = ref_vertices(D)[p]
    return p, (Vp[:, 1:] - Vp[:, :1]).transpose(1, 2)


def eta_of(xi, p):
    """eta = sigma^{-1}(xi): its barycentric coordinates are mu_a = lambda_{p[a]}(xi).
    xi [P, D] or [C, P, D] -> [C, P, D]."""
    lam = bary(xi.to(DT))
    if lam.dim() == 2:
        lam = lam.expand(p.shape[0], -1, -1)
    mu = torch.gather(lam, 2, p[:, None, :].expand(-1, lam.shape[1], -1))
    return mu[..., 1:]


def sigma_of(eta, p):
    """xi = sigma(eta) = sum_a mu_a(eta) v_{p[a]}; eta [C, P, D] -> [C, P, D]."""
    V = ref_vertices(p.shape[1] - 1)[p]                     # [C, D + 1, D]
    return torch.einsum("cpa,cad->cpd", bary(eta.to(DT)), V)


def _sorted_jacobian(geom, xi, cells):
    corners = geom.corners[_cell_index(cells)]
    x, J = geom.map(xi, cells)
    p, Ds = sorted_frame(corners)
    Jt = J @ Ds[:, None]                                     # J~ = J_K D sigma
    return x, p, Jt


def mapped_n1curl(geom, xi, cells=None):
    """Section 3.2, covariant: phi = J~^{-T} phi^(eta); curl = J~ curl^ / det J~ (3-D),
    curl^ / det J~ (2-D), signed determinant."""
    D = geom.D
    x, p, Jt = _sorted_jacobian(geom, xi, cells)
    C, P = x.shape[:2]
    det, inv = torch.linalg.det(Jt), torch.linalg.inv(Jt)
    v, c = whitney_ref(D, eta_of(xi, p).reshape(-1, D))
    nb = v.shape[1]                       # explicit sizes: a reshape with -1 fails for zero cells
    value = torch.einsum("cpji,cpnj->cpni", inv, v.reshape(C, P, nb, D))
    if D == 3:
        curl = torch.einsum("cpij,cpnj->cpni", Jt, c.reshape(C, P, nb, 3)) / det[..., None, None]
    else:
        curl = c.reshape(C, P, nb) / det[..., None]
    return {"value": value, "curl": curl}


def mapped_rt(geom, xi, cells=None):
    """Section 3.2, contravariant: phi = J~ phi^(eta) / det J~, div = div^ / det J~."""
    D = geom.D
    x, p, Jt = _sorted_jacobian(geom, xi, cells)
    C, P = x.shape[:2]
    det = torch.linalg.det(Jt)
    v, d = rt_ref(D, eta_of(xi, p).reshape(-1, D))
    nb = v.shape[1]
    value = torch.einsum("cpij,cpnj->cpni", Jt, v.reshape(C, P, nb, D)) / det[..., None, None]
    return {"value": value, "div": d.reshape(C, P, nb) / det[..., None]}


def mapped_sorted_identity(geom, xi, family, cells=None):
    """Section 3.2, identity in the sorted frame: phi = phi^(eta), grad = J~^{-T} grad phi^."""
    D = geom.D
    x, p, Jt = _sorted_jacobian(geom, xi, cells)
    C, P = x.shape[:2]
    tab = family.tabulate(cell_class(D), 4, eta_of(xi, p).reshape(-1, D))
    inv = torch.linalg.inv(Jt)
    nb = tab["value"].shape[1]
    grad = torch.einsum("cpji,cpnj->cpni", inv, tab["grad"].reshape(C, P, nb, D))
    return {"value": tab["value"].reshape(C, P, nb), "grad": grad}


def mapped_mesh_identity(geom, xi, basis, cells=None):
    """Mesh frame, identity: phi = phi^(xi), grad = J_K^{-T} grad phi^(xi); xi [P, D] (shared)
    or [C, P, D] (one set per cell, e.g. the matching points of a trace)."""
    x, J = geom.map(xi, cells)
    C, P = x.shape[:2]
    xi = xi.to(DT)
    if xi.dim() == 2:
        val, grad_hat = basis(xi)
        grad = torch.einsum("cpji,pnj->cpni", torch.linalg.inv(J), grad_hat)
        return {"value": val[None].expand(C, P, -1).clone(), "grad": grad}
    val, grad_hat = basis(xi.reshape(-1, geom.D))
    nb = val.shape[1]                     # explicit sizes: a reshape with -1 fails for zero cells
    grad = torch.einsum("cpji,cpnj->cpni", torch.linalg.inv(J), grad_hat.reshape(C, P, nb, geom.D))
    return {"value": val.reshape(C, P, nb), "grad": grad}


def reference_tabulate(mesh, family, degree, xi, cells=None, custom=None, points=None):
    """What V.tabulate(xi, cells) must return for the families of this test suite, with the
    geometry of ``points`` (default: mesh.points). "N1curl" / "RT" of degree 1 are the closed
    forms of 3.3 (foundation design); of degree >= 2 my own dual basis (unit 6, mapped_ho)."""
    geom = Geometry(mesh, points=points)
    if family == "N1curl":
        return mapped_n1curl(geom, xi, cells) if degree == 1 else mapped_ho(geom, xi, "N1curl", degree, cells)
    if family == "RT":
        return mapped_rt(geom, xi, cells) if degree == 1 else mapped_ho(geom, xi, "RT", degree, cells)
    if family in ("Lagrange", "DG"):
        return mapped_mesh_identity(geom, xi, lagrange_basis(geom.D, degree), cells)
    return mapped_sorted_identity(geom, xi, custom, cells)


def reference_evaluation(mesh, family, degree, order=2, points=None, custom=None):
    """What an evaluator of quadrature order ``order`` must give at ``points`` (default:
    mesh.points): x, JxW = w_q |det J_K| and the mapped basis at the points of
    Element.get_quadrature(order), all from my own geometry, in float64."""
    geom = Geometry(mesh, points=points)
    w, q = geom.element.get_quadrature(order, DT)
    x, J = geom.map(q)
    basis = reference_tabulate(mesh, family, degree, q, custom=custom, points=points)
    return dict(x=x, JxW=w * torch.linalg.det(J).abs(), basis=basis)


def contract(table, u, cell_dofs):
    """sum_i table[e, q, i, ...] u[..., cell_dofs[e, i]] for u of any leading shape."""
    u = torch.as_tensor(u)
    coeff = u.detach().cpu()[..., torch.as_tensor(cell_dofs).cpu()]
    dtype = torch.promote_types(table.dtype, coeff.dtype)
    table, coeff = table.to(dtype), coeff.to(dtype)
    if table.dim() == 3:
        return torch.einsum("eqn,...en->...eq", table, coeff)
    return torch.einsum("eqnd,...en->...eqd", table, coeff)


def points_buffer(ev, mesh):
    """The points buffer of an evaluator. Section 3.4 does not name it: a buffer called
    ``points`` (possibly in a submodule) of the shape of mesh.points, else the only floating or
    complex buffer of that shape; anything else fails the test."""
    shape = tuple(mesh.points.shape)
    named = [(n, b) for n, b in ev.named_buffers()
             if (b.is_floating_point() or b.is_complex()) and tuple(b.shape) == shape]
    called = [b for n, b in named if n.split(".")[-1] == "points"]
    if len(called) == 1:
        return called[0]
    if len(named) == 1:
        return named[0][1]
    pytest.fail("cannot identify the points buffer of the evaluator among %s" % [n for n, _ in named])


# ======================================================================================
# the lowest-order bases written in physical coordinates (straight cells)
# ======================================================================================
def sorted_corner_positions(mesh, K):
    """[D + 1, D]: the corners of cell K in ascending global id."""
    et = mesh.default_element_type
    D = element_type2element(et).dim
    corners = mesh.cells[et][K, :D + 1].cpu()
    return mesh.points.detach().cpu().to(DT)[corners[torch.argsort(corners)]]


def whitney_phys(Xs, x):
    """Whitney forms mu_a grad mu_b - mu_b grad mu_a, mu the barycentric coordinates of the
    straight cell with sorted corners Xs [D + 1, D], extended to all x [N, D].
    Returns value [N, nE, D] and the (constant) curl [nE] or [nE, 3]."""
    D = Xs.shape[1]
    x = x.to(DT)
    Tinv = torch.linalg.inv((Xs[1:] - Xs[0]).T)
    mu = bary((x - Xs[0]) @ Tinv.T)
    Gp = bary_grad(D) @ Tinv                                 # rows grad_x mu_a
    values, curls = [], []
    for a, b in local_edges(D):
        values.append(mu[:, a, None] * Gp[b] - mu[:, b, None] * Gp[a])
        curls.append(2 * cross2(Gp[a], Gp[b]) if D == 2 else 2 * torch.linalg.cross(Gp[a], Gp[b]))
    return torch.stack(values, 1), torch.stack(curls, 0)


def rt_phys(Xs, x):
    """RT basis (-1)^k c (x - x_{s_k}) / det J~ on the straight cell with sorted corners Xs,
    extended to all x [N, D]: value [N, D + 1, D], div [D + 1]."""
    D = Xs.shape[1]
    x = x.to(DT)
    c = 1.0 if D == 2 else 2.0
    det = torch.linalg.det((Xs[1:] - Xs[0]).T)
    values = [(-1) ** k * c * (x - Xs[k]) / det for k in range(D + 1)]
    divs = torch.tensor([(-1) ** k * c * D for k in range(D + 1)], dtype=DT) / det
    return torch.stack(values, 1), divs


# ======================================================================================
# incidence matrices (test 13)
# ======================================================================================
def incidence(ent):
    """G [n_edge, n_vertex]: -1 at the lower, +1 at the higher vertex of every edge (the
    canonical direction). C [n_face, n_edge] (3-D; None in 2-D): the boundary of face
    (a, b, c), oriented a -> b -> c -> a around N_c = (xb - xa) x (xc - xa), traverses (b, c)
    and (a, b) along and (a, c) against their canonical directions; face_edges lists
    (b, c), (a, c), (a, b), so the row is +1, -1, +1 on those columns."""
    edges, g2l = ent.edges.cpu(), ent.vertex_g2l.cpu()
    rows = torch.arange(ent.n_edge)
    G = torch.zeros(ent.n_edge, ent.n_vertex, dtype=DT)
    G[rows, g2l[edges[:, 0]]] = -1.0
    G[rows, g2l[edges[:, 1]]] = 1.0
    if ent.dim == 2:
        return G, None
    fe = ent.face_edges.cpu()
    f = torch.arange(ent.n_face)
    C = torch.zeros(ent.n_face, ent.n_edge, dtype=DT)
    C[f, fe[:, 0]] = 1.0
    C[f, fe[:, 1]] = -1.0
    C[f, fe[:, 2]] = 1.0
    return G, C


# ======================================================================================
# entities as curves and surfaces from their nodes
# ======================================================================================
def edge_nodes(mesh):
    """[n_edge, 2] (lo, hi) or [n_edge, 3] (lo, hi, mid-edge node) of every edge, the
    mid-edge node read in the cell edge_cell through classify_nodes."""
    ent = mesh.entities
    et = mesh.default_element_type
    el, order = element_type2element(et), element_type2order[et]
    lo_hi = ent.edges.cpu()
    if order != 2:
        return lo_hi.clone()
    slots, _ = el.classify_nodes(2)
    slot_of = {a: i for i, (kind, a, _) in enumerate(slots) if kind == "edge"}
    cells = mesh.cells[et].cpu()
    K, m = ent.edge_cell.cpu(), ent.edge_local.cpu()
    mid = cells[K, torch.tensor([slot_of[int(v)] for v in m], dtype=torch.long)]
    return torch.cat([lo_hi, mid[:, None]], 1)


def edge_curve(points, nodes, r):
    """x(r) and the canonical tangent t = dx/dr, [n, Q, D], along edges given by ``nodes``
    (rows lo, hi[, mid]) at parameters r [Q] in [0, 1] counted from lo."""
    points = points.detach().cpu().to(DT)
    r = r.to(DT)[None, :, None]
    x_lo, x_hi = points[nodes[:, 0]][:, None], points[nodes[:, 1]][:, None]
    if nodes.shape[1] == 2:
        return x_lo + r * (x_hi - x_lo), (x_hi - x_lo).expand(-1, r.shape[1], -1).clone()
    x_m = points[nodes[:, 2]][:, None]
    x = (1 - r) * (1 - 2 * r) * x_lo + r * (2 * r - 1) * x_hi + 4 * r * (1 - r) * x_m
    t = (4 * r - 3) * x_lo + (4 * r - 1) * x_hi + (4 - 8 * r) * x_m
    return x, t


def face_nodes(mesh):
    """[n_face, 3] (a, b, c) or [n_face, 6] (a, b, c, m_bc, m_ac, m_ab) of every face."""
    ent = mesh.entities
    abc = ent.faces.cpu()
    en = edge_nodes(mesh)
    if en.shape[1] == 2:
        return abc.clone()
    fe = ent.face_edges.cpu()
    return torch.cat([abc, en[fe[:, 0], 2:], en[fe[:, 1], 2:], en[fe[:, 2], 2:]], 1)


def face_surface(points, nodes, r):
    """x(r), dx/dr1, dx/dr2 [F, Q, 3] in the canonical parameters r [Q, 2] of the faces."""
    points = points.detach().cpu().to(DT)
    r = r.to(DT)
    l0, l1, l2 = 1 - r[:, 0] - r[:, 1], r[:, 0], r[:, 1]
    z = torch.zeros_like(l0)
    if nodes.shape[1] == 3:
        N = torch.stack([l0, l1, l2], 1)
        d0 = torch.stack([z + 1, z, z], 1)
        d1 = torch.stack([z, z + 1, z], 1)
        d2 = torch.stack([z, z, z + 1], 1)
    else:
        N = torch.stack([l0 * (2 * l0 - 1), l1 * (2 * l1 - 1), l2 * (2 * l2 - 1),
                         4 * l1 * l2, 4 * l0 * l2, 4 * l0 * l1], 1)
        d0 = torch.stack([4 * l0 - 1, z, z, z, 4 * l2, 4 * l1], 1)
        d1 = torch.stack([z, 4 * l1 - 1, z, 4 * l2, z, 4 * l0], 1)
        d2 = torch.stack([z, z, 4 * l2 - 1, 4 * l1, 4 * l0, z], 1)
    X = points[nodes]
    x = torch.einsum("qn,fnd->fqd", N, X)
    dr1 = torch.einsum("qn,fnd->fqd", d1 - d0, X)
    dr2 = torch.einsum("qn,fnd->fqd", d2 - d0, X)
    return x, dr1, dr2


def facet_frames(mesh, facets, r, points=None):
    """At facet parameters r [Q, D - 1] of the given facets: the physical point x, the
    canonical tangents (2-D: [t]; 3-D: [dx/dr1, dx/dr2]) and the canonical normal N_c,
    from the facet's own nodes."""
    pts = mesh.points if points is None else points
    D = mesh.entities.dim
    facets = torch.as_tensor(facets).cpu()
    if D == 2:
        x, t = edge_curve(pts, edge_nodes(mesh)[facets], r.reshape(-1))
        return x, [t], torch.stack([t[..., 1], -t[..., 0]], -1)
    x, d1, d2 = face_surface(pts, face_nodes(mesh)[facets], r)
    return x, [d1, d2], torch.linalg.cross(d1, d2)


def linear_field(D, seed, constant=False):
    """g(x) = a + B x with random a and B (B not symmetric, so g is not a gradient and its
    circulation along a curved edge differs from the one along the chord); ``constant``: B = 0.
    Keeps the dtype of x."""
    gen = torch.Generator().manual_seed(seed)
    a = torch.randn(D, generator=gen, dtype=DT)
    B = torch.zeros(D, D, dtype=DT) if constant else torch.randn(D, D, generator=gen, dtype=DT)

    def g(x):
        return a.to(x.dtype) + x @ B.to(x.dtype).T
    g.a, g.B = a, B
    return g


def circulations(mesh, g, r, w, straight=False):
    """int_0^1 g(x(r)) . t(r) dr along every edge in its canonical direction, with the rule
    (r, w) on [0, 1]; ``straight`` uses the chord instead of the curved edge."""
    nodes = edge_nodes(mesh)
    if straight:
        nodes = nodes[:, :2]
    x, t = edge_curve(mesh.points, nodes, r)
    D = x.shape[-1]
    gx = g(x.reshape(-1, D)).reshape(x.shape)
    return ((gx * t).sum(-1) * w.to(DT)).sum(-1)


def fluxes(mesh, g, r, w, straight=False):
    """int g(x(r)) . N_c(r) dr over every facet in its canonical orientation, with the rule
    (r [Q, D - 1], w [Q]) on the reference facet; ``straight``: the flat facet of the corners."""
    D = mesh.entities.dim
    if D == 2:
        nodes = edge_nodes(mesh)
        x, t = edge_curve(mesh.points, nodes[:, :2] if straight else nodes, r.reshape(-1))
        N = torch.stack([t[..., 1], -t[..., 0]], -1)
    else:
        nodes = face_nodes(mesh)
        x, d1, d2 = face_surface(mesh.points, nodes[:, :3] if straight else nodes, r)
        N = torch.linalg.cross(d1, d2)
    gx = g(x.reshape(-1, D)).reshape(x.shape)
    return ((gx * N).sum(-1) * w.to(DT)).sum(-1)


def interior_facet_groups(mesh):
    """Interior facets grouped by (side, facet_embed code): (side, code, positions in
    interior_facets, cells on that side)."""
    ent = mesh.entities
    fi = ent.interior_facets.cpu()
    groups = []
    for s in (0, 1):
        codes, cells = ent.facet_embed.cpu()[fi, s], ent.facet_cells.cpu()[fi, s]
        for code in torch.unique(codes).tolist():
            pos = torch.nonzero(codes == code).reshape(-1)
            groups.append((s, int(code), pos, cells[pos]))
    return fi, groups


def side_fields(mesh, tabulate, cell_dofs, U, r, keys=("value",)):
    """For every interior facet and both sides: the fields sum_i U[:, cell_dofs[K, i]] phi_{K,i}
    at the matching points xi = sum_a lambda_a(r) v_{loc_K[a]} (section 3.4) of the facet
    parameters r, from ``tabulate(xi, cells)`` (V.tabulate or a reference).
    Returns the interior facet ids and {key: [2, F, Q, R, ...]}."""
    D = mesh.entities.dim
    fi, groups = interior_facet_groups(mesh)
    cell_dofs = torch.as_tensor(cell_dofs).cpu()
    out = {}
    filled = torch.zeros(2, len(fi), dtype=torch.long)
    for s, code, pos, cells in groups:
        tab = tabulate(embed_points(D, code, r), cells)
        coeff = U[:, cell_dofs[cells]]
        filled[s, pos] += 1
        for key in keys:
            val = torch.einsum("cqn...,rcn->cqr...", tab[key].detach().cpu().to(U.dtype), coeff)
            if key not in out:
                out[key] = torch.zeros((2, len(fi)) + tuple(val.shape[1:]), dtype=val.dtype)
            out[key][s, pos] = val
    assert bool((filled == 1).all()), "every interior facet must be visited once per side"
    return fi, out


def edge_occurrence_groups(mesh):
    """Every (cell, local edge) of a mesh grouped by (local edge m, forward), forward meaning
    that the cell's local direction edge[m][0] -> edge[m][1] runs from the lower to the higher
    vertex id: yields (m, forward, cells, global edge ids)."""
    ent = mesh.entities
    D = ent.dim
    ce = ent.cell_edges.cpu()
    corners = Geometry(mesh).corners
    for m, (i, j) in enumerate(local_edges(D)):
        fwd = corners[:, i] < corners[:, j]
        for forward in (True, False):
            cells = torch.nonzero(fwd == forward).reshape(-1)
            if len(cells):
                yield m, forward, cells, ce[cells, m]


def edge_ref_points(D, m, forward, r):
    """Mesh reference points of the canonical edge parameters r (from the lower vertex id) on
    local edge m of a cell, given the direction flag of edge_occurrence_groups."""
    i, j = local_edges(D)[m]
    if not forward:
        i, j = j, i
    V = ref_vertices(D)
    r = r.to(DT)[:, None]
    return (1 - r) * V[i] + r * V[j]


# ======================================================================================
# closure of facets, Lagrange node tables, sorted-frame numbering
# ======================================================================================
def closure(ent, facets):
    """Vertex positions (indices into ``vertices``), edge ids and face ids (3-D) of the
    closure of the given facets, through face_edges and vertex_g2l (section 3.3)."""
    F = torch.unique(torch.as_tensor(facets, dtype=torch.long).cpu())
    verts = torch.unique(ent.vertex_g2l.cpu()[ent.facets.cpu()[F].reshape(-1)])
    if ent.dim == 2:
        return verts, F, torch.zeros(0, dtype=torch.long)
    return verts, torch.unique(ent.face_edges.cpu()[F].reshape(-1)), F


def lagrange_mesh_nodes(mesh):
    """The nodes of the mesh-order Lagrange space per entity: ``vertices`` (point ids),
    ``edges`` [n_edge, order - 1] from the lower to the higher vertex id, ``interior``
    [E, n_interior] in slot order. Read from every incident cell; they must agree."""
    ent = mesh.entities
    et = mesh.default_element_type
    el, order = element_type2element(et), element_type2order[et]
    D = el.dim
    slots, n_interior = el.classify_nodes(order)
    ledges = local_edges(D)
    cells = mesh.cells[et].cpu().tolist()
    ce = ent.cell_edges.cpu().tolist()
    table = [[None] * (order - 1) for _ in range(ent.n_edge)]
    interior = []
    for K, row in enumerate(cells):
        inner = []
        for i, (kind, a, j) in enumerate(slots):
            if kind == "edge":
                ga, gb = row[ledges[a][0]], row[ledges[a][1]]
                pos = (j if ga < gb else order - j) - 1
                e = ce[K][a]
                if table[e][pos] is None:
                    table[e][pos] = row[i]
                assert table[e][pos] == row[i], "the cells of edge %d disagree on its nodes" % e
            elif kind == "interior":
                inner.append(row[i])
        interior.append(inner)
    return dict(vertices=ent.vertices.cpu().clone(),
                edges=torch.tensor(table, dtype=torch.long).reshape(ent.n_edge, order - 1),
                interior=torch.tensor(interior, dtype=torch.long).reshape(len(cells), n_interior))


def _sorted_corner_lists(mesh):
    et = mesh.default_element_type
    D = element_type2element(et).dim
    return torch.sort(mesh.cells[et][:, :D + 1].cpu(), 1).values.tolist()


def sorted_cell_dofs(mesh, family):
    """cell_dofs of "N1curl" / "RT" by the local-ordering and numbering rules of 3.3: local
    j is sorted reference edge Element.edge[j] (N1curl) or the facet opposite sorted vertex j
    (RT); DOF e belongs to edge e, DOF f to facet f."""
    ent = mesh.entities
    D = ent.dim
    s = _sorted_corner_lists(mesh)
    if family == "N1curl":
        eid = {tuple(e): i for i, e in enumerate(ent.edges.cpu().tolist())}
        rows = [[eid[(c[a], c[b])] for a, b in local_edges(D)] for c in s]
        nb = len(local_edges(D))
    else:
        fid = {tuple(f): i for i, f in enumerate(ent.facets.cpu().tolist())}
        rows = [[fid[tuple(v for i, v in enumerate(c) if i != k)] for k in range(D + 1)] for c in s]
        nb = D + 1
    return torch.tensor(rows, dtype=torch.long).reshape(len(s), nb)


# ======================================================================================
# the degree-4 sorted-frame nodal family of test 14
# ======================================================================================
EDGE_R = (0.25, 0.5, 0.75)
FACE_R = ((0.25, 0.25), (0.5, 0.25), (0.25, 0.5))   # barycentric (2,1,1)/4, (1,2,1)/4, (1,1,2)/4
CELL_TRI = ((0.25, 0.25), (0.5, 0.25), (0.25, 0.5))  # in the sorted reference cell: the
CELL_TET = ((0.25, 0.25, 0.25),)                       # mu_0-, mu_1-, mu_2-heavy interior points


class SortedLagrange4:
    """Nodal Lagrange of degree 4 in the sorted frame, registered from the test through the
    family protocol of section 3.3 (duck-typed: deliberately not a subclass of ElementFamily).

    Triangles: one DOF per vertex, three per edge (r = 1/4, 1/2, 3/4 in the canonical
    direction), three in the cell (interior points that the sorting permutation moves).
    Tetrahedra: one per vertex, three per edge, three per face (FACE_R in the face's canonical
    parameters), one in the cell. Local order: vertices, Element.edge, Element.face, cell, as
    the protocol prescribes, read on the sorted reference cell."""

    frame = "sorted"
    mapping = "identity"
    value_shape = ()
    derivative = "grad"

    def __init__(self, name="verifier-sorted-lagrange-4"):
        self.name = name
        self._bases = {}

    def supports(self, cell, degree):
        return cell in (Triangle, Tetrahedron) and degree == 4

    def dofs_per_entity(self, cell, degree):
        return (1, 3, 3) if cell is Triangle else (1, 3, 3, 1)

    def nodes(self, cell):
        D = cell.dim
        V = ref_vertices(D)
        rows = [V[a] for a in range(D + 1)]
        for a, b in local_edges(D):
            rows += [(1 - r) * V[a] + r * V[b] for r in EDGE_R]
        for a, b, c in local_faces(D):
            rows += [(1 - r1 - r2) * V[a] + r1 * V[b] + r2 * V[c] for r1, r2 in FACE_R]
        rows += [torch.tensor(q, dtype=DT) for q in (CELL_TRI if D == 2 else CELL_TET)]
        return torch.stack(rows)

    def _basis(self, cell):
        if cell not in self._bases:
            self._bases[cell] = NodalBasis(self.nodes(cell), 4)
        return self._bases[cell]

    def tabulate(self, cell, degree, points):
        pts = torch.as_tensor(points).detach().to(device="cpu", dtype=DT)
        val, grad = self._basis(cell)(pts)
        return {"value": val, "grad": grad}

    def dual(self, cell, degree):
        I3 = torch.eye(3, dtype=DT)
        out = [(torch.zeros(1, 0, dtype=DT), torch.ones(1, 1, dtype=DT)),
               (torch.tensor(EDGE_R, dtype=DT)[:, None], I3.clone())]
        if cell is Tetrahedron:
            out.append((torch.tensor(FACE_R, dtype=DT), I3.clone()))
            out.append((torch.tensor(CELL_TET, dtype=DT), torch.ones(1, 1, dtype=DT)))
        else:
            out.append((torch.tensor(CELL_TRI, dtype=DT), I3.clone()))
        return out


CUSTOM = SortedLagrange4()


def register_custom():
    """Register CUSTOM (idempotently, replace=True) and return its name."""
    api("register_family")(CUSTOM, replace=True)
    return CUSTOM.name


def custom_layout(ent):
    """Offsets of the global numbering rule for CUSTOM: (offset per dimension, k per dimension, n_dofs)."""
    D = ent.dim
    k = (1, 3, 3) if D == 2 else (1, 3, 3, 1)
    counts = (ent.n_vertex, ent.n_edge, ent.n_cell) if D == 2 else \
        (ent.n_vertex, ent.n_edge, ent.n_face, ent.n_cell)
    offsets, total = [], 0
    for kd, n in zip(k, counts):
        offsets.append(total)
        total += kd * n
    return offsets, k, total


def custom_cell_dofs(mesh):
    """cell_dofs of CUSTOM by the rules of 3.3 (local order of the sorted reference cell,
    dof = offset[d] + entity_id * k_d + j)."""
    ent = mesh.entities
    D = ent.dim
    offsets, k, _ = custom_layout(ent)
    g2l = ent.vertex_g2l.cpu().tolist()
    eid = {tuple(e): i for i, e in enumerate(ent.edges.cpu().tolist())}
    fid = {tuple(f): i for i, f in enumerate(ent.faces.cpu().tolist())} if D == 3 else {}
    rows = []
    for K, c in enumerate(_sorted_corner_lists(mesh)):
        row = [offsets[0] + g2l[v] for v in c]
        for a, b in local_edges(D):
            row += [offsets[1] + 3 * eid[(c[a], c[b])] + j for j in range(3)]
        for f in local_faces(D):
            row += [offsets[2] + 3 * fid[tuple(c[i] for i in f)] + j for j in range(3)]
        row += [offsets[D] + k[D] * K + j for j in range(k[D])]
        rows.append(row)
    return torch.tensor(rows, dtype=torch.long).reshape(len(rows), 15 if D == 2 else 35)


def custom_node_positions(mesh):
    """[n_dofs, D]: the physical point of every global DOF of CUSTOM: vertices; edge points at
    EDGE_R from the lower vertex along the (curved) edge; face points at FACE_R in the face's
    canonical parameters; cell points F_K(sigma_K(eta_j)) with eta_j in the sorted frame."""
    ent = mesh.entities
    D = ent.dim
    pts = mesh.points.detach().cpu().to(DT)
    out = [pts[ent.vertices.cpu()]]
    x, _ = edge_curve(pts, edge_nodes(mesh), torch.tensor(EDGE_R, dtype=DT))
    out.append(x.reshape(-1, D))
    if D == 3:
        x, _, _ = face_surface(pts, face_nodes(mesh), torch.tensor(FACE_R, dtype=DT))
        out.append(x.reshape(-1, D))
    geom = Geometry(mesh)
    eta = torch.tensor(CELL_TRI if D == 2 else CELL_TET, dtype=DT)
    p, _ = sorted_frame(geom.corners)
    xi = sigma_of(eta[None].expand(geom.n_cell, -1, -1), p)
    x, _ = geom.map(xi)
    out.append(x.reshape(-1, D))
    return torch.cat(out, 0)


# ======================================================================================
# mesh fixtures
# ======================================================================================
def _rotation(axis, angle):
    k = np.asarray(axis, dtype=float)
    k = k / np.linalg.norm(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


_C2, _S2 = math.cos(0.55), math.sin(0.55)
#: rotation x shear x scaling (non-symmetric: a transposed Jacobian is never right) + shift
AFFINE = {
    2: (np.array([[_C2, -_S2], [_S2, _C2]]) @ np.array([[1.0, 0.45], [0.0, 1.0]])
        @ np.diag([0.5, 0.65]), np.array([-0.4, 0.3])),
    3: (_rotation((1.0, 2.0, 2.0), 0.7) @ np.array([[1.0, 0.35, 0.2], [0.0, 1.0, 0.3], [0.0, 0.0, 1.0]])
        @ np.diag([0.8, 0.7, 0.9]), np.array([0.2, -0.3, 0.1])),
}
ELEMENT_TYPE = {(2, 1): "triangle", (2, 2): "triangle6", (2, 3): "triangle10",
                (3, 1): "tetra", (3, 2): "tetra10", (3, 3): "tetra20", (3, 4): "tetra35"}


def _grid_topology(D, n):
    """Corner coordinates, cells and a lower-dimensional block of a structured grid: an
    nx x ny grid of squares cut into two triangles (alternating diagonals), or an n^3 grid of
    cubes cut into the six Kuhn tetrahedra."""
    ids, coords, cells, lower = {}, [], [], []
    if D == 2:
        nx, ny = n
        for j in range(ny + 1):
            for i in range(nx + 1):
                ids[i, j] = len(coords)
                coords.append((float(i), float(j)))
        for j in range(ny):
            for i in range(nx):
                a, b, c, d = ids[i, j], ids[i + 1, j], ids[i, j + 1], ids[i + 1, j + 1]
                cells += [[a, b, d], [a, d, c]] if (i + j) % 2 == 0 else [[a, b, c], [b, d, c]]
        lower = [[ids[i, 0], ids[i + 1, 0]] for i in range(nx)]
    else:
        (m,) = n
        for k in range(m + 1):
            for j in range(m + 1):
                for i in range(m + 1):
                    ids[i, j, k] = len(coords)
                    coords.append((float(i), float(j), float(k)))
        for k in range(m):
            for j in range(m):
                for i in range(m):
                    for axes in itertools.permutations(range(3)):
                        v = [i, j, k]
                        tet = [ids[tuple(v)]]
                        for ax in axes:
                            v[ax] += 1
                            tet.append(ids[tuple(v)])
                        cells.append(tet)
        for j in range(m):
            for i in range(m):
                lower += [[ids[i, j, 0], ids[i + 1, j, 0], ids[i + 1, j + 1, 0]],
                          [ids[i, j, 0], ids[i, j + 1, 0], ids[i + 1, j + 1, 0]]]
    return np.array(coords, dtype=float), cells, lower


def _covering_targets(rng, E, D):
    """Indices into PERMS for E cells: every permutation equally often when E >= |PERMS|
    (shuffled), distinct random ones otherwise."""
    n = len(perms(D))
    if E >= n:
        idx = [i % n for i in range(E)]
        rng.shuffle(idx)
        return idx
    return [int(i) for i in rng.choice(n, size=E, replace=False)]


def _displace_mid_edge_nodes(points, rows, element, rng, eps):
    """Move every mid-edge node of a P2 mesh by eps * s in a random direction, s the smallest
    singular value of the affine Jacobians of the cells around its edge. Then
    |J_lin^{-1} delta| <= eps in every incident cell, which bounds the change of the Jacobian
    and keeps the curved cells from folding. One displacement per node, i.e. per edge, so the
    cells sharing an edge share its curve."""
    D = element.dim
    slots, _ = element.classify_nodes(2)
    vslot = {a: i for i, (kind, a, _) in enumerate(slots) if kind == "vertex"}
    scale = {}
    for row in rows:
        X = points[[int(row[vslot[a]]) for a in range(D + 1)]]
        s = np.linalg.svd((X[1:] - X[0]).T, compute_uv=False)[-1]
        for i, (kind, _, _) in enumerate(slots):
            if kind == "edge":
                pid = int(row[i])
                scale[pid] = min(scale.get(pid, np.inf), s)
    for pid in sorted(scale):
        d = rng.normal(size=D)
        points[pid] = points[pid] + eps * scale[pid] * d / np.linalg.norm(d)


def _default_eps(D):
    return 0.05 if D == 2 else 0.04


def grid_mesh(D, order, seed, n=None, curved=False, eps=None, orphan=False, affine=None):
    """A hand-built mesh: structured grid, rotated and sheared (AFFINE, or ``affine``), cells in
    random order, local vertex orders chosen so that argsort(local corner ids) runs through
    every permutation of PERMS (so cell_perm takes every value and det J_K has both signs),
    every point id relabelled at random (scattered corner ids), higher-order nodes in
    TensorMesh order shared by their edge / face, a lower-dimensional block; ``curved``
    displaces every mid-edge node (_displace_mid_edge_nodes)."""
    rng = np.random.default_rng(seed)
    n = n or ((4, 3) if D == 2 else (2,))
    coords, cells, lower = _grid_topology(D, n)
    A, b = AFFINE[D] if affine is None else affine
    coords = coords @ A.T + b
    element = cell_class(D)
    V = len(coords)
    edge_set = {tuple(sorted((c[x], c[y]))) for c in cells for x, y in local_edges(D)}
    face_set = {tuple(sorted(c[i] for i in f)) for c in cells for f in local_faces(D)}
    slots, n_interior = element.classify_nodes(order) if order >= 2 else (None, 0)
    if order == 1:
        n_nodes = 0
    elif D == 2:
        n_nodes = (order - 1) * len(edge_set) + n_interior * len(cells)
    else:
        assert order <= 4
        n_nodes = ((order - 1) * len(edge_set) + math.comb(order - 1, 2) * len(face_set)
                   + math.comb(order - 1, 3) * len(cells))
    n_total = V + n_nodes + (1 if orphan else 0)
    final = rng.permutation(n_total)
    points = np.zeros((n_total, D))
    cid = [int(final[v]) for v in range(V)]
    for v in range(V):
        points[cid[v]] = coords[v]
    counter = [V]
    shared = {}

    def node(key, position):
        if key not in shared:
            pid = int(final[counter[0]])
            counter[0] += 1
            points[pid] = position
            shared[key] = pid
        return shared[key]

    P = perms(D)
    cells = [cells[i] for i in rng.permutation(len(cells))]
    conn = []
    for c, t in zip(cells, _covering_targets(rng, len(cells), D)):
        s = sorted(cid[v] for v in c)
        local = [None] * (D + 1)
        for a in range(D + 1):
            local[P[t][a]] = s[a]
        conn.append(local)
    if order >= 2:
        ref = element.get_basis(order, DT).numpy()
        ledges = local_edges(D)
        rows = []
        for K, c in enumerate(conn):
            Xc = points[c]
            row = []
            for slot, (kind, a, j) in enumerate(slots):
                xi = ref[slot]
                lam = np.concatenate([[1.0 - xi.sum()], xi])
                position = lam @ Xc
                if kind == "vertex":
                    row.append(c[a])
                elif kind == "edge":
                    ga, gb = c[ledges[a][0]], c[ledges[a][1]]
                    k = j if ga < gb else order - j
                    row.append(node(("edge", min(ga, gb), max(ga, gb), k), position))
                elif D == 3:
                    zero = [i for i in range(4) if abs(lam[i]) < 1e-12]
                    if not zero:                           # a cell node (order 4)
                        row.append(node(("cell", K, slot), position))
                        continue
                    # a face node, keyed by its face and its lattice coordinates there in ascending vertex id
                    (opposite,) = zero
                    on_face = sorted((c[i], round(float(lam[i]) * order)) for i in range(4) if i != opposite)
                    row.append(node(("face",) + tuple(v for v, _ in on_face) + tuple(m for _, m in on_face),
                                    position))
                else:
                    row.append(node(("cell", K, slot), position))
            rows.append(row)
        conn = rows
    if orphan:
        points[int(final[counter[0]])] = np.full(D, 10.0)
        counter[0] += 1
    assert counter[0] == n_total
    if curved:
        assert order == 2
        _displace_mid_edge_nodes(points, conn, element, rng, _default_eps(D) if eps is None else eps)
    blocks = [(ELEMENT_TYPE[D, order], np.array(conn, dtype=np.int64)),
              ("line" if D == 2 else "triangle", np.array([[cid[v] for v in f] for f in lower],
                                                          dtype=np.int64))]
    return Mesh(meshio.Mesh(points=points, cells=blocks))


def from_generator(mesh, seed, curved=False, eps=None):
    """A generator mesh, rotated and sheared (AFFINE), with its cells in random order and
    local vertex orders permuted to cover PERMS (edge nodes follow their edges); the other
    (lower-dimensional gmsh) blocks are kept; ``curved`` displaces every mid-edge node."""
    rng = np.random.default_rng(seed)
    et = mesh.default_element_type
    element, order = element_type2element(et), element_type2order[et]
    D = element.dim
    assert order in (1, 2)
    A, b = AFFINE[D]
    points = mesh.points.detach().cpu().numpy().astype(float) @ A.T + b
    cells = mesh.cells[et].cpu().numpy()
    slots, _ = element.classify_nodes(order)
    vslot = {a: i for i, (kind, a, _) in enumerate(slots) if kind == "vertex"}
    eslot = {a: i for i, (kind, a, _) in enumerate(slots) if kind == "edge"}
    ledges = local_edges(D)
    edge_index = {frozenset(e): m for m, e in enumerate(ledges)}
    P = perms(D)
    rows = []
    for K, t in zip(rng.permutation(len(cells)), _covering_targets(rng, len(cells), D)):
        old = cells[K]
        srt = np.argsort(old[[vslot[a] for a in range(D + 1)]], kind="stable")
        sigma = [None] * (D + 1)                 # new local j = old local sigma[j]
        for a in range(D + 1):
            sigma[P[t][a]] = int(srt[a])
        new = []
        for kind, a, _ in slots:
            if kind == "vertex":
                new.append(old[vslot[sigma[a]]])
            else:
                m_old = edge_index[frozenset((sigma[ledges[a][0]], sigma[ledges[a][1]]))]
                new.append(old[eslot[m_old]])
        rows.append(new)
    rows = np.array(rows, dtype=np.int64)
    if curved:
        assert order == 2
        _displace_mid_edge_nodes(points, rows, element, rng, _default_eps(D) if eps is None else eps)
    blocks = [(et, rows)] + [(k, v.cpu().numpy()) for k, v in mesh.cells.items() if k != et]
    return Mesh(meshio.Mesh(points=points, cells=blocks))


def add_side_sets(mesh):
    """``boundary_part``: every third boundary facet, listed from its cell; ``interface``:
    every fourth interior facet, listed from both of its cells."""
    ent = mesh.entities
    et = mesh.default_element_type
    fc, fl = ent.facet_cells.cpu(), ent.facet_local.cpu()
    bnd = ent.boundary_facets.cpu().tolist()[::3]
    itf = ent.interior_facets.cpu().tolist()[::4]
    pairs_b = [[int(fc[f, 0]), int(fl[f, 0])] for f in bnd]
    pairs_i = [[int(fc[f, s]), int(fl[f, s])] for f in itf for s in (0, 1)]
    mesh.register_side_set("boundary_part", {et: torch.tensor(pairs_b, dtype=torch.long).reshape(-1, 2)})
    mesh.register_side_set("interface", {et: torch.tensor(pairs_i, dtype=torch.long).reshape(-1, 2)})
    return sorted(bnd), sorted(itf)


def cell_volumes(mesh, n=4):
    """Cell measures by my own collapsed rule of the |det J_K| of the geometry map (exact for
    the P2 cells of the fixtures)."""
    geom = Geometry(mesh)
    pts, w = simplex_rule(geom.D, n)
    _, J = geom.map(pts)
    return (torch.linalg.det(J).abs() * w).sum(1)


def value_shape(family, D):
    return (D,) if family in ("N1curl", "RT") else ()


def derivative_name(family):
    return {"Lagrange": "grad", "DG": "grad", "N1curl": "curl", "RT": "div"}.get(family, "grad")


def derivative_shape(family, D):
    der = derivative_name(family)
    if der == "grad":
        return (D,)
    if der == "curl":
        return (3,) if D == 3 else ()
    return ()


_SPACES = {}


def space(name, family, degree):
    """Cached FunctionSpace on the cached fixture ``name`` (callers never change either)."""
    key = (name, family if isinstance(family, str) else id(family), degree)
    if key not in _SPACES:
        _SPACES[key] = api("FunctionSpace")(fixture(name), family=family, degree=degree)
    return _SPACES[key]


#: dyadic unimodular shears (non-symmetric) and shifts: float32-exact coordinates
DYADIC = {
    2: (np.array([[1.0, 0.5], [0.0, 1.0]]), np.array([0.25, -0.5])),
    3: (np.array([[1.0, 0.5, 0.25], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]]), np.array([0.25, -0.5, 0.125])),
}


def empty_mesh(D):
    """A mesh with zero cells (and a few points that no cell uses), as in the MeshEntities tests."""
    if D == 2:
        points, et = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), "triangle"
    else:
        points, et = np.zeros((2, 3)), "tetra"
    return Mesh(meshio.Mesh(points=points, cells=[(et, np.zeros((0, D + 1), dtype=np.int64))]))


#: name -> (builder, (D, mesh order, curved))
BUILDERS = {
    "tri": (lambda: grid_mesh(2, 1, seed=101), (2, 1, False)),
    "tri6c": (lambda: grid_mesh(2, 2, seed=102, curved=True), (2, 2, True)),
    "tri10": (lambda: grid_mesh(2, 3, seed=103), (2, 3, False)),
    "tet": (lambda: grid_mesh(3, 1, seed=201), (3, 1, False)),
    "tet10c": (lambda: grid_mesh(3, 2, seed=202, curved=True), (3, 2, True)),
    "tet20": (lambda: grid_mesh(3, 3, seed=203, n=(1,)), (3, 3, False)),
    "tet35": (lambda: grid_mesh(3, 4, seed=204, n=(1,)), (3, 4, False)),
    "gen-tri": (lambda: from_generator(Mesh.gen_rectangle(chara_length=0.4, element_type="tri"), seed=301),
                (2, 1, False)),
    "gen-tri6c": (lambda: from_generator(Mesh.gen_circle(chara_length=0.6, order=2), seed=302, curved=True),
                  (2, 2, True)),
    "gen-tet": (lambda: from_generator(Mesh.gen_cube(chara_length=0.6), seed=401), (3, 1, False)),
    "gen-tet10c": (lambda: from_generator(Mesh.gen_cube(chara_length=0.8, order=2), seed=402, curved=True),
                   (3, 2, True)),
    "small-tri": (lambda: grid_mesh(2, 1, seed=501, n=(2, 2)), (2, 1, False)),
    "small-tri6c": (lambda: grid_mesh(2, 2, seed=502, n=(2, 2), curved=True), (2, 2, True)),
    "small-tet": (lambda: grid_mesh(3, 1, seed=601, n=(1,)), (3, 1, False)),
    "small-tet10c": (lambda: grid_mesh(3, 2, seed=602, n=(1,), curved=True), (3, 2, True)),
    "tri-orphan": (lambda: grid_mesh(2, 1, seed=701, n=(3, 2), orphan=True), (2, 1, False)),
    # points exactly representable in float32 (sheared by dyadic, unimodular maps: every cell
    # has |det J_K| = 1, so JxW = w_q exactly, e.g. 1/6 for the order-2 triangle rule)
    "dyadic-tri": (lambda: grid_mesh(2, 1, seed=801, n=(3, 2), affine=DYADIC[2]), (2, 1, False)),
    "dyadic-tet": (lambda: grid_mesh(3, 1, seed=802, n=(1,), affine=DYADIC[3]), (3, 1, False)),
}
STRAIGHT_2D = ["tri", "gen-tri"]
STRAIGHT_3D = ["tet", "gen-tet"]
CURVED_2D = ["tri6c", "gen-tri6c"]
CURVED_3D = ["tet10c", "gen-tet10c"]
MAIN = STRAIGHT_2D + CURVED_2D + STRAIGHT_3D + CURVED_3D

_CACHE = {}


def facts(name):
    return BUILDERS[name][1]


def fresh(name):
    """A new mesh of fixture ``name`` with its side sets (for tests that change the mesh)."""
    mesh = BUILDERS[name][0]()
    add_side_sets(mesh)
    return mesh


def fixture(name):
    """Cached read-only fixture mesh."""
    if name not in _CACHE:
        _CACHE[name] = fresh(name)
    return _CACHE[name]


def is_curved(name):
    return facts(name)[2]


# ======================================================================================
# traces (section 3.4, second half; tests 9b, 11, 12, 14, 17, 18, 20 to 23)
# ======================================================================================
SIDE_INDEX = {"minus": 0, "plus": 1}


def _side(side):
    return SIDE_INDEX[side] if isinstance(side, str) else int(side)


def facet_element(D):
    """The facet element of section 3.4: Line (the segment [0, 1]) in 2-D, Triangle in 3-D."""
    return Line if D == 2 else Triangle


def facet_rule(D, order):
    """(w [Qf], r [Qf, D - 1]): facet_element(D).get_quadrature(order) in float64 -- the rule of
    V.trace(facets, quadrature_order=order), given once in the canonical parameters of a facet."""
    w, r = facet_element(D).get_quadrature(order, DT)
    return w.detach().clone(), r.detach().clone().reshape(-1, D - 1)


def facet_xi(D, codes, r):
    """The matching mesh reference points of section 3.4, one set per facet: codes [F] (the
    facet_embed of one side, never -1) and r [Q, D - 1] give xi [F, Q, D] with
    xi[f, q] = sum_a lambda_a(r_q) v_{loc[a]}, loc = EMBEDS[codes[f]]."""
    codes = torch.as_tensor(codes, dtype=torch.long).cpu().reshape(-1)
    assert bool((codes >= 0).all()), "a side without a cell has no reference points"
    loc = torch.tensor(embeds(D), dtype=torch.long)[codes]
    return torch.einsum("qa,fad->fqd", bary(r.to(DT)), ref_vertices(D)[loc])


def ref_outward_normals(D):
    """[D + 1, D]: the unit outward normal N_out of local facet m (opposite vertex m) of the mesh
    reference cell: (1, ..., 1) / sqrt(D) for m = 0, -e_m for m >= 1."""
    n = torch.zeros(D + 1, D, dtype=DT)
    n[0] = 1.0 / math.sqrt(D)
    for m in range(1, D + 1):
        n[m, m - 1] = -1.0
    return n


def trace_geometry(mesh, facets, order=2, points=None):
    """What tr = V.trace(facets, quadrature_order=order) must hold for its geometry, with the
    points ``points`` (default mesh.points), in float64 on the CPU:

    * x [F, Q, D]: the facet's own curve / surface (from its nodes) at the canonical parameters
      r_q of facet_rule(D, order); N [F, Q, D]: the canonical normal N_c there; tangents: the
      canonical tangents (2-D [t], 3-D [dx/dr1, dx/dr2]);
    * FxW [F, Q] = w_q |N_c| (= w_q sqrt(det(J_f^T J_f)), the columns of J_f being dx/dr);
    * normal [F, Q, D] = s N_c / |N_c|, s the sign that points out of the minus cell, read from
      my own J_K^{-T} N_out of its local facet at its matching points; orientation [F] = s =
      sign(normal . N_c) (one value per facet: the sign is checked to be constant); interior
      [F] = facet_cells[:, 1] >= 0;
    * for the self-tests: x_cell = F_K(xi_q) of the minus cell and out_dir = J_K^{-T} N_out."""
    ent = mesh.entities
    D = ent.dim
    facets = torch.as_tensor(facets, dtype=torch.long).cpu().reshape(-1)
    w, r = facet_rule(D, order)
    x, tangents, N = facet_frames(mesh, facets, r, points)
    size = N.norm(dim=-1)
    fc = ent.facet_cells.cpu()[facets]
    m = ent.facet_local.cpu()[facets, 0]
    geom = Geometry(mesh, points=points)
    x_cell, J = geom.map(facet_xi(D, ent.facet_embed.cpu()[facets, 0], r), fc[:, 0])
    out_dir = torch.einsum("fqji,fj->fqi", torch.linalg.inv(J), ref_outward_normals(D)[m])
    s = torch.sign((out_dir * N).sum(-1))
    assert bool((s != 0).all()) and bool((s == s[:, :1]).all()), "the outward side is not defined"
    return dict(facets=facets, interior=fc[:, 1] >= 0, x=x, N=N, tangents=tangents, FxW=w * size,
                normal=s[..., None] * N / size[..., None], orientation=s[:, 0].clone(),
                x_cell=x_cell, out_dir=out_dir, w=w, r=r)


def trace_basis(mesh, family, degree, facets, side, order=2, points=None, custom=None):
    """What tr.basis(side) must give, as ({key: [F, Q, nb, ...]}, cells [F]): the mapped basis
    (section 3.2) of the cell on ``side`` ("minus" / "plus") of every facet at its matching
    points (facet_xi of that side's facet_embed), with my own geometry of ``points``; family as
    in reference_tabulate (any other name: the sorted-frame ``custom`` family)."""
    ent = mesh.entities
    D = ent.dim
    s = _side(side)
    facets = torch.as_tensor(facets, dtype=torch.long).cpu().reshape(-1)
    cells = ent.facet_cells.cpu()[facets, s]
    assert bool((cells >= 0).all()), "a boundary facet has no %s side" % side
    _, r = facet_rule(D, order)
    xi = facet_xi(D, ent.facet_embed.cpu()[facets, s], r)
    return reference_tabulate(mesh, family, degree, xi, cells, custom=custom, points=points), cells


def side_tables(mesh, tabulate, facets, side, r, keys=("value",)):
    """{key: [F, Q, nb, ...]}: ``tabulate(xi, cells)`` (V.tabulate, or reference_tabulate) of the
    cell on ``side`` of every given facet at its matching points (facet_xi of its facet_embed),
    grouped by embedding code because V.tabulate takes reference points shared by its cells."""
    ent = mesh.entities
    D = ent.dim
    s = _side(side)
    facets = torch.as_tensor(facets, dtype=torch.long).cpu().reshape(-1)
    codes = ent.facet_embed.cpu()[facets, s]
    cells = ent.facet_cells.cpu()[facets, s]
    assert len(facets) > 0 and bool((cells >= 0).all())
    out = {}
    filled = torch.zeros(len(facets), dtype=torch.long)
    for code in torch.unique(codes).tolist():
        pos = torch.nonzero(codes == code).reshape(-1)
        tab = tabulate(embed_points(D, code, r), cells[pos])
        for key in keys:
            t = tab[key].detach().cpu()
            if key not in out:
                out[key] = torch.zeros((len(facets),) + tuple(t.shape[1:]), dtype=t.dtype)
            out[key][pos] = t
        filled[pos] += 1
    assert bool((filled == 1).all()), "every facet must be visited once"
    return out


def cell_facet_signs(ent):
    """(cell_facets [E, D + 1], sign [E, D + 1]): +1 where the cell is the minus side of the
    facet (tr.normal points out of it), -1 where it is the plus side (tr.normal points in)."""
    cf = ent.cell_facets.cpu()
    minus = ent.facet_cells.cpu()[cf, 0]
    own = torch.arange(cf.shape[0])[:, None]
    return cf, torch.where(minus == own, torch.ones((), dtype=DT), -torch.ones((), dtype=DT))


def facet_measures(mesh, n=12, points=None):
    """The measure of every facet, int |N_c| dr over its canonical parameter domain, by my own
    n-point Gauss (2-D) / collapsed (3-D) rule: exact on straight facets, converged on the curved
    facets of the fixtures (test_reference_facet_measures)."""
    D = mesh.entities.dim
    if D == 2:
        r, w = gauss_01(n)
        r = r[:, None]
    else:
        r, w = triangle_rule(n)
    _, _, N = facet_frames(mesh, torch.arange(mesh.entities.n_facet), r, points)
    return (N.norm(dim=-1) * w).sum(-1)


class CellPolynomials:
    """Independent random polynomials of total degree ``degree``, one per cell, so that the field
    they define jumps across every facet. __call__(cells [C], y [C, P, D]) returns the values
    [C, P] and gradients [C, P, D] of each listed cell's polynomial at its points y."""

    def __init__(self, D, degree, n_cell, seed):
        self.D = D
        self.exps = exponents(D, degree)
        gen = torch.Generator().manual_seed(seed)
        self.c = torch.randn(n_cell, len(self.exps), generator=gen, dtype=DT)

    def __call__(self, cells, y):
        cells = torch.as_tensor(cells, dtype=torch.long).cpu().reshape(-1)
        C, P, M = y.shape[0], y.shape[1], len(self.exps)
        v, g = monomials(y.reshape(-1, self.D).to(DT), self.exps)
        c = self.c[cells]
        return (torch.einsum("cpm,cm->cp", v.reshape(C, P, M), c),
                torch.einsum("cpmd,cm->cpd", g.reshape(C, P, M, self.D), c))


def dg_dofs(mesh, degree, polys, cell_dofs, n_dofs, reference=False):
    """DG DOFs set cell by cell through the nodal property of section 3.3: u[cell_dofs[K, i]] =
    p_K(F_K(node_i)), node_i the rows of lagrange_nodes(D, degree) (physical polynomials, exact
    on straight cells); with ``reference``, u[cell_dofs[K, i]] = p_K(node_i) (polynomials of the
    mesh reference coordinates, exact on curved cells too)."""
    D = mesh.entities.dim
    E = mesh.entities.n_cell
    nodes = lagrange_nodes(D, degree)
    y = nodes[None].expand(E, -1, -1) if reference else Geometry(mesh).map(nodes)[0]
    values, _ = polys(torch.arange(E), y)
    u = torch.zeros(n_dofs, dtype=DT)
    u[torch.as_tensor(cell_dofs).cpu().reshape(-1)] = values.reshape(-1)
    return u


def shuffled(ids, seed, repeats=2):
    """The ids in a random order, ``repeats`` of them listed a second time, so that positions in
    a trace differ from global facet ids and repeated facets occur."""
    ids = torch.as_tensor(ids, dtype=torch.long).cpu().reshape(-1)
    gen = torch.Generator().manual_seed(seed)
    out = ids[torch.randperm(len(ids), generator=gen)]
    if repeats and len(ids):
        out = torch.cat([out, out[torch.randint(len(ids), (repeats,), generator=gen)]])
        out = out[torch.randperm(len(out), generator=gen)]
    return out


class FacetRuleFamily:
    """Lowest-order RT (any D) or 2-D N1curl registered by the test through the protocol of
    section 3.3 (passed to FunctionSpace as an object): the shipped basis of section 3.3, with
    its facet functional -- the flux int g . N_c dr (RT), the circulation int g . t dr (N1curl in
    2-D, where the edges are the facets) -- evaluated by the trace's own rule facet_rule(D,
    order). V.interpolate and V.trace(..., quadrature_order=order) then integrate with the same
    points and weights, and test 9b holds to round-off for any field."""

    frame = "sorted"
    value_shape = ("D",)

    def __init__(self, kind, D, order):
        assert kind in ("RT", "N1curl") and (kind == "RT" or D == 2)
        self.kind, self.D, self.order = kind, D, order
        self.name = "verifier-%s-facet-rule-%dd-order-%d" % (kind, D, order)
        self.mapping = "contravariant" if kind == "RT" else "covariant"
        self.derivative = "div" if kind == "RT" else "curl"

    def supports(self, cell, degree):
        return cell is cell_class(self.D) and degree == 1

    def dofs_per_entity(self, cell, degree):
        if self.kind == "RT":
            return tuple([0] * (self.D - 1) + [1, 0])
        return (0, 1, 0)

    def tabulate(self, cell, degree, points):
        pts = torch.as_tensor(points).detach().to(device="cpu", dtype=DT)
        if self.kind == "RT":
            v, d = rt_ref(self.D, pts)
            return {"value": v, "div": d}
        v, c = whitney_ref(self.D, pts)
        return {"value": v, "curl": c}

    def dual(self, cell, degree):
        w, r = facet_rule(self.D, self.order)
        out = [None] * (self.D + 1)
        if self.kind == "RT":
            out[self.D - 1] = (r, w[None, :])
        else:
            out[1] = (r, w[None, :, None])
        return out


_TRACE_PROBE = {}


def trace_available():
    """Whether V.trace is implemented, probed once on a small mesh outside inference mode: False
    when it raises NotImplementedError for every probe family (the feature is not implemented
    yet); any other exception propagates (the test that needs the trace then errors)."""
    if "available" not in _TRACE_PROBE:
        with torch.inference_mode(False):
            facets = fixture("small-tri").entities.interior_facets.cpu()[:2]
            available = False
            for family, degree in (("N1curl", 1), ("Lagrange", 1), ("DG", 0)):
                try:
                    space("small-tri", family, degree).trace(facets)
                except NotImplementedError:
                    continue
                available = True
                break
        _TRACE_PROBE["available"] = available
    return _TRACE_PROBE["available"]


def require_trace():
    """Skip the calling test while V.trace raises NotImplementedError (feature not implemented yet)."""
    if not trace_available():
        pytest.skip("feature not implemented yet: V.trace raises NotImplementedError")


def get_trace(V, facets, **kwargs):
    """V.trace(facets, **kwargs), the calling test skipped while the feature is not implemented
    (require_trace). Once the probe succeeded every exception, NotImplementedError included,
    belongs to the test."""
    require_trace()
    return V.trace(facets, **kwargs)


# ======================================================================================
# unit 2: the assembler over function spaces (assembler design, draft 3)
# ======================================================================================
def _find_assembler():
    """(SpaceAssembler, None), or (None, None) while the feature does not exist, or (None, error).

    Section 4 of the assembler design puts the feature in ``tensormesh/space/assembler.py``. An
    ImportError of ``from tensormesh.space import SpaceAssembler`` while that file does not exist
    means "not implemented yet"; with the file present it is the feature's failure, kept to fail
    every test that asks for the feature. Any other exception propagates (collection error)."""
    try:
        from tensormesh.space import SpaceAssembler
    except ImportError as error:
        here = os.path.dirname(getattr(tm_space, "__file__", None) or "")
        if tm_space is not None and os.path.exists(os.path.join(here, "assembler.py")):
            return None, error
        return None, None
    return SpaceAssembler, None


_SPACE_ASSEMBLER, _ASSEMBLER_ERROR = _find_assembler()
HAVE_ASSEMBLER = _SPACE_ASSEMBLER is not None or _ASSEMBLER_ERROR is not None
needs_assembler = pytest.mark.skipif(
    not HAVE_ASSEMBLER,
    reason="feature not implemented yet: `from tensormesh.space import SpaceAssembler` raises ImportError")


def feature(name="SpaceAssembler"):
    """``SpaceAssembler``, ``SpaceField`` or ``SpaceLayout`` from tensormesh.space (section 2). A
    missing export next to an existing SpaceAssembler, or an assembler module that does not import,
    fails the test; it never skips."""
    if _ASSEMBLER_ERROR is not None:
        pytest.fail("tensormesh/space/assembler.py exists, but SpaceAssembler cannot be imported: %r"
                    % (_ASSEMBLER_ERROR,))
    return api(name)


def form_class(fields, forward=None, forward_vector=None, name="Form", **attributes):
    """A subclass of SpaceAssembler with the class attribute ``fields`` (section 2.1) and the given
    integrands, plain functions whose first parameter is ``self``; ``attributes`` become class
    attributes (``complex_basis``, ``__post_init__``, ...)."""
    namespace = dict(attributes)
    namespace["fields"] = list(fields)
    if forward is not None:
        namespace["forward"] = forward
    if forward_vector is not None:
        namespace["forward_vector"] = forward_vector
    return type(name, (feature("SpaceAssembler"),), namespace)


def sfield(trial, test, components=None):
    """SpaceField(trial, test[, components]) (section 2.1)."""
    F = feature("SpaceField")
    return F(trial, test) if components is None else F(trial, test, components=components)


# --------------------------------------------------------------------------------------
# quadrature rules and my own per-cell tables
# --------------------------------------------------------------------------------------
def own_rule(D, n):
    """(xi [Q, D], w [Q]): my collapsed Gauss rule, exact through total degree 2n - 2 on the
    triangle and 2n - 3 on the tetrahedron (test_reference_quadrature_is_exact)."""
    return simplex_rule(D, n)


def own_rule_for(D, degree):
    """My collapsed rule exact for polynomials of total ``degree`` (at least 2 points per axis)."""
    n = max(2, math.ceil((degree + (2 if D == 2 else 3)) / 2))
    return own_rule(D, n)


def library_rule(D, order):
    """(xi, w) of Element.get_quadrature(order) in float64: the rule of V.evaluator(order) (3.4 of
    the foundation design), hence of an assembler of that quadrature order."""
    w, xi = cell_class(D).get_quadrature(order, DT)
    return xi.detach().clone(), w.detach().clone()


def positive_default(D, q, facet=False):
    """The smallest order >= q whose library rule on the cell of dimension D (on its facet with
    ``facet=True``) has only positive weights: the default quadrature orders are those of
    ``q = max(2, 2 k)`` (evaluators, traces) and ``q = max(1, 2 max k)`` (assemblers, WavePort)."""
    element = facet_element(D) if facet else cell_class(D)
    order = q
    while not bool((element.get_quadrature(order, DT)[0] > 0).all()):
        order += 1
    return order


def default_order(D, degree, facet=False):
    """The default quadrature order of V.evaluator() (V.trace(facets) with ``facet=True``) for a
    space of ``degree`` on cells of dimension D."""
    return positive_default(D, max(2, 2 * degree), facet)


def tables(mesh, family, degree, rule, points=None, custom=None):
    """My own tables of a space at the points xi of ``rule = (xi, w)`` in every cell, float64 on the
    CPU, with the geometry of ``points`` (default mesh.points): x [E, Q, D], JxW [E, Q] =
    w_q |det J_K|, value [E, Q, nb, *value_shape] and der [E, Q, nb, *derivative_shape], the mapped
    reference bases of section 3.2 (reference_tabulate; Whitney / RT / nodal Lagrange / DG)."""
    xi, w = rule
    geom = Geometry(mesh, points=points)
    x, J = geom.map(xi)
    tab = reference_tabulate(mesh, family, degree, xi, custom=custom, points=points)
    return dict(x=x, JxW=w.to(DT) * torch.linalg.det(J).abs(), value=tab["value"],
                der=tab[derivative_name(family)])


def point_data_tables(mesh, values, rule, points=None):
    """Point data [n_points, *S] interpolated with the geometry basis (the nodal Lagrange basis of
    the mesh order, at the mesh nodes; section 2.2) at the points of ``rule``, with my own geometry:
    value [E, Q, *S] and its physical gradient [E, Q, *S, D]."""
    et = mesh.default_element_type
    t = tables(mesh, "Lagrange", element_type2order[et], rule, points=points)
    nodal = torch.as_tensor(values).detach().cpu()[mesh.cells[et].cpu().long()]      # [E, nb, *S]
    dtype = torch.promote_types(nodal.dtype, DT)
    nodal = nodal.to(dtype)
    value = torch.einsum("eqn,en...->eq...", t["value"].to(dtype), nodal)
    grad = torch.einsum("eqnd,en...->eq...d", t["der"].to(dtype), nodal)
    return value, grad


def field_tables(table, u, cell_dofs):
    """The field sum_i u[cell_dofs[e, i]] table[e, q, i, ...] at the points of a table [E, Q, nb, ...]."""
    u = torch.as_tensor(u).detach().cpu()
    coeff = u[torch.as_tensor(cell_dofs).cpu().long()]                                 # [E, nb]
    dtype = torch.promote_types(table.dtype, coeff.dtype)
    return torch.einsum("eqn...,en->eq...", table.to(dtype), coeff.to(dtype))


# --------------------------------------------------------------------------------------
# the dense reference assembler
# --------------------------------------------------------------------------------------
def lift(cell_dofs, components):
    """[E, nb * c]: the global DOFs of a field with c components, node-major (section 2.1:
    dof = scalar_dof * c + k), local position i * c + k."""
    cd = torch.as_tensor(cell_dofs).detach().cpu().long()
    if components == 1:
        return cd
    k = torch.arange(components)
    return (cd[:, :, None] * components + k).reshape(cd.shape[0], cd.shape[1] * components)


def flatten_local(local):
    """[E, nb_r, nb_c, c_r, c_c] -> [E, nb_r * c_r, nb_c * c_c], local position (i, a) -> i * c_r + a."""
    E, nr, nc, cr, cc = local.shape
    return local.permute(0, 1, 3, 2, 4).reshape(E, nr * cr, nc * cc)


def place(local, row_dofs, col_dofs, shape):
    """Dense [shape] matrix: the sum over cells of local[e, i, j] at (row_dofs[e, i], col_dofs[e, j])
    (rows: test DOFs, columns: trial DOFs). ``local`` may be complex."""
    local = torch.as_tensor(local).detach().cpu()
    E, nr, nc = local.shape
    rows = torch.as_tensor(row_dofs).cpu().long()[:, :, None].expand(E, nr, nc).reshape(-1)
    cols = torch.as_tensor(col_dofs).cpu().long()[:, None, :].expand(E, nr, nc).reshape(-1)
    A = torch.zeros(shape, dtype=local.dtype)
    A.index_put_((rows, cols), local.reshape(-1), accumulate=True)
    return A


def place_vector(local, dofs, n):
    """Dense [n] vector: the sum over cells of local[e, i] at dofs[e, i]."""
    local = torch.as_tensor(local).detach().cpu()
    v = torch.zeros(n, dtype=local.dtype)
    v.index_put_((torch.as_tensor(dofs).cpu().long().reshape(-1),), local.reshape(-1), accumulate=True)
    return v


def dense(K):
    """Dense CPU copy of a SparseMatrix from its (row, col, value) triplets, repeated entries summed."""
    values = K.values.detach().cpu()
    A = torch.zeros(tuple(K.shape), dtype=values.dtype)
    A.index_put_((K.row_indices.detach().cpu().long(), K.col_indices.detach().cpu().long()), values,
                 accumulate=True)
    return A


def field_offsets(order, sizes):
    """{name: offset}: fields laid out one after the other in ``order`` (section 2.4)."""
    out, total = {}, 0
    for name in order:
        out[name] = total
        total += sizes[name]
    return out


def block_matrix(order, sizes, blocks):
    """Dense [N, N] block matrix with the fields in ``order``, each one contiguous block of
    sizes[name] DOFs; blocks[(test, trial)] is the dense [sizes[test], sizes[trial]] block (missing
    blocks are zero)."""
    off = field_offsets(order, sizes)
    N = sum(sizes[n] for n in order)
    dtype = DT
    for b in blocks.values():
        dtype = torch.promote_types(dtype, b.dtype)
    A = torch.zeros(N, N, dtype=dtype)
    for (test, trial), b in blocks.items():
        A[off[test]:off[test] + sizes[test], off[trial]:off[trial] + sizes[trial]] = b
    return A


def block_vector(order, sizes, segments):
    """Dense [N] vector with the segments[name] (missing: zero) in ``order``."""
    off = field_offsets(order, sizes)
    dtype = DT
    for s in segments.values():
        dtype = torch.promote_types(dtype, s.dtype)
    v = torch.zeros(sum(sizes[n] for n in order), dtype=dtype)
    for name, s in segments.items():
        v[off[name]:off[name] + sizes[name]] = s
    return v


def asymmetry(A):
    """||A - A^T|| / ||A|| of a dense square matrix (the controls of the orientation tests, test 21)."""
    A = torch.as_tensor(A)
    return float((A - A.transpose(0, 1)).abs().max() / A.abs().max())


def error_norm(mesh, family, degree, cell_dofs, u, exact, rule, key="value", points=None):
    """sqrt(int |u_h - exact|^2) over the mesh with my own tables at ``rule``: u_h the field of the
    DOF vector u (table ``key``: "value" or "der"), exact(x [N, D]) -> [N, *shape]."""
    t = tables(mesh, family, degree, rule, points=points)
    uh = field_tables(t[key], u, cell_dofs)                              # [E, Q, *shape]
    x = t["x"]
    ex = exact(x.reshape(-1, x.shape[-1])).reshape(uh.shape)
    diff = (uh - ex).abs() ** 2
    while diff.dim() > 2:
        diff = diff.sum(-1)
    return float(torch.sqrt((diff * t["JxW"]).sum()))


def rate(e_coarse, e_fine, factor=2.0):
    """Observed order of convergence between two meshes whose sizes differ by ``factor``."""
    return math.log(e_coarse / e_fine) / math.log(factor)


# --------------------------------------------------------------------------------------
# meshes of the unit square / cube for convergence and eigenvalues
# --------------------------------------------------------------------------------------
_ROT2 = np.array([[math.cos(0.55), -math.sin(0.55)], [math.sin(0.55), math.cos(0.55)]])
UNIT_MAPS = {
    # x = A s + b for s in the unit square / cube: "rotated" keeps the shape, "sheared" does not
    ("rotated", 2): (_ROT2, np.array([-0.4, 0.3])),
    ("rotated", 3): (_rotation((1.0, 2.0, 2.0), 0.7), np.array([0.2, -0.3, 0.1])),
    ("sheared", 2): (_ROT2 @ np.array([[1.0, 0.45], [0.0, 1.0]]), np.array([-0.4, 0.3])),
    ("sheared", 3): (_rotation((1.0, 2.0, 2.0), 0.7) @ np.array([[1.0, 0.35, 0.2], [0.0, 1.0, 0.3],
                                                                  [0.0, 0.0, 1.0]]), np.array([0.2, -0.3, 0.1])),
}


def warp(points, amplitude=0.08):
    """x_i + amplitude sin(2 x_{i+1} + 0.3 i): a smooth diffeomorphism close to the identity (its
    Jacobian is I + O(2 amplitude)). Applied to every node of a P2 mesh it curves the cells and the
    boundary while the family stays asymptotically affine (|D^2 F_K| = O(h^2)) -- unlike independent
    random displacements of the mid-edge nodes, whose size relative to h does not shrink, so that
    convergence studies on such meshes stall (observed: L2 rate 0.42 for lowest-order N1curl)."""
    p = torch.as_tensor(points, dtype=DT)
    D = p.shape[1]
    return torch.stack([p[:, i] + amplitude * torch.sin(2.0 * p[:, (i + 1) % D] + 0.3 * i) for i in range(D)], 1)


def unit_grid(D, k, seed, kind="sheared", order=1, curved=False):
    """The unit square (k x k squares, two triangles each) or cube (k^3 cubes, six Kuhn tetrahedra
    each) mapped by x = A s + b (UNIT_MAPS[kind, D]); cells shuffled, local vertex orders covering
    every permutation, point ids scattered (grid_mesh); ``curved=True``: P2 with randomly displaced
    mid-edge nodes; ``curved="warp"``: P2 with every node moved by ``warp`` (smoothly curved)."""
    A, b = UNIT_MAPS[kind, D]
    n = (k, k) if D == 2 else (k,)
    if curved == "warp":
        assert order == 2
        mesh = grid_mesh(D, 2, seed, n=n, affine=(A / k, b))
        blocks = [(key, value.cpu().numpy()) for key, value in mesh.cells.items()]
        return Mesh(meshio.Mesh(points=warp(mesh.points).numpy(), cells=blocks))
    return grid_mesh(D, order, seed, n=n, curved=curved, affine=(A / k, b))


def interior_vertex_count(mesh):
    """Number of corner vertices outside the closure of the boundary facets."""
    ent = mesh.entities
    verts, _, _ = closure(ent, ent.boundary_facets)
    return ent.n_vertex - len(verts)


def cavity_eigenvalues(D, count):
    """The first ``count`` Maxwell eigenvalues of the unit square / cube with perfectly conducting
    walls, in units of pi^2, with multiplicity (validation catalog G-1, G-2): m^2 + n^2 for
    (m, n) != 0 in 2-D; m^2 + n^2 + l^2 with at least two non-zero indices in 3-D, twice when all
    three are non-zero."""
    values = []
    for idx in itertools.product(range(7), repeat=D):
        nz = sum(1 for v in idx if v)
        level = sum(v * v for v in idx)
        if D == 2 and nz >= 1:
            values.append(level)
        elif D == 3 and nz >= 2:
            values += [level] * (2 if nz == 3 else 1)
    return sorted(values)[:count]


# --------------------------------------------------------------------------------------
# manufactured solutions (tests 4 and 6)
# --------------------------------------------------------------------------------------
class MaxwellSolution:
    """curl curl E + E = f with E = (sin pi y, sin pi x) in 2-D and (sin pi y, sin pi z, sin pi x)
    in 3-D (validation catalog M-1, kappa = pi): curl curl E = pi^2 E, so f = (1 + pi^2) E; the
    2-D curl is the scalar pi cos pi x - pi cos pi y, the 3-D one -pi (cos pi z, cos pi x, cos pi y)."""

    def __init__(self, D):
        self.D = D

    def E(self, x):
        p = math.pi
        if self.D == 2:
            return torch.stack([torch.sin(p * x[:, 1]), torch.sin(p * x[:, 0])], -1)
        return torch.stack([torch.sin(p * x[:, 1]), torch.sin(p * x[:, 2]), torch.sin(p * x[:, 0])], -1)

    def curl(self, x):
        p = math.pi
        if self.D == 2:
            return p * torch.cos(p * x[:, 0]) - p * torch.cos(p * x[:, 1])
        return -p * torch.stack([torch.cos(p * x[:, 2]), torch.cos(p * x[:, 0]), torch.cos(p * x[:, 1])], -1)

    def f(self, x):
        return (1 + math.pi ** 2) * self.E(x)


class MixedPoissonSolution:
    """u = -grad p, div u = f on the image x = A s + b of the unit square / cube, with
    p = prod_i sin(pi s_i), which vanishes on the boundary (the natural condition of the mixed form,
    no boundary term): grad_x p = A^{-T} grad_s p and f = -lap_x p = -sum_ij G_ij d2p/ds_i ds_j,
    G = A^{-1} A^{-T}."""

    def __init__(self, D, kind="sheared"):
        A, b = UNIT_MAPS[kind, D]
        self.D = D
        self.Ainv = torch.tensor(np.linalg.inv(A), dtype=DT)
        self.b = torch.tensor(b, dtype=DT)
        self.G = self.Ainv @ self.Ainv.T

    def _s(self, x):
        return (x.to(DT) - self.b) @ self.Ainv.T

    def p(self, x):
        return torch.sin(math.pi * self._s(x)).prod(-1)

    def _grad_s(self, s):
        S, C = torch.sin(math.pi * s), torch.cos(math.pi * s)
        cols = []
        for i in range(self.D):
            term = math.pi * C[:, i]
            for k in range(self.D):
                if k != i:
                    term = term * S[:, k]
            cols.append(term)
        return torch.stack(cols, -1)

    def u(self, x):
        return -self._grad_s(self._s(x)) @ self.Ainv

    def f(self, x):
        s = self._s(x)
        S, C = torch.sin(math.pi * s), torch.cos(math.pi * s)
        lap = torch.zeros(s.shape[0], dtype=DT)
        for i in range(self.D):
            for j in range(self.D):
                if i == j:
                    h = -math.pi ** 2 * S.prod(-1)
                else:
                    h = math.pi ** 2 * C[:, i] * C[:, j]
                    for k in range(self.D):
                        if k not in (i, j):
                            h = h * S[:, k]
                lap = lap + self.G[i, j] * h
        return -lap


# ======================================================================================
# unit 3: the assembler of boundary-facet forms (facet-forms design, draft 3)
# ======================================================================================
def _find_facet_assembler():
    """(SpaceFacetAssembler, None), or (None, None) while the feature does not exist, or (None, error).

    Section 4 of the facet design puts the feature in ``tensormesh/space/facet_assembler.py``. An
    ImportError of ``from tensormesh.space import SpaceFacetAssembler`` while that file does not exist
    means "not implemented yet"; with the file present it is the feature's failure, kept to fail every
    test that asks for the feature. Any other exception propagates (collection error)."""
    try:
        from tensormesh.space import SpaceFacetAssembler
    except ImportError as error:
        here = os.path.dirname(getattr(tm_space, "__file__", None) or "")
        if tm_space is not None and os.path.exists(os.path.join(here, "facet_assembler.py")):
            return None, error
        return None, None
    return SpaceFacetAssembler, None


_FACET_ASSEMBLER, _FACET_ERROR = _find_facet_assembler()
HAVE_FACET = _FACET_ASSEMBLER is not None or _FACET_ERROR is not None
needs_facet = pytest.mark.skipif(
    not HAVE_FACET,
    reason="feature not implemented yet: `from tensormesh.space import SpaceFacetAssembler` raises ImportError")


def facet_feature():
    """``SpaceFacetAssembler`` from tensormesh.space (section 2 of the facet design). A facet assembler
    module that exists but does not import fails the test; it never skips."""
    if _FACET_ERROR is not None:
        pytest.fail("tensormesh/space/facet_assembler.py exists, but SpaceFacetAssembler cannot be imported: %r"
                    % (_FACET_ERROR,))
    return api("SpaceFacetAssembler")


def facet_form_class(fields, forward=None, forward_vector=None, name="FacetForm", **attributes):
    """A subclass of SpaceFacetAssembler with the class attribute ``fields`` and the given integrands
    (plain functions whose first parameter is ``self``); ``attributes`` become class attributes."""
    namespace = dict(attributes)
    namespace["fields"] = list(fields)
    if forward is not None:
        namespace["forward"] = forward
    if forward_vector is not None:
        namespace["forward_vector"] = forward_vector
    return type(name, (facet_feature(),), namespace)


# --------------------------------------------------------------------------------------
# facet rules: the library's (the points a facet assembler of a given order must use) and my own
# --------------------------------------------------------------------------------------
def library_facet_rule(D, order):
    """(r [Q, D - 1], w [Q]): the points and weights of Line / Triangle .get_quadrature(order) in the
    facet's canonical parameters (facet_rule), i.e. the rule of a facet assembler of that order."""
    w, r = facet_rule(D, order)
    return r, w


def own_facet_rule(D, degree):
    """(r [Q, D - 1], w [Q]): my own rule on the reference facet, exact for polynomials of total
    ``degree``: n-point Gauss-Legendre on [0, 1] (exact through 2n - 1) in 2-D, the collapsed rule on
    the reference triangle (exact through 2n - 2) in 3-D; weights sum to 1 and 1/2."""
    if D == 2:
        r, w = gauss_01(max(1, math.ceil((degree + 1) / 2)))
        return r[:, None].contiguous(), w
    return triangle_rule(max(2, math.ceil((degree + 2) / 2)))


# --------------------------------------------------------------------------------------
# my own facet geometry and tables of the cell behind a facet
# --------------------------------------------------------------------------------------
def facet_geometry(mesh, facets, rule, points=None):
    """What a facet assembler must use on the given facets (boundary facets: the cell behind is the
    minus side) for the rule ``rule = (r [Q, D - 1], w [Q])`` in the facets' canonical parameters, with
    my own geometry of ``points`` (default mesh.points), float64 on the CPU:

    * cells [F]: the cell behind each facet (facet_cells[:, 0]); xi [F, Q, D]: its matching mesh
      reference points (facet_xi of facet_embed[:, 0], section 3.4 of the foundation design);
      x [F, Q, D] = F_K(xi) and J [F, Q, D, D] = DF_K(xi) from my own geometry map;
    * N [F, Q, D]: the canonical normal from the facet's own nodes at r_q (the curved edge / face);
      FxW [F, Q] = w_q |N_c| (the surface measure of the curved facet);
    * normal [F, Q, D] = N_c / |N_c| oriented out of the cell behind the facet (the sign read from my
      own J_K^{-T} N_out of its local facet), i.e. outward on the boundary, at every point."""
    ent = mesh.entities
    D = ent.dim
    facets = torch.as_tensor(facets, dtype=torch.long).cpu().reshape(-1)
    r, w = rule
    r = torch.as_tensor(r, dtype=DT).reshape(-1, D - 1)
    w = torch.as_tensor(w, dtype=DT).reshape(-1)
    F, Q = len(facets), len(w)
    cells = ent.facet_cells.cpu()[facets, 0]
    m = ent.facet_local.cpu()[facets, 0]
    assert bool((cells >= 0).all())
    xi = facet_xi(D, ent.facet_embed.cpu()[facets, 0], r)
    if F == 0:
        z = torch.zeros(0, Q, D, dtype=DT)
        return dict(facets=facets, cells=cells, xi=z, x=z, J=torch.zeros(0, Q, D, D, dtype=DT), N=z,
                    FxW=torch.zeros(0, Q, dtype=DT), normal=z, r=r, w=w)
    x, J = Geometry(mesh, points=points).map(xi, cells)
    _, _, N = facet_frames(mesh, facets, r, points)
    size = N.norm(dim=-1)
    out_dir = torch.einsum("fqji,fj->fqi", torch.linalg.inv(J), ref_outward_normals(D)[m])
    s = torch.sign((out_dir * N).sum(-1))
    assert bool((s != 0).all()), "the outward side is not defined"
    return dict(facets=facets, cells=cells, xi=xi, x=x, J=J, N=N, FxW=w * size,
                normal=s[..., None] * N / size[..., None], r=r, w=w)


def facet_space_tables(mesh, family, degree, facets, rule, points=None, custom=None, geometry=None):
    """facet_geometry plus my own mapped basis (section 3.2 of the foundation design) of the cell behind
    each facet at its matching points: value [F, Q, nb, *value_shape], der [F, Q, nb, *derivative_shape]
    (reference_tabulate: Whitney / RT in the sorted frame, nodal Lagrange / DG in the mesh frame)."""
    geo = facet_geometry(mesh, facets, rule, points) if geometry is None else geometry
    tab = reference_tabulate(mesh, family, degree, geo["xi"], geo["cells"], custom=custom, points=points)
    out = dict(geo)
    out["value"], out["der"] = tab["value"], tab[derivative_name(family)]
    return out


def facet_point_data(mesh, values, facets, rule, points=None):
    """Point data [n_points, *S] at the facet points (section 2.2 of the facet design): interpolated
    with the geometry basis (nodal Lagrange of the mesh order at the mesh nodes) of the cell behind each
    facet, value [F, Q, *S]; its gradient with that cell's mesh-frame Jacobian, [F, Q, *S, D]."""
    et = mesh.default_element_type
    t = facet_space_tables(mesh, "Lagrange", element_type2order[et], facets, rule, points=points)
    nodal = torch.as_tensor(values).detach().cpu()[mesh.cells[et].cpu().long()[t["cells"]]]     # [F, nb, *S]
    dtype = torch.promote_types(nodal.dtype, DT)
    nodal = nodal.to(dtype)
    value = torch.einsum("fqn,fn...->fq...", t["value"].to(dtype), nodal)
    grad = torch.einsum("fqnd,fn...->fq...d", t["der"].to(dtype), nodal)
    return value, grad


def facet_field(table, u, cell_dofs, cells):
    """The field sum_i u[cell_dofs[K, i]] table[f, q, i, ...] of the cell K = cells[f] behind each facet
    from a table [F, Q, nb, ...]. With components, u [n, c]: [F, Q, c] from a value table [F, Q, nb],
    [F, Q, c, D] (component, then direction) from a gradient table [F, Q, nb, D]."""
    u = torch.as_tensor(u).detach().cpu()
    coeff = u[torch.as_tensor(cell_dofs).cpu().long()[torch.as_tensor(cells).cpu().long()]]
    dtype = torch.promote_types(table.dtype, coeff.dtype)
    table, coeff = table.to(dtype), coeff.to(dtype)
    if coeff.dim() == 2:
        return torch.einsum("fqn...,fn->fq...", table, coeff)
    if table.dim() == 3:
        return torch.einsum("fqn,fnc->fqc", table, coeff)
    return torch.einsum("fqnd,fnc->fqcd", table, coeff)


def tangential(n, E):
    """The tangential trace of section 1 of the facet design over the last axis: n[0] E[1] - n[1] E[0]
    in 2-D (scalar), n x E in 3-D; n broadcasts against E."""
    n = n.to(torch.promote_types(n.dtype, E.dtype))
    E = E.to(n.dtype)
    if E.shape[-1] == 2:
        return n[..., 0] * E[..., 1] - n[..., 1] * E[..., 0]
    shape = torch.broadcast_shapes(n.shape, E.shape)
    return torch.linalg.cross(n.expand(shape), E.expand(shape))


def facet_place(local, row_dofs, col_dofs, cells, shape):
    """Dense [shape]: the sum over facets of local[f, i, j] at (row_dofs[K, i], col_dofs[K, j]),
    K = cells[f] the cell behind facet f (rows: test DOFs, columns: trial DOFs)."""
    cells = torch.as_tensor(cells).cpu().long()
    return place(local, torch.as_tensor(row_dofs).cpu().long()[cells], torch.as_tensor(col_dofs).cpu().long()[cells],
                 shape)


def facet_place_vector(local, dofs, cells, n):
    """Dense [n]: the sum over facets of local[f, i] at dofs[K, i], K = cells[f]."""
    cells = torch.as_tensor(cells).cpu().long()
    return place_vector(local, torch.as_tensor(dofs).cpu().long()[cells], n)


def facet_and_cell_measures(mesh, facets):
    """(|f|, |K_f|) of the given facets: my own facet measures (curved facets included) and the measure
    of the cell behind each facet (cell_volumes) -- the ingredients of the Nitsche penalty of section 9.6."""
    facets = torch.as_tensor(facets).cpu().long()
    cells = mesh.entities.facet_cells.cpu()[facets, 0]
    return facet_measures(mesh)[facets], cell_volumes(mesh)[cells]


# --------------------------------------------------------------------------------------
# domains with known boundaries: parallelotopes (test 6) and rotated boxes (tests 9, 10)
# --------------------------------------------------------------------------------------
def parallelotope_faces(A, sizes):
    """The faces of the parallelotope {A s : 0 <= s_i <= sizes_i} (in 2-D its edges), as a list of
    (measure, unit outward normal [D], unit tangents [list of [D]]): the face s_i = const is spanned by
    the columns A e_j sizes_j, j != i; measure |A e_j sizes_j| (2-D) or |A e_j sizes_j x A e_k sizes_k|."""
    A = torch.as_tensor(np.asarray(A, dtype=float), dtype=DT)
    D = A.shape[0]
    sizes = torch.as_tensor(sizes, dtype=DT)
    centre = A @ (sizes / 2)
    faces = []
    for i in range(D):
        span = [A[:, j] * sizes[j] for j in range(D) if j != i]
        if D == 2:
            t = span[0]
            measure = t.norm()
            nrm = torch.stack([t[1], -t[0]]) / measure
        else:
            c = torch.linalg.cross(span[0], span[1])
            measure = c.norm()
            nrm = c / measure
        for side in (0.0, 1.0):
            mid = A[:, i] * sizes[i] * side + sum(span) / 2
            outward = nrm if float((mid - centre) @ nrm) > 0 else -nrm
            faces.append((measure, outward, [s / s.norm() for s in span]))
    return faces


def box_grid(D, n, lengths, seed, rotate=True, order=1):
    """The box Y = [0, L_0] x ... x [0, L_{D-1}] as a structured mesh (grid_mesh: cells shuffled, local
    vertex orders covering every permutation, point ids scattered): n = (nx, ny) squares in 2-D, an
    m^3 grid of cubes (n = (m,)) in 3-D, scaled to the lengths, at x = Q y + b with a rotation Q (or the
    identity). Returns (mesh, Q, b), so that y = Q^T (x - b)."""
    lengths = [float(v) for v in lengths]
    if D == 2:
        Q = _ROT2 if rotate else np.eye(2)
        h = np.diag([lengths[0] / n[0], lengths[1] / n[1]])
        b = np.array([-0.4, 0.3])
    else:
        (m,) = n
        Q = _rotation((1.0, 2.0, 2.0), 0.7) if rotate else np.eye(3)
        h = np.diag([v / m for v in lengths])
        b = np.array([0.2, -0.3, 0.1])
    mesh = grid_mesh(D, order, seed, n=tuple(n), affine=(Q @ h, b))
    return mesh, torch.tensor(Q, dtype=DT), torch.tensor(b, dtype=DT)


def facet_centroids(mesh, facets=None):
    """[F, D]: the mean of the corner points of the given facets (all facets by default)."""
    ent = mesh.entities
    f = torch.arange(ent.n_facet) if facets is None else torch.as_tensor(facets).cpu().long()
    pts = mesh.points.detach().cpu().to(DT)
    return pts[ent.facets.cpu()[f]].mean(1)


def boundary_facets_where(mesh, predicate, Q=None, b=None):
    """Ascending ids of the boundary facets whose corner centroid y satisfies predicate(y [F, D]) -> bool
    [F]; y = Q^T (x - b) when a frame (Q, b) is given, else y = x. Never an exact coordinate test: the
    predicates compare with a tolerance."""
    bf = mesh.entities.boundary_facets.cpu()
    c = facet_centroids(mesh, bf)
    if Q is not None:
        c = (c - b) @ Q
    return bf[predicate(c)]


# ======================================================================================
# unit 4: ready-made electromagnetic forms, wave ports, the waveguide example (em-slice design, draft 3)
# ======================================================================================
C0 = 299_792_458.0          # the speed of light in m/s, exactly (constraint 5)


def _find_em():
    """(WavePort, None), or (None, None) while the feature does not exist, or (None, error).

    Section 4 of the em-slice design puts the feature in ``tensormesh/space/forms.py`` and ``ports.py``. An
    ImportError of ``from tensormesh.space import WavePort`` while neither file exists means "not implemented
    yet"; with one of them present it is the feature's failure, kept to fail every test that asks for the
    feature. Any other exception propagates (collection error)."""
    try:
        from tensormesh.space import WavePort
    except ImportError as error:
        here = os.path.dirname(getattr(tm_space, "__file__", None) or "")
        if tm_space is not None and any(os.path.exists(os.path.join(here, f)) for f in ("ports.py", "forms.py")):
            return None, error
        return None, None
    return WavePort, None


_EM_PORT, _EM_ERROR = _find_em()
HAVE_EM = _EM_PORT is not None or _EM_ERROR is not None
needs_em = pytest.mark.skipif(
    not HAVE_EM, reason="feature not implemented yet: `from tensormesh.space import WavePort` raises ImportError "
                        "and there is no tensormesh/space/ports.py")


def em(name):
    """An export of unit 4 from tensormesh.space (section 2: tangential, CurlCurl, VectorMass, TimeHarmonicMaxwell,
    TangentialMass, FacetLoad, WavePort, rectangular_te). A missing export next to an existing ports.py / forms.py,
    or a module that does not import, fails the test; it never skips."""
    if _EM_ERROR is not None:
        pytest.fail("tensormesh/space/ports.py or forms.py exists, but WavePort cannot be imported: %r" % (_EM_ERROR,))
    return api(name)


EXAMPLE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                           "examples", "maxwell")
EXAMPLE_FILE = os.path.join(EXAMPLE_DIR, "waveguide_sparams.py")
HAVE_EXAMPLE = os.path.exists(EXAMPLE_FILE)
needs_example = pytest.mark.skipif(
    not HAVE_EXAMPLE, reason="feature not implemented yet: there is no examples/maxwell/waveguide_sparams.py")
_EXAMPLE = {}


def example():
    """The example module, imported once the way tests/assemble/test_helmholtz_example.py imports its example (its
    directory on sys.path); an import error fails the test, it never skips."""
    if "module" not in _EXAMPLE:
        if EXAMPLE_DIR not in sys.path:
            sys.path.insert(0, EXAMPLE_DIR)
        import waveguide_sparams
        assert os.path.samefile(waveguide_sparams.__file__, EXAMPLE_FILE), \
            "another module named waveguide_sparams was imported: %s" % waveguide_sparams.__file__
        _EXAMPLE["module"] = waveguide_sparams
    return _EXAMPLE["module"]


def tan_point(n, E):
    """The tangential trace inside an integrand (one point): n[0] E[1] - n[1] E[0] (2-D), n x E (3-D)."""
    if E.shape[-1] == 2:
        return n[0] * E[1] - n[1] * E[0]
    return torch.linalg.cross(n, E)


def tangential_components(n, E):
    """n x E written out component by component (3-D: (n1 E2 - n2 E1, n2 E0 - n0 E2, n0 E1 - n1 E0); 2-D: the
    third component n0 E1 - n1 E0), for tensors [..., D] of one shape; my own, without torch.linalg.cross."""
    if E.shape[-1] == 2:
        return n[..., 0] * E[..., 1] - n[..., 1] * E[..., 0]
    return torch.stack([n[..., 1] * E[..., 2] - n[..., 2] * E[..., 1],
                        n[..., 2] * E[..., 0] - n[..., 0] * E[..., 2],
                        n[..., 0] * E[..., 1] - n[..., 1] * E[..., 0]], -1)


# --------------------------------------------------------------------------------------
# the TE_mn profile of a rectangle (section 2.2, item 10.8)
# --------------------------------------------------------------------------------------
def te_profile(m, n, corner, u, v):
    """My own TE_mn profile of the rectangle with one corner at ``corner`` and edge vectors u, v (orthogonal):
    with a = |u|, b = |v|, s = (x - corner) . u^, t = (x - corner) . v^,

        e = (n/b) cos(m pi s/a) sin(n pi t/b) u^ - (m/a) sin(m pi s/a) cos(n pi t/b) v^

    (the sign and scale of section 2.2, normative by item 10.8; re-derived: e is proportional to z^ x grad_t psi
    for the potential psi = cos(m pi s/a) cos(n pi t/b), divided by pi), and kc = sqrt((m pi/a)^2 + (n pi/b)^2).
    Returns (e, kc, (corner, u^, v^, a, b)); e(x [..., 3]) is computed in the dtype and on the device of x and is
    differentiable in x."""
    c0 = torch.as_tensor(corner, dtype=DT).reshape(3)
    u = torch.as_tensor(u, dtype=DT).reshape(3)
    v = torch.as_tensor(v, dtype=DT).reshape(3)
    a, b = float(u.norm()), float(v.norm())
    uh, vh = u / a, v / b

    def e(x):
        cc, uu, vv = c0.to(x), uh.to(x), vh.to(x)
        s = ((x - cc) * uu).sum(-1)
        t = ((x - cc) * vv).sum(-1)
        fs = (n / b) * torch.cos(m * math.pi * s / a) * torch.sin(n * math.pi * t / b)
        ft = -(m / a) * torch.sin(m * math.pi * s / a) * torch.cos(n * math.pi * t / b)
        return fs[..., None] * uu + ft[..., None] * vv
    kc = math.sqrt((m * math.pi / a) ** 2 + (n * math.pi / b) ** 2)
    return e, kc, (c0, uh, vh, a, b)


def plane_fd(e, x, uh, vh, h):
    """Central differences of step h along u^ and v^ of a profile e at points x [N, 3], in float64: the
    divergence in the plane d(e . u^)/ds + d(e . v^)/dt [N] and the Laplacian in the plane d2e/ds2 + d2e/dt2
    [N, 3]."""
    x = x.to(DT)
    uh, vh = uh.to(DT), vh.to(DT)
    ep_u, em_u, ep_v, em_v = (e(x + h * uh).to(DT), e(x - h * uh).to(DT), e(x + h * vh).to(DT), e(x - h * vh).to(DT))
    div = ((ep_u - em_u) @ uh + (ep_v - em_v) @ vh) / (2 * h)
    lap = (ep_u + em_u + ep_v + em_v - 4 * e(x).to(DT)) / h ** 2
    return div, lap


# --------------------------------------------------------------------------------------
# S-parameters of a rectangular guide with a dielectric plug (section 2.4, section 3 items 3 and 4)
# --------------------------------------------------------------------------------------
def _eps_complex(eps_r):
    """eps_r as a complex128 tensor: a tensor keeps its graph, a Python number keeps double precision."""
    if isinstance(eps_r, torch.Tensor):
        return eps_r.to(torch.complex128)
    return torch.tensor(complex(eps_r), dtype=torch.complex128)


def plug_sparams(a, L, freqs, eps_r=1.0, plug=None):
    """My own S11, S21 (complex128 [n]) of the TE10 mode at the port planes z = 0 and z = L of a guide of width a,
    empty or with a plug of relative permittivity eps_r in z1 < z < z2, time convention e^{+i omega t}.

    Derived for these tests (it agrees with section 2.4 and both reviews): TE impedance omega mu / beta, so
    Gamma = (beta1 - beta2) / (beta1 + beta2) for E; the slab between the planes gives R = Gamma (1 - P^2) /
    (1 - Gamma^2 P^2) at z1 and T = P (1 - Gamma^2) / (1 - Gamma^2 P^2) from z1 to z2, P = e^{-i beta2 d}; the
    planes shift by e^{-2 i beta1 z1} (reflection, there and back over z1) and e^{-i beta1 (L - d)} (the empty
    lengths z1 and L - z2 together). beta2 on the branch Im beta2 <= 0 (a decaying or lossy wave; the formulas
    are even in beta2, so the branch only avoids e^{+|Im beta2| d} overflowing). k0 = 2 pi f / c, c exact.
    ``freqs``: a sequence (taken in float64) or a tensor (its values converted to float64)."""
    f = torch.as_tensor(freqs, dtype=DT).reshape(-1)
    k0 = 2 * math.pi * f / C0
    kc = math.pi / a
    beta1 = torch.sqrt(k0 ** 2 - kc ** 2).to(torch.complex128)
    if plug is None:
        return torch.zeros_like(beta1), torch.exp(-1j * beta1 * L)
    z1, z2 = (float(z) for z in plug)
    d = z2 - z1
    eps = _eps_complex(eps_r)
    beta2 = torch.sqrt(eps * k0.to(torch.complex128) ** 2 - kc ** 2)
    beta2 = torch.where(beta2.imag > 0, -beta2, beta2)
    G = (beta1 - beta2) / (beta1 + beta2)
    P = torch.exp(-1j * beta2 * d)
    den = 1 - G ** 2 * P ** 2
    S11 = G * (1 - P ** 2) / den * torch.exp(-2j * beta1 * z1)
    S21 = P * (1 - G ** 2) / den * torch.exp(-1j * beta1 * (L - d))
    return S11, S21


def plug_sparams_by_matching(a, L, f, eps_r, plug):
    """S11, S21 at one frequency, independently of the closed form: the field u(z) e(x, y) is
    e^{-i b1 z} + S11 e^{i b1 z} (z < z1), A e^{-i b2 (z - z1)} + B e^{i b2 (z - z1)} (z1 < z < z2) and
    S21 e^{-i b1 (z - L)} (z > z2); u and u' are continuous at z1 and z2 (mu continuous); the four equations are
    solved for (S11, A, B, S21) with numpy. Either root b2 serves (moderate plugs only)."""
    k0 = 2 * math.pi * f / C0
    kc = math.pi / a
    b1 = complex(np.sqrt(k0 ** 2 - kc ** 2))
    b2 = complex(np.sqrt(complex(eps_r) * k0 ** 2 - kc ** 2))
    z1, z2 = plug
    d = z2 - z1
    ex = np.exp
    A = np.array([[ex(1j * b1 * z1), -1, -1, 0],
                  [1j * b1 * ex(1j * b1 * z1), 1j * b2, -1j * b2, 0],
                  [0, ex(-1j * b2 * d), ex(1j * b2 * d), -ex(-1j * b1 * (z2 - L))],
                  [0, -1j * b2 * ex(-1j * b2 * d), 1j * b2 * ex(1j * b2 * d), 1j * b1 * ex(-1j * b1 * (z2 - L))]],
                 dtype=complex)
    rhs = np.array([-ex(-1j * b1 * z1), 1j * b1 * ex(-1j * b1 * z1), 0, 0], dtype=complex)
    s11, _, _, s21 = np.linalg.solve(A, rhs)
    return complex(s11), complex(s21)


def power(S11, S21):
    """|S11|^2 + |S21|^2 (detached, float64)."""
    return (S11.detach().abs() ** 2 + S21.detach().abs() ** 2).to(DT)


# --------------------------------------------------------------------------------------
# my dense reference of the wave port, and selections by coordinates
# --------------------------------------------------------------------------------------
def port_reference(mesh, cell_dofs, n_dofs, facets, mode, order=2, points=None, degree=1):
    """The port vector c and norm m of section 2.2 from my dense reference on facets: at the library facet rule
    of ``order`` with my own facet geometry (points, curved measure, outward normal) of ``points`` and my own
    N1curl basis of ``degree`` (the Whitney forms at degree 1, unit 6 above) of the cell behind each facet,
    c_i = sum FxW (n x e) . (n x phi_i) (2-D: the products of the scalar traces), placed with ``cell_dofs`` into
    [n_dofs], and m = sum FxW |n x e|^2. ``mode``: a callable evaluated at my facet points [F, Q, D], or a tensor
    [F, Q, D] (its values used as given)."""
    D = mesh.entities.dim
    t = facet_space_tables(mesh, "N1curl", degree, facets, library_facet_rule(D, order), points=points)
    e = mode(t["x"]) if callable(mode) else torch.as_tensor(mode)
    e = e.detach().cpu().to(DT)
    assert tuple(e.shape) == tuple(t["x"].shape)
    nrm, w = t["normal"], t["FxW"]
    te = tangential(nrm, e)
    tp = tangential(nrm[:, :, None, :], t["value"])
    if D == 2:
        local = torch.einsum("fq,fq,fqi->fi", w, te, tp)
        m = (w * te * te).sum()
    else:
        local = torch.einsum("fq,fqd,fqid->fi", w, te, tp)
        m = (w * (te * te).sum(-1)).sum()
    return facet_place_vector(local, cell_dofs, t["cells"], n_dofs), m


def projection_norm(T, c, free):
    """m_P = c_F^T T_FF^-1 c_F of unit 8.0 (the norm of the discrete mode a port's source launches) by a dense
    solve in float64: ``T`` a SparseMatrix or a dense [N, N] port operator, ``c`` [N] the port vector, ``free`` a
    bool mask [N] of the port's free DOFs."""
    T = T if isinstance(T, torch.Tensor) else dense(T)
    c = c.detach().cpu().to(DT)
    free = torch.as_tensor(free).cpu()
    return c[free] @ torch.linalg.solve(T.detach().cpu().to(DT)[free][:, free], c[free])


def guide_facets(mesh, L, axis, frame=None, tol=1e-9):
    """(port1, port2, walls) of a straight guide: ascending ids of the boundary facets whose corners all lie on
    y_axis = 0, all on y_axis = L, and the others; y = Q^T (x - b) with frame = (Q, b), else y = x. Never an exact
    coordinate test: tolerance tol * L."""
    ent = mesh.entities
    bf = ent.boundary_facets.cpu()
    y = mesh.points.detach().cpu().to(DT)[ent.facets.cpu()[bf]]                 # [F, D, D]: the corners
    if frame is not None:
        Q, b = frame
        y = (y - b) @ Q
    c = y[..., axis]
    on1 = (c.abs() < tol * L).all(-1)
    on2 = ((c - L).abs() < tol * L).all(-1)
    return bf[on1], bf[on2], bf[~(on1 | on2)]


def plug_cells(mesh, z1, z2, L, axis=2):
    """Bool [E]: the cells whose vertices all lie in [z1, z2] (within 1e-9 L); every other cell must lie wholly on
    one side (asserted)."""
    et = mesh.default_element_type
    z = mesh.points.detach().cpu().to(DT)[mesh.cells[et].cpu().long(), axis]
    tol = 1e-9 * L
    inside = ((z >= z1 - tol) & (z <= z2 + tol)).all(1)
    outside = (z <= z1 + tol).all(1) | (z >= z2 - tol).all(1)
    assert bool((inside | outside).all()), "a cell straddles a plane of the plug"
    return inside


# --------------------------------------------------------------------------------------
# the two-port pipeline of section 2.3 with hand-made integrands (discrete reference)
# --------------------------------------------------------------------------------------
def _curlcurl(self, curlE, curlF):
    return (curlE * curlF).sum()


def _tangential_mass(self, E, F, n):
    return (tan_point(n, E) * tan_point(n, F)).sum()


def _port_readout(self, F, n, ep):
    return (tan_point(n, ep) * tan_point(n, F)).sum()


def two_port_hand_made(mesh, port1, port2, walls, mode, k0s, gammas, eps_cell=None, mass_scale=1.0, degree=1):
    """The two-port problem of section 2.3 written with hand-made integrands on the real assemblers of units 2
    and 3 (tested there), N1curl of ``degree`` (default 1, the lowest order), every quadrature order the default
    of its assembler (max(1, 2 degree)): S = int curl E . curl F; M = int eps E . F with eps per cell
    (element_data; 1 without eps_cell) times mass_scale; T_p = int_p (n x E) . (n x F) on the tensors of S;
    c_p = int_p (n x e) . (n x F) with e = mode at the facet assembler's points; m_p = c_F^T T_FF^-1 c_F, the norm
    of the discrete mode the source launches (unit 8.0), by a dense solve on the port's free DOFs F (those on the
    closure of its facets, boundary_mask, minus those of the walls); tangential E zero on the walls (Condenser with
    zero values). For each (k0, gamma): A = S - k0^2 M + gamma (T_1 + T_2), b = 2 gamma c_1 (unit incident
    amplitude), S11 = (E . c_1) / m_1 - 1, S21 = (E . c_2) / sqrt(m_1 m_2) (E is zero on the walls, so E . c =
    E_F . c_F; the general S21 of two ports with equal gamma, which is (E . c_2) / m_2 when m_1 = m_2).
    Returns (S11, S21) complex128 [n], differentiable in eps_cell."""
    from tensormesh.operator import Condenser
    V = api("FunctionSpace")(mesh, family="N1curl", degree=degree)
    fields = [sfield("E", "F")]
    vol = form_class(fields, forward=_curlcurl).from_spaces({"E": V})
    S = vol()
    if eps_cell is None:
        M = vol(func=lambda E, F: mass_scale * (E * F).sum())
    else:
        M = vol(func=lambda E, F, epsc: mass_scale * epsc * (E * F).sum(), element_data={"epsc": eps_cell})
    tm = facet_form_class(fields, forward=_tangential_mass)
    ro = facet_form_class(fields, forward_vector=_port_readout)
    on_walls = vol.layout.boundary_mask("E", selector=torch.as_tensor(walls)).cpu()
    T, c, m = [], [], []
    for p in (port1, port2):
        T.append(tm.from_assembler(vol, facets=p)(like=S))
        bnd = ro.from_assembler(vol, facets=p)
        e = mode(bnd.x).to(DT)
        c.append(bnd.assemble_vector(quadrature_data={"ep": e}))
        free = vol.layout.boundary_mask("E", selector=torch.as_tensor(p)).cpu() & ~on_walls
        m.append(projection_norm(T[-1], c[-1], free))
    cond = Condenser(vol.layout.boundary_mask("E", selector=torch.as_tensor(walls)))
    S11, S21 = [], []
    for k0, g in zip(k0s, gammas):
        A = S - k0 ** 2 * M + g * T[0] + g * T[1]
        A_, b_ = cond(A, (2 * g) * c[0].to(torch.complex128))
        E = cond.recover(A_.solve(b_, method="lu"))
        S11.append((E @ c[0].to(E.dtype)) / m[0] - 1)
        S21.append((E @ c[1].to(E.dtype)) / torch.sqrt(m[0] * m[1]))
    return torch.stack(S11).to(torch.complex128), torch.stack(S21).to(torch.complex128)


def hand_made_sweep(mesh, a, b, L, freqs, eps_r=1.0, plug=None, degree=1):
    """solve_sweep of section 2.4 written by hand: the box [0, a] x [0, b] x [0, L] of ``mesh``, ports z = 0 and
    z = L and walls selected by coordinates (guide_facets, not the side sets of the mesh), my own TE10 profile
    (te_profile with corner 0, u = a x^, v = b y^) at both ports, gamma = i beta1 with beta1 = sqrt(k0^2 -
    (pi/a)^2), eps_r on the cells of plug_cells (1 elsewhere; not used without a plug); N1curl of ``degree`` with
    the default quadrature orders (unit 6, item 9.4)."""
    f = torch.as_tensor(freqs, dtype=DT).reshape(-1)
    k0s = (2 * math.pi * f / C0).tolist()
    kc = math.pi / a
    gammas = [1j * math.sqrt(k0 ** 2 - kc ** 2) for k0 in k0s]
    port1, port2, walls = guide_facets(mesh, L, axis=2)
    mode = te_profile(1, 0, (0.0, 0.0, 0.0), (a, 0.0, 0.0), (0.0, b, 0.0))[0]
    eps_cell = None
    if plug is not None:
        inside = plug_cells(mesh, plug[0], plug[1], L)
        eps_cell = 1 + (_eps_complex(eps_r) - 1) * inside.to(DT)
    return two_port_hand_made(mesh, port1, port2, walls, mode, k0s, gammas, eps_cell=eps_cell, degree=degree)


def kuhn_box(xs, ys, zs, seed=None):
    """My own tetrahedral mesh of the tensor grid xs x ys x zs (ascending coordinates): every grid cell split into
    the six Kuhn tetrahedra along its diagonal from the lowest to the highest corner (conforming). With a seed: cells
    shuffled, the local vertex order of every cell permuted at random (det J_K of both signs), point ids scattered."""
    ids, coords = {}, []
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            for k, z in enumerate(zs):
                ids[i, j, k] = len(coords)
                coords.append((float(x), float(y), float(z)))
    cells = []
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            for k in range(len(zs) - 1):
                for axes in itertools.permutations(range(3)):
                    v = [i, j, k]
                    tet = [ids[tuple(v)]]
                    for ax in axes:
                        v[ax] += 1
                        tet.append(ids[tuple(v)])
                    cells.append(tet)
    coords, cells = np.array(coords, dtype=float), np.array(cells, dtype=np.int64)
    if seed is not None:
        rng = np.random.default_rng(seed)
        relabel = rng.permutation(len(coords))
        points = np.empty_like(coords)
        points[relabel] = coords
        cells = relabel[cells][rng.permutation(len(cells))]
        cells = np.stack([row[rng.permutation(4)] for row in cells])
        coords = points
    return Mesh(meshio.Mesh(points=coords, cells=[("tetra", cells)]))


def box_counts(a, b, L, n, planes=()):
    """(nx, ny, z-planes) of box_mesh by the formulas of 2.4 and item 10.6: nx = n, ny = max(1, round(b n / a)),
    every interval of length l between consecutive planes divided into max(1, round(l n / a)) equal layers."""
    bounds = [0.0] + sorted(float(z) for z in planes) + [float(L)]
    zs = [0.0]
    for lo, hi in zip(bounds, bounds[1:]):
        k = max(1, round((hi - lo) * n / a))
        zs += [lo + (hi - lo) * j / k for j in range(1, k)] + [hi]
    return n, max(1, round(b * n / a)), zs


# ======================================================================================
# unit 5: load, the transpose of evaluation (DG design, section 2.1)
# ======================================================================================
def dense_load(tables, cell_dofs, n_dofs, value=None, derivative=None):
    """The transpose of evaluation from my own mapped tables, no weight, no conjugation:

        r[..., j] = sum over (n, i) with cell_dofs[n, i] = j of sum_q ( value[..., n, q] . tables["value"][n, q, i]
                    + derivative[..., n, q] . tables["der"][n, q, i] ),

    the dot the sum over the value (derivative) components. ``tables``: {"value": [N, Q, nb, *vs], "der":
    [N, Q, nb, *ds]} of N items (cells, or the cells on one side of N facets, repeats included);
    ``cell_dofs`` [N, nb] the global DOFs of each item; value [..., N, Q, *vs], derivative [..., N, Q, *ds].
    Returns [..., n_dofs] in the promoted dtype, on the CPU."""
    cd = torch.as_tensor(cell_dofs).detach().cpu().long()
    N, nb = cd.shape
    parts, lead = [], None
    for w, key in ((value, "value"), (derivative, "der")):
        if w is None:
            continue
        T = torch.as_tensor(tables[key]).detach().cpu()
        w = torch.as_tensor(w).detach().cpu()
        k = T.dim() - 1                                   # the trailing axes of w: N, Q, *shape
        lead = tuple(w.shape[:w.dim() - k])
        dtype = torch.promote_types(T.dtype, w.dtype)
        Tf = T.reshape(N, T.shape[1], nb, -1).to(dtype)
        wf = w.reshape(lead + (N, T.shape[1], -1)).to(dtype)
        parts.append(torch.einsum("...nqk,nqik->...ni", wf, Tf))
    assert parts, "value or derivative"
    dtype = parts[0].dtype
    for p in parts[1:]:
        dtype = torch.promote_types(dtype, p.dtype)
    local = sum(p.to(dtype) for p in parts)
    out = torch.zeros(lead + (n_dofs,), dtype=dtype)
    out.index_add_(len(lead), cd.reshape(-1), local.reshape(lead + (N * nb,)))
    return out


def full_tables(mesh, family, degree, rule, points=None):
    """{"value", "der"} of tables() (my own mapped bases at every cell)."""
    t = tables(mesh, family, degree, rule, points=points)
    return {"value": t["value"], "der": t["der"]}


def side_full_tables(mesh, family, degree, facets, side, order, points=None):
    """({"value", "der"} [F, Qf, nb, ...] of the cell on ``side`` of every facet at its matching points, at
    the library facet rule of ``order``, and the cells [F]): what the trace's load contracts with."""
    tab, cells = trace_basis(mesh, family, degree, facets, side, order, points=points)
    return {"value": tab["value"], "der": tab[derivative_name(family)]}, cells


# ======================================================================================
# unit 6: Nedelec (first kind) and Raviart-Thomas elements of degree 1 to 4 (high-order design, draft 3)
# ======================================================================================
#: the degrees of section 1 (degree 1 is the lowest order) and the two families
HO_DEGREES = (1, 2, 3, 4)
HO_FAMILIES = ("N1curl", "RT")


def ho_available():
    """The guard of the unit-6 tests: whether get_family("N1curl").supports(Triangle, 2) holds (False without
    tensormesh.space). Any exception propagates, so that a test module that asks fails to collect instead of
    skipping."""
    if tm_space is None:
        return False
    return bool(tm_space.get_family("N1curl").supports(Triangle, 2))


def ho_dimension(family, D, k):
    """dim R_k ("N1curl") or dim D_k ("RT") of section 2.1."""
    if D == 2:
        return k * (k + 2)
    return k * (k + 2) * (k + 3) // 2 if family == "N1curl" else k * (k + 1) * (k + 3) // 2


def ho_dofs_per_entity(family, D, k):
    """The table of section 2.2: DOFs per vertex, edge, (face,) cell."""
    if family == "N1curl":
        return (0, k, k * (k - 1)) if D == 2 else (0, k, k * (k - 1), k * (k - 1) * (k - 2) // 2)
    return (0, k, k * (k - 1)) if D == 2 else (0, 0, k * (k + 1) // 2, k * (k - 1) * (k + 1) // 2)


def ho_local_counts(D):
    """Entities of each dimension of one cell: vertices, edges, (faces,) the cell itself."""
    return (D + 1, len(local_edges(D))) + ((len(local_faces(D)),) if D == 3 else ()) + (1,)


# --------------------------------------------------------------------------------------
# the scalar test bases of 2.3 / 9.1
# --------------------------------------------------------------------------------------
def moment_exponents(d, m):
    """The exponents (alpha_1, ..., alpha_d) of the monomials r^alpha of P_m on the unit d-simplex in the order of
    2.3: ascending total degree, within a degree descending lexicographic order of the tuple (2-D: 1; r1, r2;
    r1^2, r1 r2, r2^2; ...). Empty for m < 0."""
    out = []
    for t in range(m + 1):
        out += sorted((a for a in itertools.product(range(t + 1), repeat=d) if sum(a) == t), reverse=True)
    return out


def simplex_moment(alpha):
    """int over the unit d-simplex of r^alpha, exactly: prod(alpha_i!) / (|alpha| + d)!, a Fraction."""
    num = 1
    for a in alpha:
        num *= math.factorial(a)
    return Fraction(num, math.factorial(sum(alpha) + len(alpha)))


def power_table(r, exps):
    """[Q, n]: r^alpha for the exponents ``exps`` at the points r [Q, d] (integer powers: exact at zero)."""
    r = torch.as_tensor(r).to(DT)
    cols = []
    for a in exps:
        v = torch.ones(r.shape[0], dtype=DT)
        for i, e in enumerate(a):
            if e:
                v = v * r[:, i] ** e
        cols.append(v)
    return torch.stack(cols, 1) if cols else torch.zeros(r.shape[0], 0, dtype=DT)


class OrthoBasis:
    """q_0, q_1, ... of P_m on the unit d-simplex (2.3, 9.1): the Gram-Schmidt orthonormalisation of the monomials of
    moment_exponents(d, m) under <p, q> = d! int p q, each q_j with a positive coefficient on its own monomial.
    Done in exact rational arithmetic (exact Gram matrix of the monomials, Fractions); only the final division of
    each q_j by its norm sqrt(<p_j, p_j>) is in float64, so every coefficient is correctly rounded to a few ulp.
    coef [n, n]: q_j = sum_t coef[j, t] r^alpha_t (lower triangular); __call__(r [Q, d]) -> [Q, n]."""

    def __init__(self, d, m):
        self.d, self.m = d, m
        self.exps = moment_exponents(d, m)
        n = len(self.exps)
        fd = math.factorial(d)
        gram = [[fd * simplex_moment(tuple(x + y for x, y in zip(a, b))) for b in self.exps] for a in self.exps]
        polys, sq = [], []
        for j in range(n):
            v = [Fraction(int(t == j)) for t in range(n)]
            for i in range(j):
                inner = sum((gram[j][t] * polys[i][t] for t in range(n)), Fraction(0))     # <m_j, p_i>
                c = inner / sq[i]
                v = [v[t] - c * polys[i][t] for t in range(n)]
            sq.append(sum((v[s] * gram[s][t] * v[t] for s in range(n) for t in range(n)), Fraction(0)))
            polys.append(v)
        self.gram, self.exact, self.sq_norms = gram, polys, sq
        rows = [[float(polys[j][t]) / math.sqrt(sq[j]) for t in range(n)] for j in range(n)]
        self.coef = torch.tensor(rows, dtype=DT).reshape(n, n)

    def __len__(self):
        return len(self.exps)

    def __call__(self, r):
        return power_table(r, self.exps) @ self.coef.T


_ORTHO = {}


def ortho_basis(d, m):
    """Cached OrthoBasis(d, m)."""
    if (d, m) not in _ORTHO:
        _ORTHO[d, m] = OrthoBasis(d, m)
    return _ORTHO[d, m]


# --------------------------------------------------------------------------------------
# my functionals of 2.3 on the sorted reference cell
# --------------------------------------------------------------------------------------
def ho_entities(family, D, k):
    """The entities carrying DOFs, in the order of the protocol (entity dimension; edges in the order of
    Element.edge, faces in the order of Tetrahedron.face, then the cell), as (d, vertices (ascending), test degree
    m, components c): the test functions are q_s e_i, j = s c + i, with c = d (N1curl everywhere, RT on the cell),
    and the scalar q_s on the facets of RT (c = None). Entities whose test space is {0} (m < 0) are left out."""
    if family == "N1curl":
        dims = [(1, k - 1)] + ([(2, k - 2)] if D == 3 else []) + [(D, k - 2 if D == 2 else k - 3)]
    else:
        dims = [(D - 1, k - 1), (D, k - 2)]
    out = []
    for d, m in dims:
        if m < 0:
            continue
        ents = [tuple(range(D + 1))] if d == D else (local_edges(D) if d == 1 else local_faces(D))
        c = None if (family == "RT" and d == D - 1) else d
        out += [(d, verts, m, c) for verts in ents]
    return out


def unit_simplex_rule(d, n):
    """(r [Q, d], w [Q]): my own rule on the unit d-simplex with n points per direction: Gauss-Legendre on [0, 1]
    (d = 1, exact through degree 2n - 1), collapsed Gauss (d = 2 through 2n - 2, d = 3 through 2n - 3)."""
    if d == 1:
        r, w = gauss_01(n)
        return r[:, None].contiguous(), w
    return triangle_rule(n) if d == 2 else tetra_rule(n)


def entity_map(D, verts):
    """(origin [D], J_e [D, d]) of the canonical parametrisation eta(r) = v_{w_0} + J_e r of the reference entity
    with the vertices ``verts`` (ascending, so canonical vertex a is verts[a]): columns v_{w_j} - v_{w_0}."""
    V = ref_vertices(D)
    w = list(verts)
    return V[w[0]].clone(), (V[w[1:]] - V[w[0]]).T.contiguous()


def canonical_normal(Je):
    """N_c of 2.3 from J_e = dx/dr [..., D, D - 1]: (t_2, -t_1) with t = dx/dr in 2-D, dx/dr1 x dx/dr2 in 3-D."""
    if Je.shape[-2] == 2:
        t = Je[..., 0]
        return torch.stack([t[..., 1], -t[..., 0]], -1)
    return torch.linalg.cross(Je[..., 0], Je[..., 1], dim=-1)


def adjugate_matrix(J):
    """adj(J) = det(J) J^{-1} of a batch [..., D, D], D = 2 or 3, written out: in 3-D the rows are c1 x c2,
    c2 x c0, c0 x c1 for the columns c_i of J."""
    if J.shape[-1] == 2:
        a, b, c, d = J[..., 0, 0], J[..., 0, 1], J[..., 1, 0], J[..., 1, 1]
        return torch.stack([torch.stack([d, -b], -1), torch.stack([-c, a], -1)], -2)
    c0, c1, c2 = J[..., :, 0], J[..., :, 1], J[..., :, 2]
    return torch.stack([torch.linalg.cross(c1, c2, dim=-1), torch.linalg.cross(c2, c0, dim=-1),
                        torch.linalg.cross(c0, c1, dim=-1)], -2)


def ho_dual(family, D, k, n=None):
    """My functionals of 2.3 in the format of the protocol's dual(): one entry per entity dimension, None or
    (r [Q, d], W [n_d, Q, *shape]) with W[j, q, i'] = w_q q_s(r_q) delta_{i i'} for j = s c + i (the scalar
    W[s, q] = w_q q_s(r_q) on the facets of RT); my own rules (n points per direction, default k + 3, exact for
    the products of degree <= 2k - 1 on the reference cell) and my own test bases."""
    n = n or (k + 3)
    out = [None] * (D + 1)
    for d, verts, m, c in ho_entities(family, D, k):
        if out[d] is not None:
            continue
        r, w = unit_simplex_rule(d, n)
        q = ortho_basis(d, m)(r)                                             # [Q, n_s]
        if c is None:
            W = (w[:, None] * q).T.contiguous()                              # [n_s, Q]
        else:
            W = torch.einsum("q,qs,ik->siqk", w, q, torch.eye(c, dtype=DT)).reshape(-1, len(w), c)
        out[d] = (r, W)
    return out


def apply_dual(family, D, dual, fields):
    """[N, M]: the functionals given in the format of dual() (points r [Q, d] in the canonical parameters of an
    entity, weights W [n_d, Q, *shape]) applied on every entity of the sorted reference cell -- protocol order,
    the reference entity tables, canonical parametrisations (entity_map), the pull-backs of 2.3 with J~ = I:
    J_e^T g (N1curl), N_c . g (RT facets), adj(I) g = g (RT cell) -- to the M functions fields(eta [Q, D]) ->
    [Q, M, D]."""
    rows = []
    for d in range(1, D + 1):
        if dual[d] is None:
            continue
        r, W = (torch.as_tensor(t).to(DT) for t in dual[d])
        ents = [tuple(range(D + 1))] if d == D else (local_edges(D) if d == 1 else local_faces(D))
        for verts in ents:
            origin, Je = entity_map(D, verts)
            g = fields(origin + r @ Je.T)                                     # [Q, M, D]
            if family == "N1curl":
                gh = g @ Je                                                   # [Q, M, d]
            elif d == D - 1:
                gh = g @ canonical_normal(Je)                                 # [Q, M]
            else:
                gh = g @ adjugate_matrix(Je).T                                # [Q, M, D]
            if gh.dim() == 2:
                rows.append(torch.einsum("jq,qm->jm", W, gh))
            else:
                rows.append(torch.einsum("jqi,qmi->jm", W, gh))
    return torch.cat(rows, 0)


# --------------------------------------------------------------------------------------
# spanning sets and my dual basis
# --------------------------------------------------------------------------------------
def bary_powers(eta, betas):
    """mu^beta [P, B] and its gradient [P, B, D] at eta [P, D] for exponents beta in N^{D+1} of the barycentric
    coordinates mu = (1 - sum eta, eta_1, ..., eta_D) (integer powers: no negative power at zero)."""
    eta = torch.as_tensor(eta).to(DT)
    P, D = eta.shape
    mu, G = bary(eta), bary_grad(D)
    vals, grads = [], []
    for beta in betas:
        v = torch.ones(P, dtype=DT)
        for a, e in enumerate(beta):
            if e:
                v = v * mu[:, a] ** e
        g = torch.zeros(P, D, dtype=DT)
        for a, e in enumerate(beta):
            if e:
                f = torch.full((P,), float(e), dtype=DT)
                if e > 1:
                    f = f * mu[:, a] ** (e - 1)
                for b, eb in enumerate(beta):
                    if b != a and eb:
                        f = f * mu[:, b] ** eb
                g = g + f[:, None] * G[a]
        vals.append(v)
        grads.append(g)
    return torch.stack(vals, 1), torch.stack(grads, 1)


def span_bary(family, D, k, eta):
    """My spanning set of 5 (test 1): mu^beta (|beta| = k - 1) times the Whitney 1-forms mu_a grad mu_b - mu_b grad
    mu_a of the reference edges (N1curl) or times the lowest-order RT functions eta - v_m (RT). Returns the values
    [P, M, D] and the derivative: curl(f w) = grad f x w + f 2 grad mu_a x grad mu_b ([P, M, 3]; the scalar 2-D
    curl [P, M]), div(f (eta - v_m)) = grad f . (eta - v_m) + D f ([P, M])."""
    eta = torch.as_tensor(eta).to(DT)
    betas = [b for b in itertools.product(range(k), repeat=D + 1) if sum(b) == k - 1]
    f, gf = bary_powers(eta, betas)                                              # [P, B], [P, B, D]
    mu, G = bary(eta), bary_grad(D)
    vals, ders = [], []
    if family == "N1curl":
        for a, b in local_edges(D):
            w = mu[:, a, None] * G[b] - mu[:, b, None] * G[a]                    # [P, D]
            vals.append(f[:, :, None] * w[:, None, :])
            if D == 3:
                cw = 2 * torch.linalg.cross(G[a], G[b], dim=-1)
                ders.append(torch.linalg.cross(gf, w[:, None, :].expand_as(gf), dim=-1) + f[:, :, None] * cw)
            else:
                ders.append(cross2(gf, w[:, None, :]) + f * (2 * cross2(G[a], G[b])))
    else:
        V = ref_vertices(D)
        for m in range(D + 1):
            psi = eta - V[m]                                                     # [P, D]
            vals.append(f[:, :, None] * psi[:, None, :])
            ders.append((gf * psi[:, None, :]).sum(-1) + D * f)
    return torch.cat(vals, 1), torch.cat(ders, 1)


def span_monomial(family, D, k, eta):
    """The spanning set of the intended construction of 2.4, for the self-tests: eta^alpha e_i (|alpha| <= k - 1),
    and rot(eta) q = (-eta_2, eta_1) q (2-D N1curl), eta x (q e_i) (3-D N1curl), eta q (RT), q = eta^alpha with
    |alpha| = k - 1. Values [P, M, D] and the derivative as in span_bary."""
    eta = torch.as_tensor(eta).to(DT)
    P = eta.shape[0]
    low = [a for a in itertools.product(range(k), repeat=D) if sum(a) <= k - 1]
    top = [a for a in low if sum(a) == k - 1]
    f, gf = monomials(eta, low)                                                  # [P, n], [P, n, D]
    E = torch.eye(D, dtype=DT)
    vals, ders = [], []
    for i in range(D):
        vals.append(f[:, :, None] * E[i])
        if family == "RT":
            ders.append(gf[:, :, i])
        elif D == 3:
            ders.append(torch.linalg.cross(gf, E[i].expand_as(gf), dim=-1))
        else:
            ders.append(cross2(gf, E[i]))
    h, gh = monomials(eta, top)
    if family == "N1curl" and D == 2:
        rot = torch.stack([-eta[:, 1], eta[:, 0]], -1)
        vals.append(h[:, :, None] * rot[:, None, :])
        ders.append(cross2(gh, rot[:, None, :]) + 2 * h)
    elif family == "N1curl":
        for i in range(3):
            v = torch.linalg.cross(eta, E[i].expand(P, 3), dim=-1)              # eta x e_i, curl = -2 e_i
            vals.append(h[:, :, None] * v[:, None, :])
            ders.append(torch.linalg.cross(gh, v[:, None, :].expand_as(gh), dim=-1) - 2 * h[:, :, None] * E[i])
    else:
        vals.append(h[:, :, None] * eta[:, None, :])
        ders.append((gh * eta[:, None, :]).sum(-1) + D * h)
    return torch.cat(vals, 1), torch.cat(ders, 1)


class HOBasis:
    """My dual basis of "N1curl" / "RT" of degree k on the sorted reference cell (2.3, 2.4): the functions of my
    spanning set (``spanning="bary"``: span_bary; ``"monomial"``: span_monomial, the construction of 2.4)
    combined with the minimum-norm right inverse C = A^+ of the matrix A [N, M] of my functionals (apply_dual of
    ho_dual), so that my functional i of basis function j is delta_ij. tabulate(eta [P, D]) -> {"value": [P, nb,
    D], "curl": [P, nb] (2-D) / [P, nb, 3] (3-D) or "div": [P, nb]}, in the order of the protocol."""

    def __init__(self, family, D, k, spanning="bary"):
        assert family in HO_FAMILIES and D in (2, 3) and k in HO_DEGREES
        self.family, self.D, self.k, self.spanning = family, D, k, spanning
        self.derivative = "curl" if family == "N1curl" else "div"
        self._span_fn = span_bary if spanning == "bary" else span_monomial
        self.A = apply_dual(family, D, ho_dual(family, D, k), lambda eta: self.span(eta)[0])      # [N, M]
        self.C = torch.linalg.pinv(self.A)                                                          # [M, N]
        self.nb = self.A.shape[0]
        sv = torch.linalg.svdvals(self.A)
        self.cond = float(sv[0] / sv[-1])
        self.residual = float((self.A @ self.C - torch.eye(self.nb, dtype=DT)).abs().max())

    def span(self, eta):
        return self._span_fn(self.family, self.D, self.k, eta)

    def tabulate(self, eta):
        v, d = self.span(eta)
        return {"value": torch.einsum("pmi,mn->pni", v, self.C),
                self.derivative: torch.einsum("pm...,mn->pn...", d, self.C)}


_HO = {}


def ho_basis(family, D, k, spanning="bary"):
    """Cached HOBasis."""
    key = (family, D, k, spanning)
    if key not in _HO:
        _HO[key] = HOBasis(family, D, k, spanning)
    return _HO[key]


def ho_owners(family, D, k):
    """[nb]: the vertex tuple of the reference entity each local basis function belongs to (protocol order)."""
    out = []
    for d, verts, m, c in ho_entities(family, D, k):
        out += [verts] * (len(moment_exponents(d, m)) * (1 if c is None else c))
    return out


def ho_zero_points(D):
    """Points of the reference cell with zero coordinates: the vertices, the edge midpoints, points at 0.3 / 0.7 of
    every edge, the face centroids (3-D)."""
    V = ref_vertices(D)
    pts = [V[a] for a in range(D + 1)] + [(V[a] + V[b]) / 2 for a, b in local_edges(D)]
    pts += [0.3 * V[a] + 0.7 * V[b] for a, b in local_edges(D)]
    pts += [V[list(f)].mean(0) for f in local_faces(D)]
    return torch.stack(pts)


def fd5_jacobian(values, eta, h):
    """d values / d eta by the five-point central stencil (-f(x+2h) + 8 f(x+h) - 8 f(x-h) + f(x-2h)) / 12h, exact for
    polynomials of degree <= 4 up to round-off: values(eta [P, D]) -> [P, ..., D'] gives [P, ..., D', D]."""
    eta = torch.as_tensor(eta).to(DT)
    cols = []
    for j in range(eta.shape[1]):
        e = torch.zeros_like(eta)
        e[:, j] = h
        cols.append((-values(eta + 2 * e) + 8 * values(eta + e) - 8 * values(eta - e) + values(eta - 2 * e)) / (12 * h))
    return torch.stack(cols, -1)


def ho_reference_tabulate(family, D, k, eta):
    """My basis at reference points: the closed forms of 3.3 (foundation design: whitney_ref, rt_ref) at degree 1,
    my HOBasis above."""
    eta = torch.as_tensor(eta).to(DT)
    if k == 1:
        v, d = whitney_ref(D, eta) if family == "N1curl" else rt_ref(D, eta)
        return {"value": v, ("curl" if family == "N1curl" else "div"): d}
    return ho_basis(family, D, k).tabulate(eta)


def mapped_ho(geom, xi, family, k, cells=None):
    """Section 3.2 of the foundation design with my basis of degree k (ho_basis): covariant phi = J~^{-T} phi^,
    curl = J~ curl^ / det J~ (3-D), curl^ / det J~ (2-D); contravariant phi = J~ phi^ / det J~, div = div^ / det J~;
    eta = sigma^{-1}(xi), J~ = J_K D sigma, signed determinants. xi [P, D] (shared) or [C, P, D] (per cell)."""
    D = geom.D
    x, p, Jt = _sorted_jacobian(geom, xi, cells)
    C, P = x.shape[:2]
    tab = ho_basis(family, D, k).tabulate(eta_of(xi, p).reshape(-1, D))
    nb = tab["value"].shape[1]
    v = tab["value"].reshape(C, P, nb, D)
    det = torch.linalg.det(Jt)
    if family == "N1curl":
        value = torch.einsum("cpji,cpnj->cpni", torch.linalg.inv(Jt), v)
        if D == 3:
            curl = torch.einsum("cpij,cpnj->cpni", Jt, tab["curl"].reshape(C, P, nb, 3)) / det[..., None, None]
        else:
            curl = tab["curl"].reshape(C, P, nb) / det[..., None]
        return {"value": value, "curl": curl}
    value = torch.einsum("cpij,cpnj->cpni", Jt, v) / det[..., None, None]
    return {"value": value, "div": tab["div"].reshape(C, P, nb) / det[..., None]}


# --------------------------------------------------------------------------------------
# numbering (the rule of the protocol with several DOFs per entity) and my own DOFs of a field
# --------------------------------------------------------------------------------------
def ho_layout(mesh, family, k):
    """(offsets per entity dimension, DOFs per entity, n_dofs) of the numbering rule dof = offset[d] + entity_id
    k_d + j, the dimensions stacked vertices, edges, (faces,) cells (FunctionSpace, class notes)."""
    ent = mesh.entities
    D = ent.dim
    kd = ho_dofs_per_entity(family, D, k)
    counts = [ent.n_vertex, ent.n_edge] + ([ent.n_face] if D == 3 else []) + [ent.n_cell]
    offsets, total = [], 0
    for a, n in zip(kd, counts):
        offsets.append(total)
        total += a * n
    return offsets, kd, total


def ho_entity_dofs(mesh, family, k, d):
    """[n_entity, k_d]: the DOFs of every entity of dimension d by the numbering rule (entity ids: rows of
    mesh.entities.edges / faces, cell indices)."""
    ent = mesh.entities
    offsets, kd, _ = ho_layout(mesh, family, k)
    counts = [ent.n_vertex, ent.n_edge] + ([ent.n_face] if ent.dim == 3 else []) + [ent.n_cell]
    return offsets[d] + torch.arange(counts[d])[:, None] * kd[d] + torch.arange(kd[d])[None, :]


def ho_cell_dofs(mesh, family, k):
    """cell_dofs by the local order of the protocol read on the sorted reference cell: the edges of Element.edge
    and the faces of Tetrahedron.face on the corners sorted by global id, each with its DOFs in the order of its
    functionals, then the cell's."""
    ent = mesh.entities
    D = ent.dim
    offsets, kd, _ = ho_layout(mesh, family, k)
    eid = {tuple(e): i for i, e in enumerate(ent.edges.cpu().tolist())}
    fid = {tuple(f): i for i, f in enumerate(ent.faces.cpu().tolist())} if D == 3 else {}
    rows = []
    for K, c in enumerate(_sorted_corner_lists(mesh)):
        row = []
        if kd[1]:
            for a, b in local_edges(D):
                row += [offsets[1] + kd[1] * eid[(c[a], c[b])] + j for j in range(kd[1])]
        if D == 3 and kd[2]:
            for f in local_faces(D):
                row += [offsets[2] + kd[2] * fid[tuple(c[i] for i in f)] + j for j in range(kd[2])]
        row += [offsets[D] + kd[D] * K + j for j in range(kd[D])]
        rows.append(row)
    nb = sum(a * b for a, b in zip(kd, ho_local_counts(D)))
    return torch.tensor(rows, dtype=torch.long).reshape(len(rows), nb)


def own_dofs(mesh, family, k, g, n=None, points=None):
    """My own DOF vector of the interpolant of g (x [N, D] -> [N, D], real) on a straight or curved mesh: every
    functional of 2.3 on its physical entity -- an edge through its own nodes (edge_curve: canonical direction,
    t = dx/dr, N_c = (t_2, -t_1) for the 2-D facets of RT), a face through its own nodes (face_surface: canonical
    parameters, J_f^T g for N1curl, (dx/dr1 x dx/dr2) . g for RT), a cell through my geometry map in its sorted
    frame (J~^T g for N1curl, adj(J~) g for RT, at sigma(eta)) -- with my test bases and my own rules (n points
    per direction, default k + 6), placed by ho_entity_dofs."""
    ent = mesh.entities
    D = ent.dim
    n = n or (k + 6)
    pts = mesh.points if points is None else points
    _, kd, total = ho_layout(mesh, family, k)
    u = torch.zeros(total, dtype=DT)

    def put(d, vals):
        u[ho_entity_dofs(mesh, family, k, d).reshape(-1)] = vals.reshape(-1)

    if kd[1]:
        r, w = unit_simplex_rule(1, n)
        x, t = edge_curve(pts, edge_nodes(mesh), r.reshape(-1))                       # [n_e, Q, D]
        gx = g(x.reshape(-1, D)).reshape(x.shape).to(DT)
        direction = t if family == "N1curl" else torch.stack([t[..., 1], -t[..., 0]], -1)
        put(1, torch.einsum("q,qs,eq->es", w, ortho_basis(1, k - 1)(r), (gx * direction).sum(-1)))
    if D == 3 and kd[2]:
        r, w = unit_simplex_rule(2, n)
        x, d1, d2 = face_surface(pts, face_nodes(mesh), r)                             # [n_f, Q, 3]
        gx = g(x.reshape(-1, 3)).reshape(x.shape).to(DT)
        if family == "N1curl":
            gh = torch.stack([(gx * d1).sum(-1), (gx * d2).sum(-1)], -1)
            vals = torch.einsum("q,qs,fqi->fsi", w, ortho_basis(2, k - 2)(r), gh).reshape(gh.shape[0], -1)
        else:
            gh = (gx * torch.linalg.cross(d1, d2, dim=-1)).sum(-1)
            vals = torch.einsum("q,qs,fq->fs", w, ortho_basis(2, k - 1)(r), gh)
        put(2, vals)
    if kd[D]:
        r, w = unit_simplex_rule(D, n)
        geom = Geometry(mesh, points=points)
        p, Ds = sorted_frame(geom.corners)
        x, J = geom.map(sigma_of(r[None].expand(geom.n_cell, -1, -1), p))
        Jt = J @ Ds[:, None]                                                           # J~ = J_K D sigma
        gx = g(x.reshape(-1, D)).reshape(x.shape).to(DT)
        if family == "N1curl":
            gh = torch.einsum("eqia,eqi->eqa", Jt, gx)
        else:
            gh = torch.einsum("eqij,eqj->eqi", adjugate_matrix(Jt), gx)
        m = k - 3 if (family == "N1curl" and D == 3) else k - 2
        put(D, torch.einsum("q,qs,eqi->esi", w, ortho_basis(D, m)(r), gh).reshape(geom.n_cell, -1))
    return u


# --------------------------------------------------------------------------------------
# fields: discrete ones at arbitrary points, polynomial and smooth ones
# --------------------------------------------------------------------------------------
def locate(mesh, x, tol=1e-9, chunk=2048):
    """(cells [N], xi [N, D]) for points x [N, D] of a straight mesh: the cell of lowest index whose closure holds
    each point (barycentric coordinates >= -tol) and the point's mesh reference coordinates in it. Fails if a
    point lies in no cell."""
    geom = Geometry(mesh)
    D = geom.D
    X = geom.points[geom.corners]                                     # [E, D + 1, D]
    Tinv = torch.linalg.inv((X[:, 1:] - X[:, :1]).transpose(1, 2))    # x = x_0 + T xi
    x = torch.as_tensor(x).detach().cpu().to(DT).reshape(-1, D)
    cells, xis = [], []
    for s in range(0, x.shape[0], chunk):
        y = x[s:s + chunk]
        xi = torch.einsum("eij,nej->nei", Tinv, y[:, None, :] - X[None, :, 0])        # [n, E, D]
        inside = (bary(xi) >= -tol).all(-1)
        assert bool(inside.any(1).all()), "a point outside the mesh"
        first = inside.to(torch.int8).argmax(1)
        cells.append(first)
        xis.append(xi[torch.arange(y.shape[0]), first])
    if not cells:
        return torch.zeros(0, dtype=torch.long), torch.zeros(0, D, dtype=DT)
    return torch.cat(cells), torch.cat(xis)


def invert_cell(mesh, x, cell=0, iters=50):
    """xi [N, D] with F_K(xi) = x in the cell ``cell`` of a (curved) mesh, by Newton's method from the barycentre
    with my geometry map; fails unless the residual is below 1e-13 relative."""
    geom = Geometry(mesh)
    D = geom.D
    x = torch.as_tensor(x).detach().cpu().to(DT).reshape(-1, D)
    scale = max(1.0, float(x.abs().max())) if x.numel() else 1.0
    xi = torch.full((1, x.shape[0], D), 1.0 / (D + 1), dtype=DT)
    for _ in range(iters):
        y, J = geom.map(xi, [cell])
        res = y[0] - x
        if x.numel() == 0 or float(res.abs().max()) < 1e-15 * scale:
            break
        xi = xi - torch.linalg.solve(J[0], res[..., None])[..., 0][None]
    y, _ = geom.map(xi, [cell])
    assert x.numel() == 0 or float((y[0] - x).abs().max()) < 1e-13 * scale, "Newton did not converge"
    return xi[0]


def field_at(mesh, family, degree, cell_dofs, U, x, key="value", where=None):
    """The discrete field sum_i U[cell_dofs[K, i]] phi_{K, i} (key "value", or "der": the space's derivative) at
    physical points x [N, D], with my own mapped tables (reference_tabulate) in the cell K that holds each point:
    ``where`` = (cells [N], xi [N, D]) given, else locate (straight meshes). U [n] or [B, n]; returns [N, ...] or
    [B, N, ...]."""
    cells, xi = locate(mesh, x) if where is None else where
    tab = reference_tabulate(mesh, family, degree, xi[:, None, :], cells)
    t = tab[derivative_name(family) if key == "der" else key][:, 0]                    # [N, nb, ...]
    U = torch.as_tensor(U).detach().cpu()
    coeff = U[..., torch.as_tensor(cell_dofs).cpu().long()[cells]]                     # [..., N, nb]
    dtype = torch.promote_types(t.dtype, coeff.dtype)
    return torch.einsum("nb...,znb->zn...", t.to(dtype), coeff.reshape((-1,) + tuple(coeff.shape[-2:])).to(dtype)) \
        .reshape(tuple(U.shape[:-1]) + (t.shape[0],) + tuple(t.shape[2:]))


def curl_of(jac):
    """The curl from a Jacobian J[..., i, j] = d u_i / d x_j: the scalar J[1, 0] - J[0, 1] in 2-D, the vector
    (J[2, 1] - J[1, 2], J[0, 2] - J[2, 0], J[1, 0] - J[0, 1]) in 3-D (0-based)."""
    if jac.shape[-1] == 2:
        return jac[..., 1, 0] - jac[..., 0, 1]
    return torch.stack([jac[..., 2, 1] - jac[..., 1, 2], jac[..., 0, 2] - jac[..., 2, 0],
                        jac[..., 1, 0] - jac[..., 0, 1]], -1)


def div_of(jac):
    """The divergence from a Jacobian J[..., i, j] = d u_i / d x_j."""
    return jac.diagonal(dim1=-2, dim2=-1).sum(-1)


class PolyField:
    """A vector field x [N, D] -> [N, D] with independent random polynomial components of total degree ``degree``
    (Polynomial, physical coordinates); jacobian [N, D, D] (J[n, i, j] = d u_i / d x_j), curl, div. Keeps the
    dtype of x."""

    def __init__(self, D, degree, seed):
        self.D = D
        self.comps = [Polynomial(D, degree, seed + 17 * i) for i in range(D)]

    def __call__(self, x):
        return torch.stack([p(x) for p in self.comps], -1)

    def jacobian(self, x):
        return torch.stack([p.grad(x) for p in self.comps], -2)

    def curl(self, x):
        return curl_of(self.jacobian(x))

    def div(self, x):
        return div_of(self.jacobian(x))


class SmoothField:
    """u_i(x) = sin(a_i . x + b_i) for even i, cos(a_i . x + b_i) for odd i, with random a_i (entries in
    [-scale, scale]) and b_i: smooth, not a gradient, not divergence-free; closed-form jacobian, curl, div. Keeps
    the dtype of x."""

    def __init__(self, D, seed, scale=2.0):
        gen = torch.Generator().manual_seed(seed)
        self.D = D
        self.A = scale * (2 * torch.rand(D, D, generator=gen, dtype=DT) - 1)
        self.b = torch.rand(D, generator=gen, dtype=DT)

    def _arg(self, x):
        return x.to(DT) @ self.A.T + self.b

    def __call__(self, x):
        t = self._arg(x)
        cols = [torch.sin(t[:, i]) if i % 2 == 0 else torch.cos(t[:, i]) for i in range(self.D)]
        return torch.stack(cols, -1).to(x.dtype)

    def jacobian(self, x):
        t = self._arg(x)
        rows = [(torch.cos(t[:, i]) if i % 2 == 0 else -torch.sin(t[:, i]))[:, None] * self.A[i] for i in range(self.D)]
        return torch.stack(rows, -2)

    def curl(self, x):
        return curl_of(self.jacobian(x))

    def div(self, x):
        return div_of(self.jacobian(x))


# --------------------------------------------------------------------------------------
# meshes of unit 6
# --------------------------------------------------------------------------------------
def relative_positions(mesh):
    """(ranks [F, 2], signs [E]): for every interior facet the rank (0 .. D), among the corners of the cell sorted
    by global id, of the corner opposite the facet in the minus and in the plus cell -- the position of the facet
    in each sorted cell -- read from the connectivity and facet_local; and the sign of det J~ = det(J_K D sigma_K)
    of every cell at its reference barycentre, from my own geometry."""
    ent = mesh.entities
    D = ent.dim
    corners = mesh.cells[mesh.default_element_type][:, :D + 1].cpu().long()
    fi = ent.interior_facets.cpu()
    cells, loc = ent.facet_cells.cpu()[fi], ent.facet_local.cpu()[fi]
    opposite = corners[cells, loc]                                                     # [F, 2] global ids
    ranks = (corners[cells] < opposite[..., None]).sum(-1)
    geom = Geometry(mesh)
    _, J = geom.map(torch.full((1, D), 1.0 / (D + 1), dtype=DT))
    _, Ds = sorted_frame(geom.corners)
    return ranks, torch.sign(torch.linalg.det(J[:, 0] @ Ds))


def covers_relative_positions(mesh):
    """Whether every pair (k_minus, k_plus) in {0 .. D}^2 occurs on the interior facets and det J~ has both signs."""
    ranks, signs = relative_positions(mesh)
    D = mesh.entities.dim
    pairs = {(int(a), int(b)) for a, b in ranks.tolist()}
    return len(pairs) == (D + 1) ** 2 and bool((signs > 0).any()) and bool((signs < 0).any())


def random_id_mesh(D, n, order=1, seed=0, curved=False, tries=200):
    """grid_mesh (every point id relabelled at random, cells shuffled, local vertex orders covering every
    permutation; curved: displaced mid-edge nodes) for the first seed from ``seed`` on which every relative
    position of a shared facet occurs and det J~ has both signs (covers_relative_positions); fails if no seed of
    the range gives one. Deterministic."""
    for s in range(seed, seed + tries):
        mesh = grid_mesh(D, order, s, n=n, curved=curved)
        if covers_relative_positions(mesh):
            return mesh
    raise AssertionError("no seed in [%d, %d) covers every relative position of a shared facet" % (seed, seed + tries))


def single_cell_mesh(D, seed, curved=True, eps=None):
    """One P2 triangle / tetrahedron: the simplex AFFINE[D] (sheared), its corners in a random local order and its
    point ids scattered, drawn again until the corner ids are not ascending (so the sorted frame is not the mesh
    frame), every mid-edge node displaced in a random direction by eps (default 0.06 in 2-D, 0.05 in 3-D) times the
    smallest singular value of the affine Jacobian (curved=True)."""
    rng = np.random.default_rng(seed)
    A, b = AFFINE[D]
    element = cell_class(D)
    Xc = (ref_vertices(D).numpy() @ A.T + b)[rng.permutation(D + 1)]                # local vertex a at Xc[a]
    slots, _ = element.classify_nodes(2)
    ref = element.get_basis(2, DT).numpy()
    pts = np.stack([np.concatenate([[1.0 - ref[s].sum()], ref[s]]) @ Xc for s in range(len(slots))])
    if curved:
        eps = (0.06 if D == 2 else 0.05) if eps is None else eps
        smin = np.linalg.svd((Xc[1:] - Xc[0]).T, compute_uv=False)[-1]
        for s, (kind, _, _) in enumerate(slots):
            if kind == "edge":
                d = rng.normal(size=D)
                pts[s] = pts[s] + eps * smin * d / np.linalg.norm(d)
    ids = rng.permutation(len(slots))
    while list(np.argsort(ids[:D + 1])) == list(range(D + 1)):        # the corners are the first D + 1 slots
        ids = rng.permutation(len(slots))
    points = np.zeros_like(pts)
    points[ids] = pts
    return Mesh(meshio.Mesh(points=points, cells=[(ELEMENT_TYPE[D, 2], ids[None, :].astype(np.int64))]))


#: the conformity meshes of unit 6 (test 3): global vertex ids randomly permuted, every relative position of a
#: shared facet and both signs of det J~ present (random_id_mesh); "ho-tet-small" and "ho-tet10c" are the tiny meshes
#: of item 9.7 for k = 4 in 3-D (48 tetrahedra each)
BUILDERS.update({
    "ho-tri": (lambda: random_id_mesh(2, (4, 3), 1, seed=700), (2, 1, False)),
    "ho-tri6c": (lambda: random_id_mesh(2, (4, 3), 2, seed=710, curved=True), (2, 2, True)),
    "ho-tet": (lambda: random_id_mesh(3, (3,), 1, seed=720), (3, 1, False)),
    "ho-tet-small": (lambda: random_id_mesh(3, (2,), 1, seed=740), (3, 1, False)),
    "ho-tet10c": (lambda: random_id_mesh(3, (2,), 2, seed=730, curved=True), (3, 2, True)),
})
