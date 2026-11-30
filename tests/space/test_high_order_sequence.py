"""Test 5 of section 5 of the high-order design (unit 6, draft 3; statement 3.5 as corrected by item 9.3, item 9.7):
the discrete sequence of "Lagrange" / "N1curl" / "RT" / "DG" at k = 2, 3.

* grad P_k in R_k: gradients of continuous Lagrange functions of degree k (where the space exists: k = 2, 3 in 2-D,
  k = 2 in 3-D) and of exact polynomials of P_k are reproduced by N1curl interpolation, with zero curl;
* rot P_k in D_k in 2-D (rot p = (d_2 p, -d_1 p)), for polynomials and continuous Lagrange functions;
* Pi_RT(curl u) = curl(Pi_N1 u) in 3-D for smooth u, straight and curved, exact for polynomial u whose integrands the
  named rules integrate exactly, up to the quadrature of the functionals for a smooth u;
* the two orthogonality relations on straight cells: int_K (div Pi_RT u - div u) q = 0 and, in 2-D,
  int_K (curl Pi_N1 u - curl u) q = 0 for q in P_{k-1};
* the number of zero eigenvalues of curl-curl with tangential boundary conditions (SpaceAssembler) equals the dimension
  of the gradient space counted from mesh.entities (item 9.3), straight and curved, 2^3 cubes in 3-D.

Values are measured with my own mapped tables, point location and entity counts (``_reference.py``). Skipped with
"feature not implemented yet" while ``get_family("N1curl").supports(Triangle, 2)`` is false.
"""
import math

import numpy as np
import pytest
import scipy.linalg
import torch

from . import _reference as R
from ._reference import DT, close

pytestmark = pytest.mark.skipif(
    not R.ho_available(), reason="feature not implemented yet: get_family('N1curl').supports(Triangle, 2) is False")


def space(name, family, k):
    return R.space(name, family, k)


def gen(seed):
    return torch.Generator().manual_seed(seed)


def my_field(mesh, family, k, V, u, rule, key="value"):
    """The field of the DOF vector u at the points of ``rule`` with my own mapped tables, and those points."""
    t = R.tables(mesh, family, k, rule)
    return R.field_tables(t["value" if key == "value" else "der"], u, V.cell_dofs), t["x"]


def relative(a, b):
    return float((a - b).abs().max()) / max(float(b.abs().max()), 1e-300)


# ======================================================================================
# grad P_k in R_k, rot P_k in D_k
# ======================================================================================
# catches (3.5, 9.3, test 5): N1curl that does not contain the gradients of P_k -- edge functionals not reproducing
# the differences of the vertex values for k >= 2 (a test basis of the wrong degree on edges), face or cell
# functionals of the wrong degree: the interpolant of the gradient of a random continuous Lagrange function of degree k
# (my own point location and nodal basis) equals that gradient at my quadrature points, and its curl vanishes
@pytest.mark.parametrize("name, k", [("ho-tri", 2), ("ho-tri", 3), ("ho-tet", 2), ("ho-tet-small", 2)])
def test_gradients_of_lagrange_functions_are_reproduced(name, k):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    VL, VN = space(name, "Lagrange", k), space(name, "N1curl", k)
    UL = torch.randn(VL.n_dofs, generator=gen(501), dtype=DT)
    u = VN.interpolate(lambda x: R.field_at(mesh, "Lagrange", k, VL.cell_dofs, UL, x, key="der").to(x.dtype))
    rule = R.own_rule(D, 4)
    field, x = my_field(mesh, "N1curl", k, VN, u, rule)
    grad = R.field_tables(R.tables(mesh, "Lagrange", k, rule)["der"], UL, VL.cell_dofs)
    close(field, grad, rtol=1e-10, atol=1e-10, what="N1curl(grad u_h) = grad u_h")
    curl, _ = my_field(mesh, "N1curl", k, VN, u, rule, key="der")
    close(curl, torch.zeros_like(curl), rtol=0, atol=1e-9 * float(grad.abs().max()), what="curl N1curl(grad u_h) = 0")


# catches (3.5, 9.3, test 5): the same for exact polynomials of P_k (3-D at k = 3, where Lagrange of degree 3 does not
# exist on tetrahedra, and every other case)
@pytest.mark.parametrize("name, k", [("ho-tri", 2), ("ho-tri", 3), ("ho-tet", 2), ("ho-tet", 3)])
def test_gradients_of_polynomials_are_reproduced(name, k):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    VN = space(name, "N1curl", k)
    p = R.Polynomial(D, k, seed=502)
    u = VN.interpolate(p.grad)
    field, x = my_field(mesh, "N1curl", k, VN, u, R.own_rule(D, 4))
    close(field, p.grad(x.reshape(-1, D)).reshape(field.shape), rtol=1e-10, atol=1e-10, what="N1curl(grad p) = grad p")
    curl, _ = my_field(mesh, "N1curl", k, VN, u, R.own_rule(D, 4), key="der")
    close(curl, torch.zeros_like(curl), rtol=0, atol=1e-9 * float(field.abs().max()), what="curl N1curl(grad p) = 0")


def rot(grad):
    """rot p = (d_2 p, -d_1 p) (item 9.3) from the gradient [..., 2]."""
    return torch.stack([grad[..., 1], -grad[..., 0]], -1)


# catches (3.5, 9.3, test 5): 2-D RT that does not contain rot P_k (the facet functionals of the wrong degree or with
# the wrong normal, cell functionals of the wrong degree): the interpolant of rot p, p in P_k, and of rot u_h, u_h a
# random continuous Lagrange function of degree k, equals it at my quadrature points, with zero divergence
@pytest.mark.parametrize("k", [2, 3])
def test_rot_of_polynomials_and_lagrange_functions_in_rt(k):
    name = "ho-tri"
    mesh = R.fixture(name)
    VR, VL = space(name, "RT", k), space(name, "Lagrange", k)
    rule = R.own_rule(2, 4)
    p = R.Polynomial(2, k, seed=503)
    u = VR.interpolate(lambda x: rot(p.grad(x)))
    field, x = my_field(mesh, "RT", k, VR, u, rule)
    close(field, rot(p.grad(x.reshape(-1, 2))).reshape(field.shape), rtol=1e-10, atol=1e-10, what="RT(rot p) = rot p")
    UL = torch.randn(VL.n_dofs, generator=gen(504), dtype=DT)
    u = VR.interpolate(lambda x: rot(R.field_at(mesh, "Lagrange", k, VL.cell_dofs, UL, x, key="der")).to(x.dtype))
    field, _ = my_field(mesh, "RT", k, VR, u, rule)
    expected = rot(R.field_tables(R.tables(mesh, "Lagrange", k, rule)["der"], UL, VL.cell_dofs))
    close(field, expected, rtol=1e-10, atol=1e-10, what="RT(rot u_h) = rot u_h")
    div, _ = my_field(mesh, "RT", k, VR, u, rule, key="der")
    close(div, torch.zeros_like(div), rtol=0, atol=1e-9 * float(expected.abs().max()), what="div RT(rot u_h) = 0")


# ======================================================================================
# Pi_RT curl = curl Pi_N1 (3-D)
# ======================================================================================
# catches (3.5, 9.3, test 5): interpolations that do not commute with the curl -- face functionals of N1curl and RT
# parametrised or oriented differently (the curl of an N1curl face function must be the RT face function of the same
# face), cell functionals with the wrong pull-back, a 3-D RT normal N_c normalised: Pi_RT(curl u) = curl(Pi_N1 u) at my
# quadrature points on straight and curved meshes, for a polynomial u whose integrands the named rules integrate
# exactly (degree k + 2 on straight cells, 2 on curved ones: round-off, measured with my mock 2e-13, tolerance 1e-10)
# and for a smooth u (up to the quadrature of the functionals: measured 4e-8 to 2.5e-6 relative, tolerance 5e-5)
@pytest.mark.parametrize("name, k", [("ho-tet", 2), ("ho-tet", 3), ("ho-tet10c", 2), ("ho-tet10c", 3)])
def test_commuting_curl(name, k):
    mesh = R.fixture(name)
    VN, VR = space(name, "N1curl", k), space(name, "RT", k)
    rule = R.own_rule(3, 4)
    curved = R.is_curved(name)
    for kind, u in (("polynomial", R.PolyField(3, 2 if curved else k + 2, seed=505)), ("smooth", R.SmoothField(3, 506))):
        uN, uR = VN.interpolate(u), VR.interpolate(u.curl)
        lhs, x = my_field(mesh, "RT", k, VR, uR, rule)
        rhs, _ = my_field(mesh, "N1curl", k, VN, uN, rule, key="der")
        err = relative(lhs, rhs)
        print("[measure] Pi_RT curl u - curl Pi_N1 u, %s, k = %d, %s u: %.3e relative" % (name, k, kind, err))
        assert err < (1e-10 if kind == "polynomial" else 5e-5), "%s u: relative difference %.3e" % (kind, err)
        assert relative(rhs, u.curl(x.reshape(-1, 3)).reshape(rhs.shape)) > 1e-6 or kind == "smooth", \
            "control: the polynomial is not in the space"


# ======================================================================================
# orthogonality relations (straight cells)
# ======================================================================================
def cell_moments(mesh, family, k, V, uh, exact_der, n=None):
    """Per cell, I[K, s] = int_K (D Pi u - D u) q_s and the scale int_K |D u| |q_s|, D = div (RT) or the 2-D curl
    (N1curl), q_s(x) = q^_s(eta(x)) my test basis of P_{k-1} on the sorted reference cell (on straight cells a basis
    of P_{k-1}(K)), by my own rule in the sorted frame (exact for polynomial u)."""
    D = mesh.entities.dim
    eta, w = R.own_rule(D, n or (k + 5))
    geom = R.Geometry(mesh)
    p, Ds = R.sorted_frame(geom.corners)
    xi = R.sigma_of(eta[None].expand(geom.n_cell, -1, -1), p)                         # [E, Q, D]
    tab = R.reference_tabulate(mesh, family, k, xi, torch.arange(geom.n_cell))
    x, J = geom.map(xi)
    jxw = w * torch.linalg.det(J @ Ds[:, None]).abs()                                # [E, Q]
    dpi = R.field_tables(tab["curl" if family == "N1curl" else "div"], uh, V.cell_dofs)    # [E, Q]
    du = exact_der(x.reshape(-1, D)).reshape(dpi.shape)
    q = R.ortho_basis(D, k - 1)(eta)                                                 # [Q, n_s]
    return torch.einsum("eq,eq,qs->es", jxw, dpi - du, q), torch.einsum("eq,eq,qs->es", jxw, du.abs(), q.abs())


# catches (3.5, 9.3, test 5): RT facet or cell functionals of the wrong degree or orientation (the divergence of the
# interpolant is then not the L2 projection of div u onto P_{k-1}), and for 2-D N1curl the edge / cell functionals
# (curl Pi u not the projection of curl u): int_K (D Pi u - D u) q = 0 on every straight cell for every q of P_{k-1},
# relative to int_K |D u| |q|: exact for a polynomial u of degree k + 1 (measured with my mock 8e-13, tolerance
# 1e-10), up to the quadrature of the functionals for a smooth u (measured 3e-8 to 4.5e-5, tolerance 5e-4)
@pytest.mark.parametrize("name, family, k", [("ho-tri", "RT", 2), ("ho-tri", "RT", 3), ("ho-tet", "RT", 2),
                                             ("ho-tet", "RT", 3), ("ho-tri", "N1curl", 2), ("ho-tri", "N1curl", 3)])
def test_orthogonality_relations(name, family, k):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    V = space(name, family, k)
    for kind, u in (("polynomial", R.PolyField(D, k + 1, seed=507)), ("smooth", R.SmoothField(D, 508))):
        exact = u.curl if family == "N1curl" else u.div
        I, scale = cell_moments(mesh, family, k, V, V.interpolate(u), exact)
        err = float((I.abs() / scale.clamp_min(1e-300)).max())
        print("[measure] orthogonality %s %s k = %d, %s u: %.3e relative" % (name, family, k, kind, err))
        assert err < (1e-10 if kind == "polynomial" else 5e-4), "%s u: %.3e" % (kind, err)


# ======================================================================================
# the kernel of curl-curl
# ======================================================================================
def curl_curl(self, curlE, curlF):
    return (curlE * curlF).sum()


def gradient_space_dimension(mesh, k):
    """Item 9.3: n_v + (k - 1) n_e + C(k - 1, 2) n_f + C(k - 1, 3) n_c over interior vertices, edges, faces and all
    cells in 3-D; n_v + (k - 1) n_e + C(k - 1, 2) n_c in 2-D; interior = outside the closure of the boundary facets."""
    ent = mesh.entities
    verts, edges, faces = R.closure(ent, ent.boundary_facets)
    nv, ne = ent.n_vertex - len(verts), ent.n_edge - len(edges)
    if ent.dim == 2:
        return nv + (k - 1) * ne + math.comb(k - 1, 2) * ent.n_cell
    nf = ent.n_face - len(faces)
    return nv + (k - 1) * ne + math.comb(k - 1, 2) * nf + math.comb(k - 1, 3) * ent.n_cell


# catches (3.5, 9.3, items 9.7, test 5): spurious or missing kernel functions of the discrete curl -- face or cell
# functions of N1curl inconsistent between cells (orientation), an incomplete space of gradients (R_k not containing
# grad P_k), tangential boundary DOFs of the closure missed: the number of zero eigenvalues of K x = lambda M x on the
# free DOFs equals the dimension of the gradient space (item 9.3), on 2^3 cubes in 3-D and a 4 x 3 grid in 2-D,
# straight and curved (simply connected, connected boundary); a clear gap separates the zero from the positive
# eigenvalues (measured with my mock, see the [measure] line)
@pytest.mark.parametrize("name, k", [("tri", 2), ("tri", 3), ("tri6c", 2), ("tri6c", 3), ("tet", 2), ("tet", 3),
                                     ("tet10c", 2), ("tet10c", 3)])
def test_curl_curl_kernel_is_the_gradients(name, k):
    mesh = R.fixture(name)
    V = space(name, "N1curl", k)
    order = max(6, 2 * k) if R.is_curved(name) else None          # positive weights on curved cells (item 9.6)
    asm = R.form_class([R.sfield("E", "F")], forward=curl_curl).from_spaces({"E": V}, quadrature_order=order)
    K = R.dense(asm())
    M = R.dense(asm(func=lambda E, F: (E * F).sum()))
    free = ~asm.layout.boundary_mask("E").cpu()
    Kf, Mf = K[free][:, free].numpy(), M[free][:, free].numpy()
    lam = np.sort(np.abs(scipy.linalg.eigh(Kf, Mf, eigvals_only=True)))
    top = float(lam[-1])
    expected = gradient_space_dimension(mesh, k)
    zeros = int((lam < 1e-8 * top).sum())
    print("[measure] curl-curl kernel %s k = %d: %d zero eigenvalues of %d (expected %d); largest zero %.3e, smallest "
          "positive %.3e, largest %.3e" % (name, k, zeros, len(lam), expected, lam[max(expected - 1, 0)],
                                           lam[min(expected, len(lam) - 1)], top))
    assert expected > 0 and zeros == expected, (zeros, expected)
    assert lam[expected] > 1e-5 * top, "no clear gap after the zero eigenvalues"
