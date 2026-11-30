"""Problems with exact solutions through ``SpaceFacetAssembler``: tests 7 to 10 of section 5 of the
facet-forms design (draft 3) with the clarifications of its section 9 (items 6 and 8).

* 7 -- Poisson with a Robin condition (alpha > 0) and with Dirichlet data imposed by symmetric Nitsche
  (penalty sigma_f = 10 p (p + D - 1) |f| / |K_f| as facet_data, the boundary matrix added to the volume
  matrix through like=K): orders p + 1 in L2 and p in H1 for P1 and P2, sheared meshes in 2-D and 3-D;
* 8 -- mixed Poisson RT x DG0 with pressure data through -int p_D (v . n): p = x gives u = -e_0 exactly and
  p_h the cell averages of x (the sign of the term), first order for a smooth p;
* 9 -- the parallel-plate waveguide E = y^ e^{-ikx} with first-order absorbing ends (gamma = i k, source
  2 i k int E_inc . F), tangential E zero on y in {0, a}, nothing on z in {0, b} in 3-D: first order in L2
  and H(curl), the read-out a(L) -> e^{-ikL}, a(0) - 1 -> 0;
* 10 -- the rectangular waveguide TE10 (beta = sqrt(k^2 - (pi/a)^2), gamma = i beta, source 2 i beta): the
  same checks with e^{-i beta L}.

The boundary terms, signs and limits were re-derived for these tests (the derivations agree with the
second review, facet-forms-review-gemini-round2.md): for E = y^ e^{-ikx}, curl E = -ik e^{-ikx} z^, and on
x = L (n = x^) n x curl E = ik E_t, on x = 0 (n = -x^) n x curl E = ik E_t - 2 ik E_inc, so that the
boundary integral of (n x curl E) . F gives the matrix gamma = ik and the source 2 ik int E_inc . F; for
TE10 the same with beta; (n x E) . (n x e) = E . e for a tangential e. All domains are rotated boxes
(y = Q^T (x - b)), shuffled, with local vertex orders covering every permutation; the solutions are
rotated with them. Errors are measured with my own tables (_reference.py), not with the feature.
Skipped while ``from tensormesh.space import SpaceFacetAssembler`` raises ImportError.
"""
import math

import numpy as np
import pytest
import scipy.sparse.linalg
import torch

from . import _reference as R
from .test_facet_assembler import facet_class, tan
from ._reference import DT, close

pytestmark = R.needs_facet


def FS(mesh, family, degree):
    return R.api("FunctionSpace")(mesh, family=family, degree=degree)


def spsolve(A, b, free=None):
    """Solve A u = b (SparseMatrix, dense b) with SciPy; with a boolean mask ``free``, on the free DOFs
    only (the others zero: homogeneous essential data)."""
    M = A.to_scipy_coo().tocsr()
    rhs = b.detach().cpu().numpy()
    if free is None:
        u = scipy.sparse.linalg.spsolve(M.tocsc(), rhs)
        return torch.tensor(np.asarray(u))
    f = free.cpu().numpy()
    u = np.zeros(rhs.shape[0], dtype=np.result_type(M.dtype, rhs.dtype))
    u[f] = scipy.sparse.linalg.spsolve(M[f][:, f].tocsc(), rhs[f])
    return torch.tensor(u)


def rate_ok(e0, e1, expected, what, low=0.3, high=0.6):
    r = R.rate(e0, e1)
    assert expected - low < r < expected + high, "%s: rate %.3f, expected %d (errors %.3e, %.3e)" % (what, r, expected,
                                                                                                      e0, e1)


# ======================================================================================
# test 7: Robin and symmetric Nitsche for Poisson
# ======================================================================================
class Smooth:
    """u = exp(a . x) + x0 x1: grad u = a exp(a . x) + (x1, x0, 0), lap u = |a|^2 exp(a . x) (x0 x1 is
    harmonic); in torch functions of x that work under vmap (for integrands) and on [N, D] arrays."""

    def __init__(self, D):
        self.D = D
        self.a = torch.tensor([0.7, -0.4, 0.3][:D], dtype=DT)

    def u(self, x):
        return torch.exp(x @ self.a.to(x.dtype)) + x[..., 0] * x[..., 1]

    def grad(self, x):
        e = torch.exp(x @ self.a.to(x.dtype))[..., None] * self.a.to(x.dtype)
        extra = torch.stack([x[..., 1], x[..., 0]] + ([torch.zeros_like(x[..., 0])] if self.D == 3 else []), -1)
        return e + extra

    def lap(self, x):
        return (self.a @ self.a) * torch.exp(x @ self.a.to(x.dtype))


def poisson_volume(mesh, V, sol):
    vol = R.form_class([R.sfield("u", "v")], forward=lambda self, gradu, gradv: gradu @ gradv,
                       forward_vector=lambda self, v, x: -sol.lap(x) * v).from_spaces({"u": V}, quadrature_order=6)
    return vol, vol(), vol.assemble_vector()


def lagrange_errors(mesh, V, degree, u, sol):
    rule = R.own_rule(mesh.entities.dim, 5)
    return (R.error_norm(mesh, "Lagrange", degree, V.cell_dofs, u, sol.u, rule),
            R.error_norm(mesh, "Lagrange", degree, V.cell_dofs, u, sol.grad, rule, key="der"))


def robin_solve(mesh, degree, alpha=1.5):
    D = mesh.entities.dim
    sol = Smooth(D)
    V = FS(mesh, "Lagrange", degree)
    vol, K, b = poisson_volume(mesh, V, sol)
    bnd = facet_class([R.sfield("u", "v")], forward=lambda self, u, v, alpha: alpha * u * v,
                      forward_vector=lambda self, v, x, n, alpha: (sol.grad(x) @ n + alpha * sol.u(x)) * v
                      ).from_assembler(vol, quadrature_order=6)
    B = bnd(scalar_data={"alpha": alpha}, like=K)
    assert B.layout_signature == K.layout_signature
    u = spsolve(K + B, b + bnd.assemble_vector(scalar_data={"alpha": alpha}))
    return lagrange_errors(mesh, V, degree, u, sol)


def nitsche_solve(mesh, degree):
    D = mesh.entities.dim
    sol = Smooth(D)
    V = FS(mesh, "Lagrange", degree)
    vol, K, b = poisson_volume(mesh, V, sol)
    bnd = facet_class([R.sfield("u", "v")],
                      forward=lambda self, u, v, gradu, gradv, n, sigma: -(gradu @ n) * v - u * (gradv @ n) + sigma * u * v,
                      forward_vector=lambda self, v, gradv, x, n, sigma: sol.u(x) * (sigma * v - gradv @ n)
                      ).from_assembler(vol, quadrature_order=6)
    facets = mesh.entities.boundary_facets.cpu()
    assert torch.equal(bnd.facets.cpu(), facets)
    size_f, size_K = R.facet_and_cell_measures(mesh, facets)
    sigma = 10.0 * degree * (degree + D - 1) * size_f / size_K
    B = bnd(facet_data={"sigma": sigma}, like=K)
    assert B.row_indices is K.row_indices and B.col_indices is K.col_indices
    u = spsolve(K + B, b + bnd.assemble_vector(facet_data={"sigma": sigma}))
    return lagrange_errors(mesh, V, degree, u, sol)


# catches (test 7, section 9 item 6): a Robin or Nitsche boundary matrix or vector that is wrong in any
# way that matters for the solution -- the inward normal (the Nitsche terms change sign, the consistency
# is lost), derivatives of the cell behind the facet missing the map of the cell, entries of the
# facet's closure only (the normal derivative couples every DOF of the cell behind), FxW without the
# right measure, facet_data in the wrong order, like=K placing values at wrong positions: the method then
# does not converge at p + 1 in L2 and p in H1 (P1 and P2, sheared 2-D and 3-D meshes)
@pytest.mark.parametrize("D, k", [(2, 4), (3, 4)])
@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("method", ["robin", "nitsche"])
def test_poisson_with_robin_and_nitsche_conditions(D, k, degree, method):
    solve = robin_solve if method == "robin" else nitsche_solve
    errors = [solve(R.unit_grid(D, kk, seed=700 + 10 * D + level, kind="sheared"), degree)
              for level, kk in enumerate((k, 2 * k))]
    (l0, h0), (l1, h1) = errors
    rate_ok(l0, l1, degree + 1, "%s P%d L2" % (method, degree))
    rate_ok(h0, h1, degree, "%s P%d H1" % (method, degree))


# ======================================================================================
# test 8: mixed Poisson with pressure data
# ======================================================================================
def mixed_solve(mesh, p_fn, grad_p, lap_p):
    """u = -grad p, div u = -lap p: int u . v - int p div v - int q div u = -int_G p_D (v . n) + int lap_p q."""
    VU, VP = FS(mesh, "RT", 1), FS(mesh, "DG", 0)
    fields = [R.sfield("u", "v"), R.sfield("p", "q")]
    vol = R.form_class(fields, forward=lambda self, u, v, divu, divv, p, q: (u * v).sum() - p * divv - divu * q,
                       forward_vector=lambda self, q, x: lap_p(x) * q).from_spaces({"u": VU, "p": VP},
                                                                                   quadrature_order=4)
    bnd = facet_class(fields, forward=lambda self, u, v: (u * v).sum(),
                      forward_vector=lambda self, v, x, n: -p_fn(x) * (v @ n)).from_assembler(vol, quadrature_order=4)
    K = vol()
    b = vol.assemble_vector() + bnd.assemble_vector()
    x = spsolve(K, b)
    parts = vol.layout.split(x)
    return VU, VP, parts["u"], parts["p"]


# catches (test 8): the pressure term with the wrong sign (u = +e_0 for p = x), the inward normal, the
# normal component taken from the wrong cell or with the wrong contravariant map: for p = x the discrete
# flux is exactly -e_0 (RT contains it) and the pressure exactly the cell averages of x on straight cells
@pytest.mark.parametrize("D, k", [(2, 3), (3, 2)])
def test_mixed_poisson_pressure_data_sign(D, k):
    mesh = R.unit_grid(D, k, seed=800 + D, kind="sheared")
    VU, VP, uh, ph = mixed_solve(mesh, lambda x: x[..., 0], None, lambda x: 0.0 * x[..., 0])
    e0 = torch.zeros(D, dtype=DT)
    e0[0] = -1.0
    r, w = R.own_facet_rule(D, 2)
    close(uh, R.fluxes(mesh, lambda x: e0.to(x.dtype).expand(x.shape[0], D), r, w), rtol=1e-9, atol=1e-9,
          what="u_h = -e_0 exactly for p = x")
    xi, wq = R.own_rule(D, 3)
    x, J = R.Geometry(mesh).map(xi)
    dV = wq * torch.linalg.det(J).abs()
    avg = (x[..., 0] * dV).sum(1) / dV.sum(1)
    expected = torch.zeros(VP.n_dofs, dtype=DT)
    expected[VP.cell_dofs[:, 0]] = avg
    close(ph, expected, rtol=1e-9, atol=1e-9, what="p_h = cell averages of x")


# catches (test 8): a pressure-data term that is wrong in any way that matters (missing FxW, data at
# the wrong points, the normal not unit): the mixed method does not converge at first order in both u
# and p for a smooth pressure that does not vanish on the boundary
@pytest.mark.parametrize("D, k", [(2, 5), (3, 2)])
def test_mixed_poisson_with_pressure_data_converges(D, k):
    sol = Smooth(D)
    errors = []
    for level, kk in enumerate((k, 2 * k)):
        mesh = R.unit_grid(D, kk, seed=810 + 10 * D + level, kind="sheared")
        VU, VP, uh, ph = mixed_solve(mesh, sol.u, sol.grad, sol.lap)
        rule = R.own_rule(D, 4)
        errors.append((R.error_norm(mesh, "RT", 1, VU.cell_dofs, uh, lambda x: -sol.grad(x), rule),
                       R.error_norm(mesh, "DG", 0, VP.cell_dofs, ph, sol.u, rule)))
    (u0, p0), (u1, p1) = errors
    rate_ok(u0, u1, 1, "flux", low=0.25, high=0.45)
    rate_ok(p0, p1, 1, "pressure", low=0.25, high=0.45)


# ======================================================================================
# tests 9 and 10: waveguides with absorbing ends
# ======================================================================================
class Waveguide:
    """E = Q e_c f(y) e^{-i kx y_0} in the box frame y = Q^T (x - b): the parallel-plate mode (c = 1,
    f = 1, kx = k) or TE10 (c = 2, f = sin(pi y_1 / a), kx = beta)."""

    def __init__(self, D, lengths, k, Q, b, mode):
        self.D, self.k, self.Q, self.b, self.mode = D, k, Q, b, mode
        self.L, self.a = lengths[0], lengths[1]
        self.c = 1 if mode == "plate" else 2
        self.kx = k if mode == "plate" else math.sqrt(k * k - (math.pi / self.a) ** 2)

    def y(self, x):
        return (x - self.b.to(x.dtype)) @ self.Q.to(x.dtype)

    def profile(self, y):
        return torch.ones_like(y[..., 0]) if self.mode == "plate" else torch.sin(math.pi * y[..., 1] / self.a)

    def e(self, x):
        """The (real) mode profile Q e_c f(y) at the points x."""
        return self.profile(self.y(x))[..., None] * self.Q[:, self.c].to(x.dtype)

    def E(self, x):
        y = self.y(x)
        return (self.profile(y) * torch.exp(-1j * self.kx * y[..., 0]))[..., None] * self.Q[:, self.c].to(torch.complex128)

    def curl(self, x):
        y = self.y(x)
        ph = torch.exp(-1j * self.kx * y[..., 0])
        if self.D == 2:
            return -1j * self.kx * ph                                       # d/dy0 E_1 (2-D curl, rotation invariant)
        Qc = self.Q.to(torch.complex128)
        if self.mode == "plate":
            return (-1j * self.kx * ph)[..., None] * Qc[:, 2]
        s, c = torch.sin(math.pi * y[..., 1] / self.a), torch.cos(math.pi * y[..., 1] / self.a)
        return ((math.pi / self.a) * c * ph)[..., None] * Qc[:, 0] + (1j * self.kx * s * ph)[..., None] * Qc[:, 1]


def waveguide_solve(D, n, lengths, k, mode, seed):
    mesh, Q, b = R.box_grid(D, n, lengths, seed=seed)
    sol = Waveguide(D, lengths, k, Q, b, mode)
    V = FS(mesh, "N1curl", 1)
    vol = R.form_class([R.sfield("E", "F")], forward=lambda self, curlE, curlF, E, F, k2:
                       (curlE * curlF).sum() - k2 * (E * F).sum()).from_spaces({"E": V})
    K = vol(scalar_data={"k2": k * k})
    tol = 1e-9
    L = torch.tensor(lengths, dtype=DT)
    inlet = R.boundary_facets_where(mesh, lambda y: y[:, 0].abs() < tol, Q, b)
    outlet = R.boundary_facets_where(mesh, lambda y: (y[:, 0] - L[0]).abs() < tol, Q, b)
    walls = [1] if mode == "plate" else list(range(1, D))
    wall = R.boundary_facets_where(mesh, lambda y: torch.stack([(y[:, i].abs() < tol) | ((y[:, i] - L[i]).abs() < tol)
                                                                for i in walls], -1).any(-1), Q, b)
    ports = torch.sort(torch.cat([inlet, outlet])).values
    gamma = 1j * sol.kx
    absorbing = facet_class([R.sfield("E", "F")], forward=lambda self, E, F, n, gamma:
                            gamma * (tan(n, E) * tan(n, F)).sum())
    B = absorbing.from_assembler(vol, facets=ports)(scalar_data={"gamma": gamma}, like=K)
    assert B.layout_signature == K.layout_signature
    source = facet_class([R.sfield("E", "F")], forward_vector=lambda self, F, x, s: s * (sol.e(x) * F).sum())
    rhs = source.from_assembler(vol, facets=inlet).assemble_vector(scalar_data={"s": 2j * sol.kx})
    free = ~vol.layout.boundary_mask("E", selector=wall)
    Eh = spsolve(K + B, rhs, free=free)
    readout = facet_class([R.sfield("E", "F")], forward_vector=lambda self, F, n, x:
                          (tan(n, F) * tan(n, sol.e(x))).sum())
    norm_e = lengths[1] if D == 2 else (lengths[1] * lengths[2] * (1.0 if mode == "plate" else 0.5))
    a_out = (readout.from_assembler(vol, facets=outlet).assemble_vector().to(Eh.dtype) @ Eh) / norm_e
    a_in = (readout.from_assembler(vol, facets=inlet).assemble_vector().to(Eh.dtype) @ Eh) / norm_e
    rule = R.own_rule(D, 4)
    e0 = R.error_norm(mesh, "N1curl", 1, V.cell_dofs, Eh, sol.E, rule)
    e1 = R.error_norm(mesh, "N1curl", 1, V.cell_dofs, Eh, sol.curl, rule, key="der")
    return dict(e0=e0, e1=e1, a_out=complex(a_out), a_in=complex(a_in), exact_out=complex(np.exp(-1j * sol.kx * lengths[0])),
                norm=R.error_norm(mesh, "N1curl", 1, V.cell_dofs, torch.zeros_like(Eh), sol.E, rule))


def check_waveguide(runs, what):
    (c, f) = runs
    rate_ok(c["e0"], f["e0"], 1, "%s L2" % what, low=0.25, high=0.6)
    rate_ok(c["e1"], f["e1"], 1, "%s H(curl)" % what, low=0.25, high=0.6)
    assert f["e0"] < 0.2 * f["norm"], "%s: L2 error %.3e of a field of norm %.3e" % (what, f["e0"], f["norm"])
    out = [abs(r["a_out"] - r["exact_out"]) for r in runs]
    inn = [abs(r["a_in"] - 1.0) for r in runs]
    assert out[1] < 0.6 * out[0] and out[1] < 0.05, "%s: a(L) - e^{-ikL}: %s" % (what, out)
    assert inn[1] < 0.6 * inn[0] and inn[1] < 0.05, "%s: a(0) - 1: %s" % (what, inn)


# catches (test 9, section 9 item 8): an absorbing matrix or port source with the wrong sign or factor
# (gamma = -ik, a source ik instead of 2ik), the inward normal (the 2-D tangential trace changes sign,
# the read-out at x = 0 too), the tangential trace of the wrong cell, like=K positions; in 3-D a solver
# that imposes something on z in {0, b}: no first-order convergence in L2 and H(curl), a read-out that
# does not tend to e^{-ikL} at the outlet and to 1 at the inlet
@pytest.mark.parametrize("D", [2, 3])
def test_parallel_plate_waveguide(D):
    if D == 2:
        runs = [waveguide_solve(2, (8 * m, 4 * m), (1.0, 0.5), 3.0, "plate", seed=900 + m) for m in (1, 2)]
    else:
        runs = [waveguide_solve(3, (3 * m,), (1.0, 0.5, 0.4), 3.0, "plate", seed=910 + m) for m in (1, 2)]
    check_waveguide(runs, "parallel plate %d-D" % D)


# catches (test 10): the TE10 port terms with k instead of beta, the source without its mode profile,
# tangential E not zero on all four walls: no first-order convergence, a read-out that does not tend to
# e^{-i beta L} and 1
def test_rectangular_waveguide_te10():
    lengths, k = (1.0, 1.0, 0.5), 4.5
    assert math.pi / lengths[1] < k < min(2 * math.pi / lengths[1], math.pi / lengths[2])
    runs = [waveguide_solve(3, (4 * m,), lengths, k, "te10", seed=920 + m) for m in (1, 2)]
    check_waveguide(runs, "TE10")
