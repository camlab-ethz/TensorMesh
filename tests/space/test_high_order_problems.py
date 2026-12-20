"""Test 6 of section 5 of the high-order design (unit 6, draft 3; sections 1 to 4 and 9 normative, items 9.4 and 9.7):
problems with "N1curl" and "RT" of degree 2 and 3 on small meshes, and the waveguide example at degree 2.

* curl-curl + mass with a manufactured solution (validation catalog M-1): order k in L2 and in the curl, straight
  (k = 2, 3; 3-D at k = 3 on 2^3 and 3^3 cubes) and smoothly curved (k = 2);
* Maxwell cavity eigenvalues of the square and the cube: order 2k (dense eigen-solves of at most ~2500 DOFs);
* mixed Poisson with RT_k x DG_{k-1}: order k for both variables and the local conservation int_K (div u_h - f) q = 0
  for every q of DG_{k-1} under the assembler's rule, straight and curved (k = 2);
* the waveguide example with ``degree`` (item 9.4): on the empty 3 cm guide at n = 2 and 4 (an exact uniform
  refinement), a smaller error than degree 1 and a higher observed order; solve_sweep at degree 2 and 3 against my
  hand-made pipeline; the gradient with respect to eps_r at degree 2; main(..., degree=2) and the printed DOF count;
  --degree on the command line; invalid degrees.

Errors and eigenvalues are measured with my own tables (``_reference.py``); the S-parameters against my own closed form
and my hand-made pipeline. Rates and tolerances were measured with my mock of the feature at exactly these sizes (the
[measure] lines print them) and carry a margin. Skipped with "feature not implemented yet" while
``get_family("N1curl").supports(Triangle, 2)`` is false; the example tests also while solve_sweep has no ``degree``.
"""
import inspect
import math
import os
import re
import subprocess
import sys

import numpy as np
import pytest
import scipy.linalg
import scipy.sparse.linalg
import torch

from tensormesh.operator import Condenser

from . import _reference as R
from ._reference import DT, close

HAVE_HO = R.ho_available()
pytestmark = pytest.mark.skipif(
    not HAVE_HO, reason="feature not implemented yet: get_family('N1curl').supports(Triangle, 2) is False")
HAVE_DEGREE = HAVE_HO and R.HAVE_EXAMPLE and "degree" in inspect.signature(R.example().solve_sweep).parameters
needs_degree = pytest.mark.skipif(
    not HAVE_DEGREE, reason="feature not implemented yet: solve_sweep of examples/maxwell/waveguide_sparams.py has no "
                            "degree parameter")


def FS(mesh, family, degree):
    return R.api("FunctionSpace")(mesh, family=family, degree=degree)


def curl_curl_mass(self, curlE, curlF, E, F):
    return (curlE * curlF).sum() + (E * F).sum()


def source(self, F, f):
    return (f * F).sum()


def curl_curl(self, curlE, curlF):
    return (curlE * curlF).sum()


# ======================================================================================
# curl-curl + mass
# ======================================================================================
def maxwell_errors(mesh, k):
    D = mesh.entities.dim
    V = FS(mesh, "N1curl", k)
    sol = R.MaxwellSolution(D)
    asm = R.form_class([R.sfield("E", "F")], forward=curl_curl_mass, forward_vector=source).from_spaces({"E": V})
    assert asm.quadrature_order == R.positive_default(D, 2 * k)
    E, Q = mesh.entities.n_cell, asm.n_quadrature
    K = asm()
    b = asm.assemble_vector(quadrature_data={"f": sol.f(asm.x.reshape(-1, D)).reshape(E, Q, D)})
    lay = asm.layout
    cond = Condenser(lay.boundary_mask("E"), lay.cat({"E": V.interpolate(sol.E)}))
    K_, b_ = cond(K, b)
    u = cond.recover(K_.solve(b_))
    rule = R.own_rule(D, k + 4)
    return (R.error_norm(mesh, "N1curl", k, V.cell_dofs, u, sol.E, rule),
            R.error_norm(mesh, "N1curl", k, V.cell_dofs, u, sol.curl, rule, key="der"))


#: (D, k, curved) -> the two grids (k x k squares / k^3 cubes) of the rate
MAXWELL = {(2, 2, False): (4, 8), (2, 3, False): (3, 6), (3, 2, False): (2, 4), (3, 3, False): (2, 3),
           (2, 2, True): (4, 8), (3, 2, True): (2, 4)}


# catches (3.4, test 6): curl-curl or mass blocks of degree k >= 2 that are wrong in any way that matters for the
# solution (face or cell DOFs misplaced or misoriented, a wrong basis, tangential data imposed on the wrong DOFs of the
# closure): the error of the solution (validation catalog M-1) does not decrease at the rate k in L2 and in the curl
# (first kind: no extra order in L2) between two sheared unit grids, straight (k = 2, 3) and smoothly warped P2 (k = 2,
# the default rule of the assembler). Measured with my mock (job 4073279), L2 / curl rates: 2-D k = 2 1.97 / 1.99,
# k = 3 3.10 / 3.02; 3-D k = 2 1.93 / 1.95, k = 3 (2^3 -> 3^3) 2.97 / 2.93; warped k = 2: 2-D 2.02 / 1.99, 3-D 1.91 /
# 1.94. The discrete solution does not depend on the basis of the space, so a correct implementation gives these
# numbers to round-off; interval (k - 0.4, k + 0.8)
@pytest.mark.parametrize("D, k, curved", list(MAXWELL))
def test_curl_curl_mass_converges_at_order_k(D, k, curved):
    levels = MAXWELL[D, k, curved]
    errors = []
    for level, n in enumerate(levels):
        mesh = R.unit_grid(D, n, seed=600 + 10 * D + level, kind="sheared", order=2 if curved else 1,
                           curved="warp" if curved else False)
        errors.append(maxwell_errors(mesh, k))
    factor = levels[1] / levels[0]
    r0 = R.rate(errors[0][0], errors[1][0], factor)
    r1 = R.rate(errors[0][1], errors[1][1], factor)
    print("[measure] curl-curl + mass D=%d k=%d curved=%s grids %s: L2 %.3e -> %.3e (rate %.2f), curl %.3e -> %.3e "
          "(rate %.2f)" % (D, k, curved, levels, errors[0][0], errors[1][0], r0, errors[0][1], errors[1][1], r1))
    assert k - 0.4 < r0 < k + 0.8, "L2 rate %.2f, expected %d" % (r0, k)
    assert k - 0.4 < r1 < k + 0.8, "curl rate %.2f, expected %d" % (r1, k)


# ======================================================================================
# cavity eigenvalues
# ======================================================================================
def cavity(mesh, k):
    """(eigenvalues / pi^2 after the zero ones, number of zero eigenvalues) of K x = lambda M x on the free DOFs."""
    V = FS(mesh, "N1curl", k)
    asm = R.form_class([R.sfield("E", "F")], forward=curl_curl).from_spaces({"E": V})
    K = R.dense(asm())
    M = R.dense(asm(func=lambda E, F: (E * F).sum()))
    free = ~asm.layout.boundary_mask("E").cpu()
    lam = np.sort(scipy.linalg.eigh(K[free][:, free].numpy(), M[free][:, free].numpy(), eigvals_only=True))
    zeros = int((np.abs(lam) < 1e-8 * np.abs(lam).max()).sum())
    return lam[zeros:] / math.pi ** 2, zeros


#: (D, k) -> the two grids of the rate
CAVITY = {(2, 2): (6, 12), (2, 3): (4, 8), (3, 2): (2, 4), (3, 3): (2, 3)}
#: the eigenvalues the rate is measured on (the lowest ones: the higher modes are not yet asymptotic on these grids)
RATE_MODES = {2: 5, 3: 3}


# catches (3.4, test 6): curl-curl or mass blocks of degree k >= 2 with spurious modes or a wrong scale (an orientation
# error of face DOFs, a wrong Piola map, a mass matrix of another basis): the first eigenvalues of the rotated unit
# square (1, 1, 2, 4, 4, 5, 5, 8) pi^2 / cube (2, 2, 2, 3, 3) pi^2 are found after exactly as many zero eigenvalues as
# the gradient space has, and the lowest ones (1, 1, 2, 4, 4 / 2, 2, 2) converge at the rate 2k. Measured with my mock
# (job 4073279): 2-D k = 2 (6 -> 12) 3.96, k = 3 (4 -> 8) 5.90; 3-D k = 2 (2^3 -> 4^3) 3.78, k = 3 (2^3 -> 3^3) 5.85
# (over all eight / five eigenvalues the higher modes are not yet asymptotic: 2.94 and 3.37 at k = 2 on the first
# grids tried); interval (2k - 0.7, 2k + 1.5); the largest dense eigenproblem has 2457 free DOFs
@pytest.mark.parametrize("D, k", list(CAVITY))
def test_cavity_eigenvalues_converge_at_order_2k(D, k):
    levels = CAVITY[D, k]
    count = 8 if D == 2 else 5
    expected = np.array(R.cavity_eigenvalues(D, count), dtype=float)
    rel = []
    for level, n in enumerate(levels):
        mesh = R.unit_grid(D, n, seed=650 + 10 * D + level, kind="rotated")
        lam, zeros = cavity(mesh, k)
        ent = mesh.entities
        verts, edges, faces = R.closure(ent, ent.boundary_facets)
        nv, ne = ent.n_vertex - len(verts), ent.n_edge - len(edges)
        nf = (ent.n_face - len(faces)) if D == 3 else ent.n_cell
        assert zeros == nv + (k - 1) * ne + math.comb(k - 1, 2) * nf + \
            (math.comb(k - 1, 3) * ent.n_cell if D == 3 else 0), "zero eigenvalues %d" % zeros
        assert bool((lam[:count] > 0.5).all())
        rel.append(np.abs(lam[:count] - expected) / expected)
    factor = levels[1] / levels[0]
    low = RATE_MODES[D]
    rate = math.log(rel[0][:low].max() / rel[1][:low].max()) / math.log(factor)
    each = np.log(rel[0] / rel[1]) / math.log(factor)
    print("[measure] cavity D=%d k=%d grids %s: max relative error of the lowest %d eigenvalues %.3e -> %.3e (rate "
          "%.2f); per eigenvalue: coarse %s, fine %s, rates %s"
          % (D, k, levels, low, rel[0][:low].max(), rel[1][:low].max(), rate, rel[0].tolist(), rel[1].tolist(),
             each.tolist()))
    assert 2 * k - 0.7 < rate < 2 * k + 1.5, "eigenvalue rate %.2f, expected %d" % (rate, 2 * k)
    assert rel[1].max() < 1e-2, rel[1].tolist()


# ======================================================================================
# mixed Poisson with RT_k x DG_{k-1}
# ======================================================================================
def mixed_poisson(self, u, v, divu, divv, p, q):
    return (u * v).sum() - p * divv + divu * q


def mixed_source(self, q, f):
    return f * q


def solve_mixed(mesh, k, f_fn):
    D = mesh.entities.dim
    VU, VP = FS(mesh, "RT", k), FS(mesh, "DG", k - 1)
    asm = R.form_class([R.sfield("u", "v"), R.sfield("p", "q")], forward=mixed_poisson,
                       forward_vector=mixed_source).from_spaces({"u": VU, "p": VP})
    assert asm.quadrature_order == R.positive_default(D, 2 * k)
    E, Q = mesh.entities.n_cell, asm.n_quadrature
    K = asm()
    b = asm.assemble_vector(quadrature_data={"f": f_fn(asm.x.reshape(-1, D)).reshape(E, Q)})
    A = K.to_scipy_coo().tocsc()
    x = torch.tensor(scipy.sparse.linalg.spsolve(A, b.detach().cpu().numpy()), dtype=DT)
    assert float(torch.tensor(A @ x.numpy() - b.numpy()).abs().max()) < 1e-9 * max(1.0, float(b.abs().max()))
    parts = asm.layout.split(x)
    return VU, VP, parts["u"], parts["p"], asm


def conservation(mesh, k, VU, VP, uh, f_fn, order):
    """Per cell and DG basis function q_i: sum_q JxW (div u_h - f) q_i and the scale sum_q JxW |f q_i|, at the
    points of the library rule of ``order`` (the assembler's), with my own geometry, RT and DG tables."""
    D = mesh.entities.dim
    rule = R.library_rule(D, order)
    t = R.tables(mesh, "RT", k, rule)
    q = R.tables(mesh, "DG", k - 1, rule)["value"]                                  # [E, Q, nb_dg]
    div = R.field_tables(t["der"], uh, VU.cell_dofs)                                # [E, Q]
    f = f_fn(t["x"].reshape(-1, D)).reshape(div.shape)
    return (torch.einsum("eq,eq,eqi->ei", t["JxW"], div - f, q),
            torch.einsum("eq,eq,eqi->ei", t["JxW"].abs(), f.abs(), q.abs()))


#: (D, k) -> the two grids of the rate
MIXED = {(2, 2): (4, 8), (2, 3): (4, 8), (3, 2): (2, 4), (3, 3): (2, 3)}


# catches (3.4, 3.5, test 6): RT_k x DG_{k-1} blocks of degree k >= 2 with a wrong sign, orientation or scale (face
# DOFs, cell DOFs, the divergence), wrong offsets: no convergence at the rate k of u and p (L2, validation catalog M-5)
# between two sheared unit grids, and the discrete divergence not conservative: int_K (div u_h - f) q = 0 for every DG
# basis function q of every cell under the assembler's rule. Measured with my mock (job 4073279), u / p rates: 2-D
# k = 2 1.99 / 1.98, k = 3 3.00 / 2.98; 3-D k = 2 1.92 / 1.87, k = 3 (2^3 -> 3^3) 2.90 / 2.82 (basis-independent, see
# the curl-curl test); interval (k - 0.4, k + 0.8)
@pytest.mark.parametrize("D, k", list(MIXED))
def test_mixed_poisson_converges_and_conserves(D, k):
    sol = R.MixedPoissonSolution(D, kind="sheared")
    levels = MIXED[D, k]
    errors = []
    for level, n in enumerate(levels):
        mesh = R.unit_grid(D, n, seed=700 + 10 * D + level, kind="sheared")
        VU, VP, uh, ph, asm = solve_mixed(mesh, k, sol.f)
        rule = R.own_rule(D, k + 4)
        errors.append((R.error_norm(mesh, "RT", k, VU.cell_dofs, uh, sol.u, rule),
                       R.error_norm(mesh, "DG", k - 1, VP.cell_dofs, ph, sol.p, rule)))
        I, scale = conservation(mesh, k, VU, VP, uh, sol.f, asm.quadrature_order)
        close(I, torch.zeros_like(I), rtol=0, atol=1e-10 * float(scale.max()), what="local conservation")
    factor = levels[1] / levels[0]
    ru = R.rate(errors[0][0], errors[1][0], factor)
    rp = R.rate(errors[0][1], errors[1][1], factor)
    print("[measure] mixed Poisson D=%d k=%d grids %s: u %.3e -> %.3e (rate %.2f), p %.3e -> %.3e (rate %.2f)"
          % (D, k, levels, errors[0][0], errors[1][0], ru, errors[0][1], errors[1][1], rp))
    assert k - 0.4 < ru < k + 0.8, "flux rate %.2f" % ru
    assert k - 0.4 < rp < k + 0.8, "pressure rate %.2f" % rp


# catches (3.5, items 9.7, test 6): local conservation lost on curved cells at k = 2 (the contravariant map of face and
# cell functions, DG_1 test functions): sum_q JxW (div u_h - f) q_i = 0 per cell under the assembler's rule
@pytest.mark.parametrize("name", ["tri6c", "tet10c"])
def test_mixed_poisson_conserves_on_curved_cells(name):
    mesh = R.fixture(name)

    def f_fn(x):
        return torch.sin(x[:, 0]) + x[:, 1] ** 2 - 0.3
    VU, VP, uh, ph, asm = solve_mixed(mesh, 2, f_fn)
    I, scale = conservation(mesh, 2, VU, VP, uh, f_fn, asm.quadrature_order)
    close(I, torch.zeros_like(I), rtol=0, atol=1e-10 * float(scale.max()), what="conservation on curved cells")
    x, _ = R.Geometry(mesh).map(R.library_rule(mesh.entities.dim, asm.quadrature_order)[0])
    close(asm.x, x, what="control: asm.x")


# ======================================================================================
# the waveguide example with degree (item 9.4)
# ======================================================================================
A, B, L = 0.02, 0.01, 0.03            # the 3 cm guide of test_waveguide_example.py
PLUG = (0.005, 0.015)
FREQS = [9e9, 10e9, 11e9]
LOSSY = 1.5 - 0.4j
C128 = torch.complex128
WR90 = (22.86e-3, 10.16e-3, 50e-3)
MAIN_PLUG = (10e-3, 30e-3)


def ex():
    return R.example()


_GUIDES = {}


def guide(n, planes=()):
    key = (n, tuple(planes))
    if key not in _GUIDES:
        _GUIDES[key] = ex().box_mesh(A, B, L, n, planes=planes)
    return _GUIDES[key]


def empty_errors(n, degree):
    """[2, 3]: |S11| and |S21 - e^{-i beta1 L}| at the three frequencies on the empty guide."""
    _, E21 = R.plug_sparams(A, L, FREQS)
    S11, S21 = ex().solve_sweep(guide(n), A, B, L, FREQS, degree=degree)
    return torch.stack([S11.detach().abs(), (S21.detach() - E21).abs()])


# catches (item 9.4, test 6): an example that ignores degree, or whose degree-2 solution is not more accurate (the
# mode or the quadrature orders changed with the degree): on the empty 3 cm guide (planes=(): n = 2 and 4 is an exact
# uniform refinement, 2 x 1 x 3 -> 4 x 2 x 6 grid cells), at every frequency, degree 2 has a smaller error than degree 1
# on the same mesh and a higher observed order. Measured with my mock (job 4073279): largest error degree 1 0.345 ->
# 0.064 (order 2.42), degree 2 0.046 -> 0.0039 (order 3.58), per quantity and frequency degree 2 is 7.5 to 206 times
# smaller; required: degree 2 smaller everywhere and an order higher by more than 0.5
@needs_degree
def test_degree_two_beats_degree_one_on_the_empty_guide():
    errs = {(n, d): empty_errors(n, d) for n in (2, 4) for d in (1, 2)}
    rates = {d: torch.log2(errs[2, d] / errs[4, d]) for d in (1, 2)}
    print("[measure] empty 3 cm guide: errors [|S11|, |S21 - exact|] x frequency: %s; rates degree 1 %s, degree 2 %s"
          % ({key: v.tolist() for key, v in errs.items()}, rates[1].tolist(), rates[2].tolist()))
    for n in (2, 4):
        assert bool((errs[n, 2] < errs[n, 1]).all()), "degree 2 not better at n = %d" % n
    r1 = math.log2(float(errs[2, 1].max()) / float(errs[4, 1].max()))
    r2 = math.log2(float(errs[2, 2].max()) / float(errs[4, 2].max()))
    assert r2 > r1 + 0.5, "observed orders: degree 1 %.2f, degree 2 %.2f" % (r1, r2)


# catches (items 9.4, test 6): solve_sweep at degree 2 and 3 that is not the pipeline of 2.3 with N1curl of that degree
# and the default quadrature orders of the assembler and of WavePort (2 degree; another order, the mode or gamma
# changed with the degree, the degree ignored): against my hand-made pipeline at the same degree on the very mesh of
# box_mesh (ports, walls and plug cells by coordinates), lossy plug, three frequencies; agreement to round-off
@needs_degree
@pytest.mark.parametrize("degree", [2, 3])
def test_solve_sweep_of_degree_k_equals_the_hand_made_pipeline(degree):
    mesh = guide(2, PLUG)
    S11, S21 = ex().solve_sweep(mesh, A, B, L, FREQS, eps_r=LOSSY, plug=PLUG, degree=degree)
    H11, H21 = R.hand_made_sweep(mesh, A, B, L, FREQS, eps_r=LOSSY, plug=PLUG, degree=degree)
    D11, D21 = ex().solve_sweep(mesh, A, B, L, FREQS, eps_r=LOSSY, plug=PLUG)
    print("[measure] solve_sweep degree %d vs my hand-made pipeline: %.3e; vs degree 1: %.3e" % (
        degree, float(torch.stack([S11 - H11, S21 - H21]).abs().max()),
        float(torch.stack([S11 - D11, S21 - D21]).abs().max())))
    for S, H in ((S11, H11), (S21, H21)):
        assert isinstance(S, torch.Tensor) and S.dtype == C128 and tuple(S.shape) == (3,)
        close(S, H, rtol=1e-10, atol=1e-10, what="solve_sweep(degree=%d) vs my hand-made pipeline" % degree)
    assert float(torch.stack([S11 - D11, S21 - D21]).abs().max()) > 1e-6, "control: the degree matters"


# catches (items 9.4, 9.7, test 6): a solve_sweep at degree 2 that is not differentiable in eps_r or whose gradient is
# wrong: autograd of sum |S21|^2 + sum Re S11 with respect to a complex eps_r against central differences of
# solve_sweep (step 1e-5, both parts; tolerance 1e-6 relative) and against my hand-made pipeline's gradient (1e-9)
@needs_degree
def test_gradient_through_solve_sweep_of_degree_two():
    mesh = guide(2, PLUG)
    freqs = FREQS[:2]

    def functional(S):
        return (S[1].abs() ** 2).sum() + S[0].real.sum()

    def sweep(e):
        return ex().solve_sweep(mesh, A, B, L, freqs, eps_r=e, plug=PLUG, degree=2)
    eps = torch.tensor(LOSSY, dtype=C128, requires_grad=True)
    g, = torch.autograd.grad(functional(sweep(eps)), eps)
    eps_h = torch.tensor(LOSSY, dtype=C128, requires_grad=True)
    gh, = torch.autograd.grad(functional(R.hand_made_sweep(mesh, A, B, L, freqs, eps_r=eps_h, plug=PLUG, degree=2)),
                              eps_h)
    h = 1e-5
    values = [float(functional(sweep(torch.tensor(LOSSY + s, dtype=C128)))) for s in (h, -h, 1j * h, -1j * h)]
    fd = complex((values[0] - values[1]) / (2 * h), (values[2] - values[3]) / (2 * h))
    print("[measure] d/d eps_r at degree 2: autograd %s, finite differences %s, hand-made %s" % (complex(g), fd,
                                                                                               complex(gh)))
    assert abs(fd) > 1e-3, "control: the functional depends on eps_r"
    close(g, torch.tensor(fd, dtype=C128), rtol=1e-6, atol=1e-6 * abs(fd), what="autograd vs finite differences")
    close(g, gh, rtol=1e-9, atol=1e-9, what="autograd vs my hand-made pipeline")


def numbers_in(text):
    return {int(m) for m in re.findall(r"(?<![\w.])(\d+)(?![\w.])", text)}


def mentions_degree(text, degree):
    """Whether some line names the degree: the word 'degree' followed (spaces, '=', ':' allowed) by the number."""
    return re.search(r"degree\s*[=:]?\s*%d(?!\d)" % degree, text) is not None


def wr90_dofs(n, degree):
    """N1curl DOFs of the two WR-90 meshes of main (empty, plug) counted from mesh.entities and table 2.2."""
    a, b, L_ = WR90
    out = []
    for planes in ((), MAIN_PLUG):
        mesh = ex().box_mesh(a, b, L_, n, planes=planes)
        out.append((R.ho_layout(mesh, "N1curl", degree)[2], mesh.entities.n_edge))
    return out


# catches (item 9.4, test 6): main without degree, with degree in another position or another default, a return value
# of another schema, printing the number of edges instead of the number of DOFs of the space (V.n_dofs = 2 n_edge +
# 2 n_face at degree 2), not printing the degree, or printing it without solving at that degree (the degree-2
# S-parameters at n = 2 must be closer to the analytic ones than those of degree 1); solve_sweep's degree not
# appended last with default 1
@needs_degree
def test_main_with_degree(tmp_path, monkeypatch, capsys):
    module = ex()
    params = list(inspect.signature(module.solve_sweep).parameters.values())
    assert params[-1].name == "degree" and params[-1].default == 1 and params[-2].name == "batch_size"
    params = list(inspect.signature(module.main).parameters.values())
    assert [p.name for p in params] == ["n", "n_freq", "plot", "degree"] and params[-1].default == 1
    monkeypatch.chdir(tmp_path)
    capsys.readouterr()
    out = module.main(n=2, n_freq=2, degree=2)
    text = capsys.readouterr().out
    assert os.listdir(tmp_path) == []
    assert isinstance(out, dict) and set(out) == {"freqs", "empty", "plug"}
    for case in ("empty", "plug"):
        assert set(out[case]) == {"S11", "S21", "S11_ref", "S21_ref"}
        assert all(v.dtype == C128 and tuple(v.shape) == (2,) for v in out[case].values())
    assert mentions_degree(text, 2), "main(degree=2) does not print the degree:\n%s" % text
    found = numbers_in(text)
    for n_dofs, n_edge in wr90_dofs(2, 2):
        assert n_dofs != n_edge
        assert n_dofs in found, "the DOF count %d is not printed:\n%s" % (n_dofs, text)
    capsys.readouterr()
    out1 = module.main(n=2, n_freq=2)
    text = capsys.readouterr().out
    assert mentions_degree(text, 1), "main() does not print the degree 1:\n%s" % text
    for n_dofs, n_edge in wr90_dofs(2, 1):
        assert n_dofs == n_edge and n_dofs in numbers_in(text)
    for case in ("empty", "plug"):
        errors = [max(float((o[case][s] - o[case][s + "_ref"]).abs().max()) for s in ("S11", "S21")) for o in (out, out1)]
        print("[measure] main(n=2), %s: max |S - S_ref| degree 2 %.3e, degree 1 %.3e" % (case, errors[0], errors[1]))
        assert errors[0] < 0.5 * errors[1], "main(degree=2) is not more accurate than degree 1 (%s): %s" % (case, errors)


# catches (item 9.4): degree not validated, validated only after the empty-freqs return or after the other arguments,
# or with another exception: 0, 5, -1, 2.0, 2.5, True, False, "2" and None raise ValueError -- with valid arguments,
# with empty freqs, and together with an invalid eps_r (otherwise a TypeError: "checked before anything else"); main
# too; degree 4 with empty freqs is valid
@needs_degree
def test_invalid_degree():
    solve_sweep = ex().solve_sweep
    mesh = guide(2)
    for degree in (0, 5, -1, 2.0, 2.5, True, False, "2", None):
        with pytest.raises(ValueError):
            solve_sweep(mesh, A, B, L, FREQS[:1], degree=degree)
        with pytest.raises(ValueError):
            solve_sweep(mesh, A, B, L, [], degree=degree)
        with pytest.raises(ValueError):
            solve_sweep(mesh, A, B, L, FREQS[:1], eps_r="1.5", degree=degree)
    with pytest.raises(TypeError):
        solve_sweep(mesh, A, B, L, FREQS[:1], eps_r="1.5", degree=2)            # control: the other check
    S11, S21 = solve_sweep(mesh, A, B, L, [], degree=4)
    assert S11.dtype == C128 and tuple(S11.shape) == (0,) and tuple(S21.shape) == (0,)
    with pytest.raises(ValueError):
        ex().main(n=2, n_freq=2, degree=0)


# catches (item 9.4): the command line without --degree, or one that does not reach main: the script run with --n 2
# --n-freq 2 --degree 2 exits normally and prints the degree and the DOF counts of degree 2
@needs_degree
def test_command_line_degree(tmp_path):
    import tensormesh
    env = dict(os.environ)
    root = os.path.dirname(os.path.dirname(os.path.abspath(tensormesh.__file__)))
    env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run([sys.executable, R.EXAMPLE_FILE, "--n", "2", "--n-freq", "2", "--degree", "2"], cwd=tmp_path,
                          env=env, capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert mentions_degree(proc.stdout, 2), proc.stdout
    found = numbers_in(proc.stdout)
    for n_dofs, _ in wr90_dofs(2, 2):
        assert n_dofs in found, "DOF count %d not printed:\n%s" % (n_dofs, proc.stdout)
