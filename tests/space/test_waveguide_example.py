"""Tests of the example examples/maxwell/waveguide_sparams.py: ``box_mesh``, ``solve_sweep``, ``analytic`` and
``main``.

Every expected value comes from

* my own S-parameters of the guide (``_reference.plug_sparams``, re-derived; checked in test_reference.py
  against an independent solve of the interface conditions);
* the two-port pipeline written with hand-made integrands on the real SpaceAssembler and SpaceFacetAssembler
  (``_reference.hand_made_sweep``: ports and walls selected by coordinates, my own TE10 profile and plug cells)
  on the very mesh that box_mesh returns -- the discrete reference of solve_sweep, equal to round-off;
* the documented formulas for the grid of box_mesh, and mesh.entities for its facets.

The guides of the solved problems are short (a = 2 cm, b = 1 cm, L = 3 cm, so that every grid count is an
integer: tests avoid Python's round at half-integers) and coarse (n = 4 and 8: 288 and 2304
tetrahedra). Their tolerances were measured with an independent implementation of the feature at exactly these sizes
(values next to each check) and carry a margin of at least 3. The example is loaded the way
tests/assemble/test_helmholtz_example.py loads its own (its directory on sys.path).
"""
import math
import os

import numpy as np
import pytest
import torch

from tensormesh import Mesh

from . import _reference as R
from ._reference import DT, close

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

A, B, L = 0.02, 0.01, 0.03        # nx = n, ny = n / 2, layers l n / a: integers for n = 4, 8
PLUG = (0.005, 0.015)             # off-centre: z1 = 5 mm, L - z2 = 15 mm
FREQS = [9e9, 10e9, 11e9]         # above the TE10 cut-off 7.49 GHz; TE20 and TE01: 14.99 GHz, 12.24 GHz in eps_r 1.5
WR90 = (22.86e-3, 10.16e-3, 50e-3)
LOSSY = 1.5 - 0.4j                # Im eps_r < 0: a passive lossy material
C128 = torch.complex128


def ex():
    if not os.path.isfile(R.EXAMPLE_FILE):
        pytest.fail(f"Missing required example {R.EXAMPLE_FILE}")
    return R.example()


_MESHES = {}


def guide(n, planes=PLUG):
    """box_mesh(A, B, L, n, planes) of the example, cached (read-only: tests that may change a mesh build their own)."""
    key = (n, tuple(planes))
    if key not in _MESHES:
        _MESHES[key] = ex().box_mesh(A, B, L, n, planes=planes)
    return _MESHES[key]


def max_error(S, S_ref):
    return float((S.detach() - S_ref.detach()).abs().max())


# ======================================================================================
# box_mesh
# ======================================================================================
def distinct(values, tol):
    """The distinct values of a 1-D tensor (sorted; values closer than tol are one)."""
    v = torch.sort(values.reshape(-1)).values
    keep = torch.ones(len(v), dtype=torch.bool)
    keep[1:] = (v[1:] - v[:-1]) > tol
    return v[keep]


BOX_CASES = [(A, B, L, 4, ()), (A, B, L, 4, PLUG), (WR90[0], WR90[1], WR90[2], 3, (10e-3, 30e-3)),
             (1.0, 0.3, 2.0, 2, (0.6,)), (1.0, 2.5, 0.7, 2, (0.1, 0.4))]


# catches: a grid that is not the one of the formulas (nx = n, ny = max(1, round(b n / a)),
# every interval between consecutive planes divided into max(1, round(l n / a)) equal layers -- the last case has
# round(0.2) = 0 layers before max), planes not honoured, a split that is not the conforming Kuhn split (6
# tetrahedra per grid cell, each holding the cell's diagonal from its lowest to its highest corner: a split that
# alternates diagonals leaves unmatched facets, which then count as boundary facets), a measure other than a b L,
# side sets that overlap or miss a boundary facet, a wall facet in a port set, a facet off its plane, another dtype
# or device of the points
@pytest.mark.parametrize("args", BOX_CASES)
def test_box_mesh_grid_and_side_sets(args):
    a, b, L_, n, planes = args
    mesh = ex().box_mesh(a, b, L_, n, planes=planes)
    nx, ny, zs = R.box_counts(a, b, L_, n, planes)
    nz = len(zs) - 1
    assert isinstance(mesh, Mesh) and mesh.default_element_type == "tetra"
    cells = mesh.cells["tetra"].cpu().long()
    pts = mesh.points
    assert pts.dtype == DT and pts.device.type == "cpu"
    assert tuple(cells.shape) == (6 * nx * ny * nz, 4), (tuple(cells.shape), nx, ny, nz)
    assert tuple(pts.shape) == ((nx + 1) * (ny + 1) * (nz + 1), 3)
    tol = 1e-9 * max(a, b, L_)
    for axis, expected in ((0, torch.linspace(0, a, nx + 1, dtype=DT)), (1, torch.linspace(0, b, ny + 1, dtype=DT)),
                           (2, torch.tensor(zs, dtype=DT))):
        got = distinct(pts[:, axis].detach(), tol)
        assert len(got) == len(expected), "axis %d: %d grid values, expected %d" % (axis, len(got), len(expected))
        close(got, expected, rtol=0, atol=1e-12, what="grid values along axis %d" % axis)
    X = pts.detach()[cells]                                                     # [E, 4, 3]
    vol6 = torch.linalg.det(X[:, 1:] - X[:, :1]).abs()
    close(vol6.sum() / 6, torch.tensor(a * b * L_, dtype=DT), rtol=1e-12, atol=0, what="the measure a b L")
    assert bool((vol6 > 0).all()), "a degenerate tetrahedron"
    lo, hi = X.min(1).values, X.max(1).values                                   # the corners of each cell's brick
    has_lo = ((X - lo[:, None]).abs().max(-1).values < tol).any(1)
    has_hi = ((X - hi[:, None]).abs().max(-1).values < tol).any(1)
    assert bool((has_lo & has_hi).all()), "a tetrahedron without the diagonal (0,0,0) -> (1,1,1) of its grid cell"
    ent = mesh.entities
    bf = set(ent.boundary_facets.cpu().tolist())
    assert len(bf) == 4 * (nx * ny + nx * nz + ny * nz), "boundary facets %d: the split is not conforming" % len(bf)
    sets = {k: ent.side_set_facets(k).cpu() for k in ("port1", "port2", "pec")}
    p1, p2, pec = (set(v.tolist()) for v in sets.values())
    assert not (p1 & p2) and not (p1 & pec) and not (p2 & pec), "the side sets overlap"
    assert p1 | p2 | pec == bf, "the side sets do not hold every boundary facet"
    assert len(p1) == len(p2) == 2 * nx * ny and len(pec) == 4 * (nx + ny) * nz
    corners = pts.detach()[ent.facets.cpu()]                                    # [n_facet, 3, 3]
    for name, axis, value in (("port1", 2, 0.0), ("port2", 2, L_)):
        c = corners[sets[name]][..., axis]
        assert bool(((c - value).abs() < tol).all()), "a facet of %s off its plane" % name
    c = corners[sets["pec"]]
    on_wall = torch.stack([((c[..., 0] - v).abs() < tol).all(-1) for v in (0.0, a)]
                          + [((c[..., 1] - v).abs() < tol).all(-1) for v in (0.0, b)], -1)
    assert bool((on_wall.sum(-1) == 1).all()), "a pec facet that is not on exactly one wall"
    z = X[..., 2]
    for zp in planes:
        assert bool(((z <= zp + tol).all(1) | (z >= zp - tol).all(1)).all()), "a cell straddles the plane %g" % zp


# catches: the input checks of box_mesh -- a, b, L not positive, n not an integer >= 1 (0, -1,
# 2.0, 1.5, True), a plane at, outside or within 1e-12 L of an end of (0, L), two planes closer than 1e-12 L --
# ValueError; unsorted planes are sorted
def test_box_mesh_errors():
    box_mesh = ex().box_mesh
    for args in ((0.0, B, L, 4), (A, -B, L, 4), (A, B, 0.0, 4), (-A, B, L, 4), (A, B, L, 0), (A, B, L, -1),
                 (A, B, L, 2.0), (A, B, L, 1.5), (A, B, L, True)):
        with pytest.raises(ValueError):
            box_mesh(*args)
    for planes in ((0.0,), (L,), (-0.001,), (L + 0.001,), (0.5e-12 * L,), (L - 0.5e-12 * L,), (0.01, 0.01),
                   (0.01, 0.01 + 1e-15), (0.02, 0.005, 0.02)):
        with pytest.raises(ValueError):
            box_mesh(A, B, L, 4, planes=planes)
    unsorted, ordered = box_mesh(A, B, L, 4, planes=(0.015, 0.005)), guide(4)
    close(distinct(unsorted.points[:, 2], 1e-12), distinct(ordered.points[:, 2], 1e-12), rtol=0, atol=1e-15,
          what="unsorted planes")


# ======================================================================================
# analytic
# ======================================================================================
ANALYTIC_CASES = [dict(), dict(eps_r=1.5, plug=PLUG), dict(eps_r=LOSSY, plug=PLUG), dict(eps_r=2.2, plug=(0.004, 0.009)),
                  dict(eps_r=torch.tensor(1.8 - 0.1j), plug=(0.012, 0.027)), dict(eps_r=0.3, plug=PLUG),
                  dict(eps_r=torch.tensor(2.5, dtype=DT), plug=PLUG)]


# catches: analytic that is not my closed form -- the reference-plane factor of a centred
# plug in S11 (e^{-i beta1 (L - d)} instead of e^{-2 i beta1 z1}: the plugs here are off-centre), c = 3e8, float32
# frequencies (precision and dtype), another branch, eps_r as a Python number or a 0-d tensor (complex64 too), the
# empty guide -- for frequencies as a list, a NumPy array, a float64 and a float32 tensor (the float32 values are
# used as they are, in float64); CPU complex128 tensors [n]
@pytest.mark.parametrize("case", range(len(ANALYTIC_CASES)))
def test_analytic_equals_my_formula(case):
    kwargs = ANALYTIC_CASES[case]
    a, L_ = A, L
    f64 = torch.tensor(FREQS + [8.1e9], dtype=DT)
    for freqs, exact in ((FREQS + [8.1e9], f64), (np.array(FREQS + [8.1e9]), f64), (f64, f64),
                         (f64.float(), f64.float().double())):
        S11, S21 = ex().analytic(a, L_, freqs, **kwargs)
        R11, R21 = R.plug_sparams(a, L_, exact, **kwargs)
        for S, ref, what in ((S11, R11, "S11"), (S21, R21, "S21")):
            assert isinstance(S, torch.Tensor) and S.dtype == C128 and S.device.type == "cpu", (what, type(S))
            assert tuple(S.shape) == (len(exact),)
            close(S, ref, rtol=1e-12, atol=1e-12, what="analytic %s, %s, freqs %s" % (what, kwargs, type(freqs).__name__))
    if "plug" in kwargs:
        z1, z2 = kwargs["plug"]
        assert abs(z1 - (L_ - z2)) > 1e-3, "control: an off-centre plug"


# catches: analytic values that are not lossless for a real eps_r (|S11|^2 + |S21|^2 = 1 for a
# propagating and for an evanescent plug), a lossy plug (Im eps_r < 0) that does not lose power or a gain medium
# (Im eps_r > 0, accepted) that does not gain, the branch Im beta2 > 0 (a thick evanescent plug, eps_r =
# 0.1, d = 10 m at 8 GHz, alpha d > 710, overflows there: finite values with S21 = 0 and |S11| = 1 are required),
# |S21| >= 1 for a thin evanescent plug
def test_analytic_energy_and_branch():
    analytic = ex().analytic
    for eps_r, plug in ((1.5, PLUG), (4.0, (0.002, 0.021)), (0.3, PLUG), (0.05, (0.01, 0.02))):
        S11, S21 = analytic(A, L, FREQS, eps_r=eps_r, plug=plug)
        close(R.power(S11, S21), torch.ones(len(FREQS), dtype=DT), rtol=1e-12, atol=1e-12,
              what="lossless power, eps_r %g" % eps_r)
    S11, S21 = analytic(A, L, FREQS, eps_r=0.3, plug=PLUG)
    assert bool((S21.abs() < 1).all()) and bool((S11.abs() > 0).all())
    S11, S21 = analytic(A, L, FREQS, eps_r=LOSSY, plug=PLUG)
    assert bool((R.power(S11, S21) < 0.95).all()), "a lossy plug: %s" % R.power(S11, S21)
    S11, S21 = analytic(A, L, FREQS, eps_r=1.5 + 0.4j, plug=PLUG)
    assert bool((R.power(S11, S21) > 1.0).all()), "a gain medium: %s" % R.power(S11, S21)
    Lg, plug = 12.0, (1.0, 11.0)
    k0, kc = 2 * math.pi * 8e9 / R.C0, math.pi / A
    assert math.sqrt(kc ** 2 - 0.1 * k0 ** 2) * (plug[1] - plug[0]) > 710, "control: alpha d > 710"
    S11, S21 = analytic(A, Lg, [8e9], eps_r=0.1, plug=plug)
    assert bool(torch.isfinite(torch.view_as_real(S11)).all()) and bool(torch.isfinite(torch.view_as_real(S21)).all())
    close(S21, torch.zeros(1, dtype=C128), rtol=0, atol=1e-300, what="S21 of a thick evanescent plug")
    close(S11.abs(), torch.ones(1, dtype=DT), rtol=1e-12, atol=1e-12, what="|S11| of a thick evanescent plug")


# catches: analytic not differentiable in a tensor eps_r (complex(eps_r) or .item() inside) or with a
# wrong derivative: autograd of sum |S21|^2 and sum Re S11 against central finite differences of analytic (step 1e-6,
# agreement measured 1e-9 relative, tolerance 1e-6), a real and a complex eps_r (both parts of the gradient)
@pytest.mark.parametrize("eps0", [1.5, LOSSY])
def test_analytic_gradient(eps0):
    analytic = ex().analytic
    cplx = isinstance(eps0, complex)
    for functional in (lambda s11, s21: (s21.abs() ** 2).sum(), lambda s11, s21: s11.real.sum()):
        eps = torch.tensor(eps0, dtype=C128 if cplx else DT, requires_grad=True)
        val = functional(*analytic(A, L, FREQS[:2], eps_r=eps, plug=PLUG))
        grad, = torch.autograd.grad(val, eps)
        h = 1e-6

        def at(e):
            return float(functional(*analytic(A, L, FREQS[:2], eps_r=torch.tensor(e, dtype=C128 if cplx else DT),
                                              plug=PLUG)))
        fd_re = (at(eps0 + h) - at(eps0 - h)) / (2 * h)
        expected = complex(fd_re, (at(eps0 + 1j * h) - at(eps0 - 1j * h)) / (2 * h)) if cplx else fd_re
        close(grad, torch.tensor(expected, dtype=C128 if cplx else DT), rtol=1e-6, atol=1e-8,
              what="autograd of analytic vs finite differences")
        assert abs(expected) > 1e-3


# catches: the errors of analytic -- a frequency below, exactly at or within the
# margin of the TE10 cut-off (f <= c / (2a) (1 + 1e-12); just above the margin is accepted), an invalid
# plug (z1 >= z2, z1 <= 0, z2 >= L), a non-0-d eps_r also without a plug, 0-d or 2-D freqs --
# ValueError; an eps_r of another type raises (TypeError or ValueError: the type is not given); empty freqs give
# empty complex128 tensors
def test_analytic_errors():
    analytic = ex().analytic
    fc = R.C0 / (2 * A)
    for freqs in ([7e9], [9e9, 0.9 * fc], [fc], [fc * (1 - 1e-12)], [fc * (1 + 0.5e-12)]):
        with pytest.raises(ValueError):
            analytic(A, L, freqs)
        with pytest.raises(ValueError):
            analytic(A, L, freqs, eps_r=1.5, plug=PLUG)
    S11, S21 = analytic(A, L, [fc * (1 + 1e-9)])
    assert bool(torch.isfinite(torch.view_as_real(S21)).all()) and abs(float(S21.abs()) - 1.0) < 1e-12
    for plug in ((0.015, 0.005), (0.01, 0.01), (0.0, 0.01), (-0.001, 0.01), (0.01, L), (0.01, L + 0.01)):
        with pytest.raises(ValueError):
            analytic(A, L, FREQS, eps_r=1.5, plug=plug)
    for eps_r in (torch.ones(2), torch.ones(1), torch.ones(1, 1)):
        with pytest.raises(ValueError):
            analytic(A, L, FREQS, eps_r=eps_r, plug=PLUG)
        with pytest.raises(ValueError):
            analytic(A, L, FREQS, eps_r=eps_r)
    for eps_r in ("1.5", [1.5]):
        with pytest.raises((TypeError, ValueError)):
            analytic(A, L, FREQS, eps_r=eps_r)
        with pytest.raises((TypeError, ValueError)):
            analytic(A, L, FREQS, eps_r=eps_r, plug=PLUG)
    for freqs in (torch.tensor(9e9, dtype=DT), torch.ones(2, 2, dtype=DT) * 9e9, np.array(9e9)):
        with pytest.raises(ValueError):
            analytic(A, L, freqs)
    S11, S21 = analytic(A, L, [], eps_r=1.5, plug=PLUG)
    assert S11.dtype == C128 and tuple(S11.shape) == (0,) and S21.dtype == C128 and tuple(S21.shape) == (0,)


# ======================================================================================
# solve_sweep: the discrete problem
# ======================================================================================
# catches: solve_sweep that is not the two-port pipeline on the mesh it is given -- the plug cells chosen
# wrongly (e.g. the layers that touch a plane of the slab), eps_r on the whole guide, the opposite loss sign
# (conj(eps_r)), gamma = i k0 instead of i beta1, a source without the factor 2 or at both ports, the TE10 profile
# with another sign or scale at one port, ports or walls from wrong side sets: against my hand-made pipeline on
# the very mesh of box_mesh (ports, walls and plug cells selected by coordinates), empty, real and lossy plug,
# three frequencies; CPU complex128 [n]; agreement to round-off (measured with an independent implementation: 2e-15;
# tolerance 1e-10)
@pytest.mark.parametrize("case", ["empty", "real", "lossy"])
def test_solve_sweep_equals_the_hand_made_pipeline(case):
    kwargs = {"empty": {}, "real": dict(eps_r=1.5, plug=PLUG), "lossy": dict(eps_r=LOSSY, plug=PLUG)}[case]
    mesh = guide(4)
    S11, S21 = ex().solve_sweep(mesh, A, B, L, FREQS, **kwargs)
    H11, H21 = R.hand_made_sweep(mesh, A, B, L, FREQS, **kwargs)
    print("[measure] solve_sweep vs my hand-made pipeline (%s): %.3e" % (
        case, max(max_error(S11, H11), max_error(S21, H21))))
    for S, H, what in ((S11, H11, "S11"), (S21, H21, "S21")):
        assert isinstance(S, torch.Tensor) and S.dtype == C128 and S.device.type == "cpu" and tuple(S.shape) == (3,)
        close(S, H, rtol=1e-10, atol=1e-10, what="solve_sweep %s (%s) vs my hand-made pipeline" % (what, case))


def per_frequency_rates(coarse, fine):
    """Observed orders log2(e_coarse / e_fine) per quantity and frequency ([quantity, frequency])."""
    return torch.log2(coarse / fine)


# catches: an empty guide whose S-parameters do not converge (a port that does not
# absorb TE10, gamma = i k0, a source with another factor, a read-out that is not normalised): |S11| and
# |S21 - e^{-i beta1 L}| at least halve from n = 4 to n = 8 at every frequency (rate >= 1 for every quantity). The
# geometry is one where this step is monotone (on the 50 mm WR-90 guide the S21 error does not halve from
# n = 6 to 12). Measured with an independent implementation: rates 1.96 to 2.05 for 4 -> 8 and 1.98 to 2.00 for
# 8 -> 16 at every frequency; |S11| 5.1e-2 -> 1.28e-2, |S21 - e^{-i beta1 L}| 6.4e-2 -> 1.6e-2 at most;
# |S11|^2 + |S21|^2 <= 1 + 1e-10
def test_empty_guide_converges():
    errors = []
    _, E21 = R.plug_sparams(A, L, FREQS)
    for n in (4, 8):
        S11, S21 = ex().solve_sweep(guide(n, ()), A, B, L, FREQS)
        assert bool((R.power(S11, S21) <= 1 + 1e-10).all()), "power %s" % R.power(S11, S21)
        errors.append(torch.stack([S11.detach().abs(), (S21.detach() - E21).abs()]))
    rates = per_frequency_rates(*errors)
    print("[measure] empty guide: errors [|S11|, |S21 - exact|] x frequency at n = 4: %s, n = 8: %s, rates %s"
          % (errors[0].tolist(), errors[1].tolist(), rates.tolist()))
    assert bool((errors[1] <= 0.5 * errors[0]).all()), "an error that does not halve: rates %s" % rates.tolist()


# catches: a plug whose S-parameters do not converge to the analytic ones (plug cells
# wrong, eps_r misplaced, the loss sign, reference planes of a centred plug): off-centre plug, a real and a lossy
# eps_r, three frequencies, n = 4 and 8 (a monotone step): |S11 - S11_analytic| and |S21 - S21_analytic|
# at least halve at every frequency and are below 8e-2 at n = 8 (measured with an independent implementation: rates
# 2.00 to 2.16 for 4 -> 8 and 1.98 to 2.02 for 8 -> 16 at every frequency; max 1.00e-1 -> 2.38e-2 real, 9.2e-2 ->
# 2.24e-2 lossy); for the lossy plug |S11|^2 + |S21|^2 approaches the analytic power sum (0.45 to 0.54, well below 1):
# the largest difference decreases and is below 8e-2 at n = 8 (measured 9.1e-2 -> 2.3e-2); for the real one the
# discrete power is <= 1 + 1e-10
@pytest.mark.parametrize("eps_r", [1.5, LOSSY])
def test_plug_converges(eps_r):
    R11, R21 = R.plug_sparams(A, L, FREQS, eps_r=eps_r, plug=PLUG)
    errors, powers = [], []
    for n in (4, 8):
        S11, S21 = ex().solve_sweep(guide(n), A, B, L, FREQS, eps_r=eps_r, plug=PLUG)
        errors.append(torch.stack([(S11.detach() - R11).abs(), (S21.detach() - R21).abs()]))
        powers.append(float((R.power(S11, S21) - R.power(R11, R21)).abs().max()))
        if isinstance(eps_r, float):
            assert bool((R.power(S11, S21) <= 1 + 1e-10).all())
    rates = per_frequency_rates(*errors)
    print("[measure] plug eps_r %s: |S - S_analytic| [S11, S21] x frequency at n = 4: %s, n = 8: %s, rates %s; power "
          "differences %s; analytic power %s" % (eps_r, errors[0].tolist(), errors[1].tolist(), rates.tolist(), powers,
                                                 R.power(R11, R21).tolist()))
    assert bool((errors[1] <= 0.5 * errors[0]).all()), "an error that does not halve: rates %s" % rates.tolist()
    assert float(errors[1].max()) < 8e-2, errors[1].tolist()
    if not isinstance(eps_r, float):
        assert bool((R.power(R11, R21) < 0.6).all()), "control: the analytic power is well below 1"
        assert powers[1] < powers[0] and powers[1] < 8e-2, powers


# catches: the errors of solve_sweep -- planes of the plug that cut cells (a mesh
# without them), a frequency below, exactly at or within the margin of the cut-off (f <= c / (2a) (1 + 1e-12)), an
# invalid plug (z1 >= z2, z1 <= 0, z2 >= L), a non-0-d eps_r with and without a plug, 0-d or 2-D freqs
# -- ValueError; an eps_r of another type raises (TypeError or ValueError: the type is not given)
def test_solve_sweep_errors():
    solve_sweep = ex().solve_sweep
    plain = guide(4, ())
    for plug in ((0.006, 0.015), (0.005, 0.0149)):
        with pytest.raises(ValueError):
            solve_sweep(plain, A, B, L, FREQS[:1], eps_r=1.5, plug=plug)
    fc = R.C0 / (2 * A)
    for freqs in ([7e9], [9e9, 0.9 * fc], [fc], [fc * (1 - 1e-12)], [fc * (1 + 0.5e-12)]):
        with pytest.raises(ValueError):
            solve_sweep(plain, A, B, L, freqs)
    for plug in ((0.015, 0.005), (0.01, 0.01), (0.0, 0.01), (0.01, L), (-0.005, 0.01)):
        with pytest.raises(ValueError):
            solve_sweep(plain, A, B, L, FREQS[:1], eps_r=1.5, plug=plug)
    for eps_r in (torch.ones(2), torch.ones(1, 1)):
        with pytest.raises(ValueError):
            solve_sweep(guide(4), A, B, L, FREQS[:1], eps_r=eps_r, plug=PLUG)
        with pytest.raises(ValueError):
            solve_sweep(plain, A, B, L, FREQS[:1], eps_r=eps_r)
    for eps_r in ("1.5", [1.5]):
        with pytest.raises((TypeError, ValueError)):
            solve_sweep(plain, A, B, L, FREQS[:1], eps_r=eps_r)
    for freqs in (torch.tensor(9e9, dtype=DT), torch.ones(2, 2, dtype=DT) * 9e9):
        with pytest.raises(ValueError):
            solve_sweep(plain, A, B, L, freqs)


# catches: batch_size ignored or misused in a way that changes the results (batch_size = 7 must
# equal -1 to round-off), eps_r used without a plug (plug=None gives the results of eps_r = 1 and carries no gradient
# of a tensor eps_r), freqs as a list, a NumPy array or a float32 tensor (float64 inside, complex128 out), empty freqs
# (empty complex128 results)
def test_solve_sweep_options():
    solve_sweep = ex().solve_sweep
    mesh = guide(4)
    S11, S21 = solve_sweep(mesh, A, B, L, FREQS, eps_r=LOSSY, plug=PLUG)
    T11, T21 = solve_sweep(mesh, A, B, L, FREQS, eps_r=LOSSY, plug=PLUG, batch_size=7)
    close(torch.stack([T11, T21]), torch.stack([S11, S21]), rtol=1e-11, atol=1e-11, what="batch_size 7 vs -1")
    E11, E21 = solve_sweep(mesh, A, B, L, FREQS)
    eps = torch.tensor(3.0 - 1.0j, dtype=C128, requires_grad=True)
    N11, N21 = solve_sweep(mesh, A, B, L, FREQS, eps_r=eps)
    close(torch.stack([N11, N21]), torch.stack([E11, E21]), rtol=1e-13, atol=1e-13, what="plug=None ignores eps_r")
    assert not N11.requires_grad and not N21.requires_grad, "plug=None: the results carry a gradient of eps_r"
    assert float((S11 - E11).abs().max()) > 1e-2, "control: the plug matters"
    f32 = torch.tensor(FREQS, dtype=torch.float32)
    for freqs, exact in ((np.array(FREQS), FREQS), (torch.tensor(FREQS, dtype=DT), FREQS), (f32, f32.double())):
        F11, F21 = solve_sweep(mesh, A, B, L, freqs, eps_r=1.5, plug=PLUG)
        G11, G21 = solve_sweep(mesh, A, B, L, list(torch.as_tensor(exact, dtype=DT).tolist()), eps_r=1.5, plug=PLUG)
        assert F11.dtype == C128 and F21.dtype == C128
        close(torch.stack([F11, F21]), torch.stack([G11, G21]), rtol=1e-12, atol=1e-12,
              what="freqs as %s" % type(freqs).__name__)
    Z11, Z21 = solve_sweep(mesh, A, B, L, [], eps_r=1.5, plug=PLUG)
    assert Z11.dtype == C128 and tuple(Z11.shape) == (0,) and Z21.dtype == C128 and tuple(Z21.shape) == (0,)


FUNCTIONALS = {"sum |S21|^2": lambda s11, s21: (s21.abs() ** 2).sum(), "sum Re S11": lambda s11, s21: s11.real.sum()}


def gradients(sweep, eps0, dtype):
    """{label: d functional / d eps_r} by autograd through ``sweep(eps_r)``, for both functionals (one sweep)."""
    eps = torch.tensor(eps0, dtype=dtype, requires_grad=True)
    S = sweep(eps)
    out = {}
    for label, functional in FUNCTIONALS.items():
        out[label], = torch.autograd.grad(functional(*S), eps, retain_graph=True)
    return out


def central_differences(sweep, eps0, dtype, h):
    """{label: central difference of the functional along Re eps_r (and Im eps_r for a complex eps_r)}, as the
    gradient PyTorch reports: d/d Re + i d/d Im."""
    cplx = dtype.is_complex
    steps = [h, -h] + ([1j * h, -1j * h] if cplx else [])
    values = [sweep(torch.tensor(eps0 + s, dtype=dtype)) for s in steps]
    out = {}
    for label, functional in FUNCTIONALS.items():
        v = [float(functional(*S)) for S in values]
        fd = (v[0] - v[1]) / (2 * h)
        out[label] = complex(fd, (v[2] - v[3]) / (2 * h)) if cplx else fd
    return out


# catches: a solve_sweep that is not differentiable in eps_r (a detached eps_r, an eps_r
# taken as a Python number) or whose gradient is wrong: a real and a complex eps_r (both parts of the gradient), of
# sum_f |S21|^2 over two frequencies and of sum_f Re S11; at n = 4 against central finite differences of solve_sweep
# itself (step 1e-5; measured with an independent implementation: 2.5e-10 relative at most; tolerance 1e-6) and the
# gradient of my hand-made pipeline (measured 1e-16; tolerance 1e-9); at n = 8 against central differences of the
# analytic S-parameters (loose: the discrete and the continuous derivatives differ by the discretisation error; measured
# relative differences 8.1e-2, 2.5e-2 (real eps_r) and 1.4e-2, 7.0e-2 (lossy); tolerance 0.3)
@pytest.mark.parametrize("eps0", [1.5, LOSSY])
def test_gradient_through_solve_sweep(eps0):
    solve_sweep = ex().solve_sweep
    dtype = C128 if isinstance(eps0, complex) else DT
    freqs = FREQS[:2]
    coarse, fine = guide(4), guide(8)
    grad4 = gradients(lambda e: solve_sweep(coarse, A, B, L, freqs, eps_r=e, plug=PLUG), eps0, dtype)
    hand4 = gradients(lambda e: R.hand_made_sweep(coarse, A, B, L, freqs, eps_r=e, plug=PLUG), eps0, dtype)
    fd4 = central_differences(lambda e: solve_sweep(coarse, A, B, L, freqs, eps_r=e, plug=PLUG), eps0, dtype, 1e-5)
    grad8 = gradients(lambda e: solve_sweep(fine, A, B, L, freqs, eps_r=e, plug=PLUG), eps0, dtype)
    exact = central_differences(lambda e: R.plug_sparams(A, L, freqs, eps_r=e, plug=PLUG), eps0, dtype, 1e-6)
    for label in FUNCTIONALS:
        print("[measure] %s, eps_r %s: autograd n = 4 %s, finite differences n = 4 %s, hand-made %s; autograd n = 8 %s, "
              "analytic %s (relative difference %.3e)"
              % (label, eps0, complex(grad4[label]), fd4[label], complex(hand4[label]), complex(grad8[label]),
                 exact[label], abs(complex(grad8[label]) - complex(exact[label])) / abs(complex(exact[label]))))
        assert grad4[label].dtype == dtype
        close(grad4[label], hand4[label], rtol=1e-9, atol=1e-9, what="%s: my hand-made pipeline's gradient" % label)
        fd = torch.tensor(fd4[label], dtype=dtype)
        close(grad4[label], fd, rtol=1e-6, atol=1e-6 * max(1.0, abs(fd4[label])),
              what="%s: finite differences of solve_sweep" % label)
        assert abs(complex(grad8[label]) - complex(exact[label])) <= 0.3 * abs(complex(exact[label])), \
            "%s: autograd at n = 8 %s vs the analytic derivative %s" % (label, complex(grad8[label]), exact[label])
        assert abs(complex(exact[label])) > 1e-2, "control: the functional depends on eps_r"


# ======================================================================================
# main
# ======================================================================================
def test_waveguide_check(monkeypatch, capsys):
    module = ex()
    assert module.check()
    assert "cutoff" in capsys.readouterr().out

    # A bad reference at just one frequency must fail the whole check.
    analytic = module.analytic

    def nonfinite(*args, **kwargs):
        s11, s21 = analytic(*args, **kwargs)
        s11[0] = complex(float("nan"), 0.0)
        return s11, s21

    monkeypatch.setattr(module, "analytic", nonfinite)
    assert not module.check()
    assert "FAIL" in capsys.readouterr().out


def test_waveguide_reports_missing_gradient(capsys):
    with torch.no_grad():
        assert not ex().check()
    output = capsys.readouterr().out
    assert "FAIL" in output and "missing derivative" in output and "cutoff" in output


# catches: main that does not run, returns another schema (keys, nesting, CPU float64 frequencies
# linspace(8e9, 10e9, n_freq), CPU complex128 [n_freq] tensors), _ref values that are not analytic's (my closed form:
# WR-90, L = 50 mm, the plug eps_r 1.5 in (10 mm, 30 mm)), computed values far from them (at n = 6, measured with an
# independent implementation: empty 2.5e-2, plug 5.0e-2; tolerance 0.15), a figure or any file written without plot (the
# working directory stays empty and the example's directory unchanged)
def test_main_runs_and_returns_the_schema(tmp_path, monkeypatch):
    module = ex()
    monkeypatch.chdir(tmp_path)
    before = sorted(f for f in os.listdir(R.EXAMPLE_DIR) if f != "__pycache__")
    out = module.main(n=6, n_freq=2)
    assert os.listdir(tmp_path) == [], "main wrote %s without plot" % os.listdir(tmp_path)
    assert sorted(f for f in os.listdir(R.EXAMPLE_DIR) if f != "__pycache__") == before
    assert isinstance(out, dict) and set(out) == {"freqs", "empty", "plug"}, out.keys()
    f = out["freqs"]
    assert isinstance(f, torch.Tensor) and f.dtype == DT and f.device.type == "cpu"
    close(f, torch.linspace(8e9, 10e9, 2, dtype=DT), rtol=0, atol=0, what="freqs")
    a, b, L_ = WR90
    for case, kwargs in (("empty", {}), ("plug", dict(eps_r=1.5, plug=(10e-3, 30e-3)))):
        d = out[case]
        assert isinstance(d, dict) and set(d) == {"S11", "S21", "S11_ref", "S21_ref"}, (case, d.keys())
        for key, value in d.items():
            assert isinstance(value, torch.Tensor) and value.dtype == C128 and value.device.type == "cpu", (case, key)
            assert tuple(value.shape) == (2,) and bool(torch.isfinite(torch.view_as_real(value)).all()), (case, key)
        R11, R21 = R.plug_sparams(a, L_, f, **kwargs)
        close(d["S11_ref"], R11, rtol=1e-12, atol=1e-12, what="%s S11_ref" % case)
        close(d["S21_ref"], R21, rtol=1e-12, atol=1e-12, what="%s S21_ref" % case)
        err = max(max_error(d["S11"], R11), max_error(d["S21"], R21))
        print("[measure] main(n=6), %s: max |S - S_ref| = %.3e" % (case, err))
        assert err < 0.15, (case, err)


# catches: plot= that writes no figure (matplotlib with the Agg backend, only when plot is given)
def test_main_writes_the_figure(tmp_path):
    pytest.importorskip("matplotlib")
    target = tmp_path / "s.png"
    ex().main(n=2, n_freq=2, plot=target)
    assert target.exists() and target.stat().st_size > 0


# ======================================================================================
# CUDA (guarded)
# ======================================================================================
# catches: device="cuda" that moves or modifies the mesh, results that differ from the
# CPU results beyond round-off, the gradient with respect to eps_r lost on the move of A and b to the CPU
@needs_cuda
def test_solve_sweep_on_cuda():
    module = ex()
    mesh = module.box_mesh(A, B, L, 4, planes=PLUG)
    points, before = mesh.points, mesh.points.detach().clone()
    eps = torch.tensor(LOSSY, dtype=C128, requires_grad=True)
    S11, S21 = module.solve_sweep(mesh, A, B, L, FREQS[:2], eps_r=eps, plug=PLUG, device="cuda")
    assert mesh.points is points and mesh.points.device.type == "cpu" and torch.equal(mesh.points, before)
    assert mesh.cells["tetra"].device.type == "cpu"
    assert S11.device.type == "cpu" and S11.dtype == C128 and S21.device.type == "cpu"
    g, = torch.autograd.grad((S21.abs() ** 2).sum() + S11.real.sum(), eps)
    eps_c = torch.tensor(LOSSY, dtype=C128, requires_grad=True)
    C11, C21 = module.solve_sweep(mesh, A, B, L, FREQS[:2], eps_r=eps_c, plug=PLUG)
    g_c, = torch.autograd.grad((C21.abs() ** 2).sum() + C11.real.sum(), eps_c)
    close(torch.stack([S11, S21]), torch.stack([C11, C21]), rtol=1e-10, atol=1e-10, what="device='cuda' vs CPU")
    close(g, g_c, rtol=1e-8, atol=1e-8, what="the gradient through device='cuda'")
