"""Tests of unit 8b, part 4: TEM and quasi-TEM modes of transmission lines (design 3, 16.11): a square coax, a
circular coax on my own extruded annulus, a shielded microstrip with an interior PEC trace (pec=) and a symmetry
plane (natural=).

References (``_port_modes_reference.py``): beta = k0 sqrt(eps_r mu_r) of a TEM mode (exact also discretely: the
discrete harmonic field has kc = 0), Z0 = (eta0 / 2 pi) sqrt(mu_r / eps_r) ln(b / a) of the circular coax, the
closed-form fits of Hammerstad and Jensen for the microstrip (open line, zero thickness; 0.2 % / 0.01 % fits). Z0 of a
computed mode is |V|^2 k0 eta0 / Im N (power-voltage definition: P = Im N / (2 k0 eta0) with N = int e . g over the
cross-section, V the line integral of e_t from one conductor to the other along mesh edges), with my own projection of
the profile onto the trace space and my own evaluation of the field on the path (``_reference.field_at``).

Skipped with "feature not implemented yet: ..." while ``port_modes`` / ``PortModes`` are missing.
"""
import math

import numpy as np
import pytest
import torch

from . import _port_modes_cases as C
from . import _port_modes_reference as PM
from . import _port_norm_reference as PR
from . import _multimode_reference as MR
from . import _reference as R
from ._port_modes_cases import needs_8b
from ._reference import DT

C128 = torch.complex128


def _voltage(mesh, k, X, path):
    """int e_t . dl along the polyline ``path`` [m, 3] (its segments are mesh edges), Gauss rule of k + 2 points."""
    V = C.FS(mesh, "N1curl", k)
    g, gw = np.polynomial.legendre.leggauss(k + 2)
    path = np.asarray(path, dtype=float)
    total = 0j
    for a, b in zip(path[:-1], path[1:]):
        pts = a[None, :] + ((g[:, None] + 1) / 2) * (b - a)[None, :]
        f = R.field_at(mesh, "N1curl", k, V.cell_dofs, X, torch.from_numpy(pts))       # [q, 3]
        total += complex(((f.to(C128) * torch.from_numpy(b - a).to(C128)).sum(-1) * torch.from_numpy(gw / 2)).sum())
    return total


def _z0(lp, path, factor=1.0):
    """|V|^2 k0 eta0 / Im N of mode 0; ``factor`` multiplies N (2 for a half cross-section)."""
    e, g = lp.fields(0)
    N = factor * complex(((e * g).sum(-1) * lp.trace.w).sum())
    V = _voltage(lp.mesh, lp.k, lp.X[:, 0], path)
    return abs(V) ** 2 * lp.k0 * PM.ETA0 / N.imag, N


_SQUARE_REF = {}


def square_coax_z0(eps_r):
    """Z0 = eta0 / (sqrt(eps_r) G) of the square coax with outer / inner side 3, G from my finite differences
    (Richardson-extrapolated at the rate 4/3 from 96, 192, 384 steps; the observed rate is checked)."""
    if "G" not in _SQUARE_REF:
        _SQUARE_REF["G"], _SQUARE_REF["rate"] = PM.square_coax_reference(3, base=32)
    return PM.ETA0 / (math.sqrt(eps_r) * _SQUARE_REF["G"]), _SQUARE_REF["rate"]


def test_reference_square_coax_finite_differences():
    """My finite-difference reference of the square coax converges at the corner rate 4/3."""
    z0, rate = square_coax_z0(2.08)
    print("[measure] square coax reference: Z0 %.6f, observed rate %.3f" % (z0, rate))
    assert abs(rate - 4.0 / 3.0) <= 0.05


@needs_8b
@pytest.mark.parametrize("k", [1, 2])
def test_square_coax_tem_mode(k):
    # catches (3, 16.10): a TEM mode with kc != 0 (constraints of a doubly connected port, the harmonic field lost),
    # kinds not "TEM"; Z0 converging to my finite-difference reference at the rate of the re-entrant corners (4/3)
    Lo, eps_r = 0.012, 2.08
    k0 = PM.k0_of(2e9)
    ref, _ = square_coax_z0(eps_r)
    errs = []
    ns = (3, 6, 12) if k == 1 else (3, 6)
    for n in ns:
        xs = PM.grid(0, Lo, n)
        mesh = MR.cut_guide(xs, xs, PM.grid(0, Lo / n, 1), cutouts=[((Lo / 3, Lo / 3, -1), (2 * Lo / 3, 2 * Lo / 3, 1))])
        E = mesh.entities.n_cell
        lp = C.LayerPort(mesh, "port1", k0, k=k, eps=torch.full((E,), eps_r, dtype=DT), n_modes=1)
        md = lp.modes
        assert md.kinds[0] == "TEM"
        b = complex(C.betas(md)[0])
        assert abs(b - k0 * math.sqrt(eps_r)) <= 1e-10 * k0 * math.sqrt(eps_r)
        path = [(float(x), Lo / 3, 0.0) for x in xs if x <= Lo / 3 * (1 + 1e-12)]       # grid edges up to the corner
        z0, _ = _z0(lp, path)
        errs.append(abs(z0 - ref) / ref)
    rates = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    print("[measure] square coax degree %d: Z0 errors %s, rates %s (reference %.5f)" % (k, errs, rates, ref))
    # job 4095826: degree 1 errors 0.223 0.090 0.036 (rates 1.30 1.33), degree 2 0.036 0.015 (rate 1.24)
    assert rates.min() >= 1.1
    assert errs[-1] <= {1: 0.05, 2: 0.025}[k]


@needs_8b
@pytest.mark.parametrize("k", [1, 2])
def test_circular_coax_tem_mode(k):
    # catches (3, 16.11): beta of the TEM mode off k0 sqrt(eps_r mu_r), Z0 off (eta0 / 2 pi) sqrt(mu_r / eps_r)
    # ln(b / a) beyond the boundary approximation (inscribed polygons) and the discretisation, converging at rate 2
    ra, rb, eps_r, mu_r = 0.003, 0.009, 2.08, 1.0
    k0 = PM.k0_of(3e9)
    exact = PM.coax_z0(ra, rb, eps_r, mu_r)
    errs = []
    for n_r, n_t in ((2, 16), (4, 32)):
        mesh = PM.annulus_mesh(ra, rb, n_r, n_t, length=(rb - ra) / n_r)
        E = mesh.entities.n_cell
        lp = C.LayerPort(mesh, "port1", k0, k=k, eps=torch.full((E,), eps_r, dtype=DT), n_modes=1)
        md = lp.modes
        assert md.kinds[0] == "TEM"
        b = complex(C.betas(md)[0])
        assert abs(b - k0 * math.sqrt(eps_r * mu_r)) <= 1e-10 * k0 * math.sqrt(eps_r)
        path = [(r, 0.0, 0.0) for r in np.linspace(ra, rb, n_r + 1)]
        z0, _ = _z0(lp, path)
        errs.append(abs(z0 - exact) / exact)
        print("[measure] circular coax degree %d (%d x %d): Z0 %.6f exact %.6f rel error %.2e" % (
            k, n_r, n_t, z0, exact, errs[-1]))
    rate = math.log2(errs[0] / errs[1])
    assert rate >= 1.5
    assert errs[1] <= {1: 1.5e-2, 2: 1e-3}[k]


def _microstrip(h, w, eps_r, h0):
    """The half shielded microstrip x in [0, 8h] (symmetry plane x = 0), y in [0, 10h]: substrate eps_r in y < h, a
    zero-thickness strip at y = h for x < w/2 (interior facets); grid lines graded geometrically (ratio 1.5) away
    from the strip edge x = w/2 and from the plane y = h, first cells h0."""
    xs = np.concatenate([PM.graded(w / 2, 0.0, h0, 1.5)[::-1], PM.graded(w / 2, 8 * h, h0, 1.5)[1:]])
    ys = np.concatenate([PM.graded(h, 0.0, h0, 1.5)[::-1], PM.graded(h, 10 * h, h0, 1.5)[1:]])
    mesh = PM.box(xs, ys, PM.grid(0, h / 4, 1))
    eps = torch.where(PM.cells_where(mesh, lambda x, y, z: y < h), eps_r, 1.0).to(DT)
    strip = PM.plane_facet_ids(mesh, 1, h, (0.0, h, -1.0), (w / 2, h, 1.0))
    return mesh, eps, strip, ys


@needs_8b
def test_shielded_microstrip_against_closed_form_fits():
    # catches (3, 9.2, 16.8): pec= on interior facets (the strip) not constrained for e_t and e_z, natural= (the
    # symmetry plane) constrained, materials of the wrong cell. Alumina eps_r = 9.8, w = h, the shield 7.5 h from the
    # strip edge and 9 h above it, quasi-static (k0 h = 0.02). Three graded meshes (first cells 0.08 h, 0.04 h, 0.02 h
    # at the strip edge): eps_eff within 1 % of the Hammerstad-Jensen fit on every mesh (job 4095842: -0.25, -0.54,
    # -0.62 %); Z0 converges slowly (the r^(-1/2) edge field) from below (the discrete capacitance is too large):
    # -4.05, -2.52, -1.83 %, within 2.5 % on the finest mesh and within the 2 % of the fits after Richardson
    # extrapolation at the observed rate (-1.23 %: the shield and the fit)
    h, w, eps_r = 1e-3, 1e-3, 9.8
    k0 = PM.k0_of(1e9)
    ref_eff, ref_z0 = PM.hammerstad_jensen(w / h, eps_r)
    out = []
    for h0 in (0.08 * h, 0.04 * h, 0.02 * h):
        mesh, eps, strip, ys = _microstrip(h, w, eps_r, h0)
        assert len(strip) > 0 and not bool((mesh.entities.facet_cells.cpu()[strip, 1] < 0).any())
        lp = C.LayerPort(mesh, "port1", k0, k=1, eps=eps, pec=strip, natural="xmin", n_modes=1)
        md = lp.modes
        b = complex(C.betas(md)[0])
        eps_eff = (b.real / k0) ** 2
        path = [(0.0, float(y), 0.0) for y in ys[ys <= h * (1 + 1e-12)]]
        z0, N = _z0(lp, path, factor=2.0)
        out.append((eps_eff, z0))
        print("[measure] microstrip h0 %.2f h (%d cells): eps_eff %.5f (HJ %.5f, %.2e) Z0 %.4f (HJ %.4f, %.2e)" % (
            h0 / h, mesh.entities.n_cell // 6, eps_eff, ref_eff, eps_eff / ref_eff - 1, z0, ref_z0, z0 / ref_z0 - 1))
        assert abs(eps_eff / ref_eff - 1) <= 0.01
    z = np.array([o[1] for o in out])
    assert z[0] < z[1] < z[2] < ref_z0 * 1.01
    p = math.log2((z[1] - z[0]) / (z[2] - z[1]))
    z_ext = z[2] + (z[2] - z[1]) / (2 ** p - 1)
    print("[measure] microstrip Z0: observed rate %.2f, extrapolated %.4f (HJ %.4f, %.2e)" % (p, z_ext, ref_z0,
                                                                                         z_ext / ref_z0 - 1))
    assert abs(z[2] / ref_z0 - 1) <= 0.025
    assert abs(z_ext / ref_z0 - 1) <= 0.02
