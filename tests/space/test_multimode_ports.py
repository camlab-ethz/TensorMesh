"""Tests of multi-mode wave ports with analytic profiles (``rectangular_modes``, ``MultiModeWavePort``) and bordered
port systems (``PortSystem``).

Every expected value comes from my own references, never from the feature:

* ``_multimode_reference.py``: the TE / TM profiles, kc, norm hints and admittances; my
  mode enumeration (ties within 1e-12: TE before TM, then (m, n)); my dense multi-mode port
  (per-mode rim classification intersected over the modes, T over the port's DOFs, c_k, m_k, G, the
  equilibrated G^ and W_F = C^_F G^^-1/2 by my own eigendecomposition); my own bordered solve (corner -1/d) and the
  S-parameters (principal roots of gamma + 0j);
* ``_port_norm_reference.py``: guides from connectivity, the rim classification, the sparse bordered
  rank-one reference of one mode (the empty-guide criterion);
* ``_mode_matching.py``: my mode matching of the thick iris and the H-plane step (tests in
  ``test_multimode_obstacles.py``);
* finite differences of the feature itself for the gradients.

Meshes: the short guide (a = 2 cm, b = 1 cm, h = a / n; degree 1 at n = 4, 8 and degree 2 at n = 2, 4), the
half guide with a magnetic wall, boxes one and two cells wide, a square guide, a graded and a warped guide; all from
connectivity.

Tolerances: identities to round-off (stated with each check); measured quantities were measured with an independent
implementation of the feature at exactly these sizes (on the CPU; the ``[measure]`` lines print them). They are fixed by
the discrete problem, which any correct implementation reproduces to round-off (that implementation equals my
independent dense reference to 1e-13), so the stated margins (1.3 to 3) cover platform round-off only; each bound also
sits well inside the gap to the defect it targets (stated with each check).

Skipped with "feature not implemented yet: ..." while ``tensormesh.space.ports`` lacks ``MultiModeWavePort``,
``PortSystem`` or ``rectangular_modes``; once they exist every failure fails. The self-tests of my references run
always.

API points the documentation leaves open, as these tests read them: mode names in error
messages are matched loosely (``TE20``, ``TE_20``, ``TE(2, 0)``, ``TE_{2,0}``); a scaled profile is made with
``dataclasses.replace`` (or ``_replace``) of a ``PortMode``; ``mode_slices`` is a sequence of slices in port order
(a dict keyed by port, or a method, is accepted); a differentiable remainder is a callable returning a 0-d complex
tensor.
"""
import cmath
import dataclasses
import importlib
import math
import pickle
import re

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

from . import _multimode_reference as MR
from . import _port_norm_reference as PR
from . import _reference as R
from ._reference import DT

C128 = torch.complex128


# ======================================================================================
# the guard and the API
# ======================================================================================
def _have_8a():
    try:
        ports = importlib.import_module("tensormesh.space.ports")
    except ModuleNotFoundError as error:
        if error.name in ("tensormesh", "tensormesh.space", "tensormesh.space.ports"):
            return False
        raise                                   # a broken import inside the module must fail, not skip
    return all(hasattr(ports, name) for name in ("MultiModeWavePort", "PortSystem", "rectangular_modes"))


HAVE_8A = _have_8a()
needs_8a = pytest.mark.skipif(
    not HAVE_8A, reason="feature not implemented yet: tensormesh.space.ports has no MultiModeWavePort, PortSystem "
                        "and rectangular_modes")


def api(name):
    ports = importlib.import_module("tensormesh.space.ports")
    if not hasattr(ports, name):
        pytest.fail("tensormesh.space.ports does not define %r" % name)
    return getattr(ports, name)


def MMWP(*args, **kwargs):
    return api("MultiModeWavePort")(*args, **kwargs)


def PS(*args, **kwargs):
    return api("PortSystem")(*args, **kwargs)


def WP(*args, **kwargs):
    from tensormesh.space import WavePort
    return WavePort(*args, **kwargs)


def modes_of(a, b, n=12, corner=(0.0, 0.0, 0.0), kinds=("TE", "TM")):
    return api("rectangular_modes")(corner, (a, 0.0, 0.0), (0.0, b, 0.0), n, kinds=kinds)


def pick(modes, *names):
    """The modes named like "TE10" (single-digit indices) from a list of PortMode."""
    out = []
    for name in names:
        kind, m, n = name[:2], int(name[2]), int(name[3])
        found = [md for md in modes if md.kind == kind and tuple(md.index) == (m, n)]
        assert len(found) == 1, "mode %s not in the list" % name
        out.append(found[0])
    return out


def names_mode(message, name):
    """Whether an error message names the mode ``name`` ("TE20"), in any of the forms TE20, TE_20, TE(2, 0),
    TE_{2,0}, TE 2,0 (the form is not fixed)."""
    kind, m, n = name[:2], name[2], name[3]
    pattern = r"%s[_\s]*[\(\{\[]?\s*%s\s*,?\s*%s(?!\d)" % (kind, m, n)
    return re.search(pattern, message) is not None


class _Scaled:
    """A picklable profile s * e (the profile-scaling invariance)."""

    def __init__(self, profile, s):
        self.profile, self.s = profile, s

    def __call__(self, x):
        return self.s * self.profile(x)


def scaled(mode, s):
    """``mode`` with the profile s e and the norm hint s^2 m (a PortMode is an immutable record)."""
    new, hint = _Scaled(mode.profile, s), mode.norm_hint * s * s
    if dataclasses.is_dataclass(mode):
        return dataclasses.replace(mode, profile=new, norm_hint=hint)
    if hasattr(mode, "_replace"):
        return mode._replace(profile=new, norm_hint=hint)
    pytest.fail("cannot make a PortMode with a scaled profile: it is neither a dataclass nor a NamedTuple")


def slices_of(system):
    ms = system.mode_slices
    ms = ms() if callable(ms) else ms
    if isinstance(ms, dict):
        ms = [ms[p] for p in system_ports(system)]
    return list(ms)


_PORTS = {}


def system_ports(system):
    return _PORTS[id(system)]


def make_system(S, ports):
    system = PS(S, ports)
    _PORTS[id(system)] = list(ports)
    return system


def scipy_solve(mask):
    """solve(A, rhs) for PortSystem.sparameters: x = 0 on ``mask``, SciPy's LU on the rest (any rhs [n] or [n, M])."""
    def solve(A, rhs):
        n = A.shape[0]
        Asp = sp.coo_matrix((A.values.detach().cpu().numpy(), (A.row_indices.cpu().numpy(),
                                                               A.col_indices.cpu().numpy())), shape=(n, n)).tocsr()
        free = ~mask.cpu().numpy()
        r = rhs.detach().cpu().to(C128).numpy()
        x = np.zeros(r.shape, dtype=np.complex128)
        x[free] = spla.splu(Asp[free][:, free].tocsc()).solve(r[free])
        return torch.from_numpy(x)
    return solve


def dense_of(A):
    """A SparseMatrix as a dense complex128 numpy array (duplicates summed)."""
    n = A.shape[0]
    out = np.zeros((n, A.shape[1]), dtype=np.complex128)
    np.add.at(out, (A.row_indices.cpu().numpy(), A.col_indices.cpu().numpy()),
              A.values.detach().cpu().to(C128).numpy())
    return out


def close(actual, expected, **kwargs):
    def double(value):
        if isinstance(value, complex):
            return torch.tensor(value, dtype=C128)
        if isinstance(value, (float, int)) and not isinstance(value, bool):
            return torch.tensor(value, dtype=DT)
        if isinstance(value, np.ndarray):
            return torch.from_numpy(value)
        return value
    R.close(double(actual), double(expected), **kwargs)


def random_complex(seed, *shape):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=gen, dtype=DT) + 1j * torch.randn(*shape, generator=gen, dtype=DT)


# ======================================================================================
# set-ups (cached, read-only)
# ======================================================================================
class Setup:
    """A mesh with side sets port1, port2, pec (and magnetic), its N1curl space of degree k, the volume assembler,
    S = int curl E . curl F and M = int eps E . F (hand-made integrands), the pec mask of the Condenser."""

    def __init__(self, mesh, k, eps_cell=None, g=None):
        self.mesh, self.k, self.g = mesh, k, g
        self.V = R.api("FunctionSpace")(mesh, family="N1curl", degree=k)
        self.vol, self.S, self.M = PR.volume(self.V, eps_cell)
        self.N = self.V.n_dofs
        self.pec = self.vol.layout.boundary_mask("E", selector="pec").cpu()

    def facets(self, name):
        return self.mesh.entities.side_set_facets(name).cpu()

    def A(self, k0):
        return self.S - (k0 * k0) * self.M


_SETUPS = {}


def guide(n, k, length=PR.L, kind="empty"):
    """The short guide a = 2 cm, b = 1 cm (h = a / n): "empty", "half" (x in [0, a/2], magnetic wall at
    a/2), "block" (an asymmetric dielectric block eps 2.5 in x < a/2, y < b/2, L/3 < z < 2L/3), "graded" (the x
    grid graded, x = a (s + 0.35 sin(pi s) / pi), the same at every z) or "warped" (the graded warp: port2
    graded, port1 not, so the two port meshes are not congruent; shuffled numbering)."""
    key = (n, k, length, kind)
    if key not in _SETUPS:
        if kind == "empty":
            g = PR.guide(n, length=length)
            _SETUPS[key] = Setup(g.mesh, k, g=g)
        elif kind == "half":
            g = PR.guide(n, half=True, length=length)
            _SETUPS[key] = Setup(g.mesh, k, g=g)
        elif kind == "block":
            g = PR.guide(n, length=length, planes=(length / 3, 2 * length / 3))
            X = g.mesh.points.detach().cpu().to(DT)[g.mesh.cells["tetra"].cpu().long()].mean(1)
            inside = (X[:, 0] < PR.A / 2) & (X[:, 1] < PR.B / 2) & (X[:, 2] > length / 3) & (X[:, 2] < 2 * length / 3)
            _SETUPS[key] = Setup(g.mesh, k, eps_cell=1.0 + 1.5 * inside.to(DT), g=g)
        elif kind == "graded":
            s = np.linspace(0, 1, n + 1)
            xs = PR.A * (s + 0.35 * np.sin(np.pi * s) / np.pi)
            g = PR.Guide(xs, PR.axis(0.0, PR.B, (), PR.A / n), PR.axis(0.0, length, (), PR.A / n))
            _SETUPS[key] = Setup(g.mesh, k, g=g)
        elif kind == "warped":
            g = PR.guide(n, length=length, warp=PR.graded_warp(), seed=800 + n)
            _SETUPS[key] = Setup(g.mesh, k, g=g)
        else:
            raise KeyError(kind)
    return _SETUPS[key]


def one_cell_box(ny=3, warp=None):
    """A box one cell wide along x (a = 2 cm), ny cells along b = 1 cm, length a / 2 per cell along z."""
    g = PR.Guide([0.0, PR.A], np.linspace(0.0, PR.B, ny + 1), PR.axis(0.0, PR.L, (), PR.A), warp=warp)
    return Setup(g.mesh, 1, g=g)


def full_modes(n=12, corner=(0.0, 0.0, 0.0), a=PR.A, b=PR.B):
    return modes_of(a, b, n, corner)


def port_pair(st, names, remainder=0.0, length=None, **kwargs):
    """Ports "port1" (z = 0) and "port2" (z = L) with the same modes of the full rectangle a x b (corner at z = 0;
    the profiles do not depend on z)."""
    modes = pick(full_modes(), *names)
    return [MMWP(st.vol, name, modes, remainder=remainder, **kwargs) for name in ("port1", "port2")], modes


def refs_of(st, modes, dirichlet=None):
    return [MR.PortRef(st.V, st.facets(name), [md.profile for md in modes], dirichlet=dirichlet)
            for name in ("port1", "port2")]


def my_gammas(modes, k0, eps=1.0, mu=1.0):
    return [MR.gamma_of(md.kind, k0, md.kc, eps, mu) for md in modes]


def feature_sparams(st, ports, k0, A=None):
    system = make_system(st.S, ports)
    A = st.A(k0) if A is None else A
    S_par = system.sparameters(A, k0, scipy_solve(system.mask(st.pec)))
    return S_par.detach().cpu().to(C128).numpy(), system


# ======================================================================================
# rectangular_modes
# ======================================================================================
FRAMES = [((0.0, 0.0, 0.0), (0.02, 0.0, 0.0), (0.0, 0.01, 0.0)),
          ((0.003, -0.01, 0.2), (0.012, 0.0, 0.016), (0.0, 0.015, 0.0)),            # a = b = 2 cm, tilted
          ((0.1, 0.2, -0.3), (0.0, 0.0, -0.025), (0.0, 0.009, 0.0))]


def _frame_ab(frame):
    corner, u, v = frame
    return float(np.linalg.norm(u)), float(np.linalg.norm(v))


# catches: TE profiles that are not those of rectangular_te, TM profiles of another scale or sign (the
# exact formula), a wrong kc, a norm_hint that is not the integral of |e|^2 (my composite Gauss rule on the
# rectangle) or not its closed form, profiles that are not orthogonal (TE11 against TM11 included) or not
# tangential to the rectangle, profiles that do not pickle, a PortMode that is not immutable
@needs_8a
@pytest.mark.parametrize("frame", FRAMES, ids=["xy", "tilted", "yz"])
def test_rectangular_modes_profiles_and_norms(frame):
    from tensormesh.space import rectangular_te
    corner, u, v = frame
    a, b = _frame_ab(frame)
    modes = api("rectangular_modes")(corner, u, v, 10)
    assert type(modes) is list and len(modes) == 10
    x, w = MR.rectangle_rule(corner, u, v)
    normal = torch.tensor(np.cross(u, v) / (a * b), dtype=DT)
    gen = torch.Generator().manual_seed(5)
    pts = torch.tensor(corner, dtype=DT) + torch.rand(7, 1, generator=gen, dtype=DT) * torch.tensor(u, dtype=DT) \
        + torch.rand(7, 1, generator=gen, dtype=DT) * torch.tensor(v, dtype=DT)
    values = []
    for md in modes:
        kind, (m, n) = md.kind, tuple(md.index)
        assert kind in ("TE", "TM")
        close(md.kc, MR.kc_of(m, n, a, b), rtol=1e-13, atol=0, what="kc of %s%d%d" % (kind, m, n))
        mine = MR.profile(kind, m, n, corner, u, v)
        close(md.profile(pts), mine(pts), rtol=1e-12, atol=1e-12, what="profile of %s%d%d" % (kind, m, n))
        if kind == "TE":
            te, kc = rectangular_te(m, n, corner, u, v)
            close(md.profile(pts), te(pts), rtol=1e-13, atol=1e-13, what="TE%d%d equals rectangular_te" % (m, n))
        e = md.profile(x)
        close((e * normal).sum(-1), torch.zeros(len(x), dtype=DT), rtol=0, atol=1e-12, what="tangential")
        quad = float((w * (e * e).sum(-1)).sum())
        close(md.norm_hint, MR.norm_hint(kind, m, n, a, b), rtol=1e-12, atol=0, what="norm_hint closed form")
        close(md.norm_hint, quad, rtol=1e-11, atol=0, what="norm_hint against my quadrature")
        values.append(e)
        again = pickle.loads(pickle.dumps(md.profile))
        close(again(pts), md.profile(pts), rtol=0, atol=0, what="pickled profile")
        with pytest.raises((AttributeError, TypeError)):
            md.kc = 1.0
    gram = torch.stack([torch.stack([(w * (ei * ej).sum(-1)).sum() for ej in values]) for ei in values])
    scale = torch.sqrt(torch.diagonal(gram))
    off = (gram / scale[:, None] / scale[None, :]) - torch.eye(len(values), dtype=DT)
    print("[measure] %s: largest |cos| between distinct profiles %.2e" % (frame, float(off.abs().max())))
    assert float(off.abs().max()) <= 1e-12, "distinct profiles are not orthogonal"


# catches: an order that is not by kc, ties (relative 1e-12) not broken by TE before TM then (m, n)
# (a = b: TE10 / TE01 and the TE11 / TM11 pairs; a = 2 b: TE01 / TE20 coincide), kinds not honoured (TE only, TM
# only, the order of kinds irrelevant), TM with m or n zero, TE00, a result that is not a plain list
@needs_8a
@pytest.mark.parametrize("ab", [(0.02, 0.01), (0.015, 0.015), (0.02286, 0.01016), (0.01, 0.03)])
def test_rectangular_modes_order_and_ties(ab):
    a, b = ab
    for kinds in (("TE", "TM"), ["TM", "TE"], ("TE",), ("TM",)):
        modes = api("rectangular_modes")((0.0, 0.0, 0.0), (a, 0.0, 0.0), (0.0, b, 0.0), 14, kinds=kinds)
        assert type(modes) is list
        got = [(md.kind, tuple(md.index)) for md in modes]
        mine = [(kind, (m, n)) for kind, m, n, kc in MR.my_modes(a, b, 14, kinds=tuple(kinds))]
        assert got == mine, "order of %s with kinds %s:\n%s\nexpected\n%s" % (ab, kinds, got, mine)


# catches: kinds as a bare string (TypeError), repeated or unknown kinds, an empty kinds, n_modes < 1
# or not an integer, edge vectors that are zero or not orthogonal (ValueError as rectangular_te)
@needs_8a
def test_rectangular_modes_errors():
    rm = api("rectangular_modes")
    c, u, v = (0.0, 0.0, 0.0), (0.02, 0.0, 0.0), (0.0, 0.01, 0.0)
    with pytest.raises(TypeError):
        rm(c, u, v, 3, kinds="TE")
    with pytest.raises(TypeError):
        rm(c, u, v, 3, kinds="TM")
    for kinds in (("TE", "TE"), ("TE", "TX"), ()):
        with pytest.raises(ValueError):
            rm(c, u, v, 3, kinds=kinds)
    with pytest.raises(ValueError):
        rm(c, u, v, 0)
    with pytest.raises((TypeError, ValueError)):
        rm(c, u, v, 2.5)
    with pytest.raises((TypeError, ValueError)):
        rm(c, u, v, True)
    with pytest.raises(ValueError):
        rm(c, (0.0, 0.0, 0.0), v, 3)
    with pytest.raises(ValueError):
        rm(c, u, (0.001, 0.01, 0.0), 3)


# ======================================================================================
# admittances
# ======================================================================================
# catches: gamma of the wrong branch or form (TE i beta / mu, TM i k0^2 eps / beta), a real k0 that is
# not accepted as a 0-d tensor or that loses its gradient, propagating not Re beta^2 > 0, remainder_gamma of 0.0,
# "first", a complex number and a callable; lossless signs (propagating Im gamma > 0, evanescent TE > 0, TM < 0)
@needs_8a
@pytest.mark.parametrize("material", [(1.0, 1.0), (2.2, 1.3), (2.2 - 0.3j, 1.0), (1.5, 1.2 - 0.1j)])
def test_admittances(material):
    eps, mu = material
    st = guide(4, 1)
    modes = pick(full_modes(), "TE10", "TE20", "TE11", "TM11", "TE01")
    for f in (9e9, 18e9):
        k0 = MR.k0_of(f)
        for rem in (0.0, "first", 1.5 - 2.0j, lambda k: 0.5 + 0.25j * k / k0):
            port = MMWP(st.vol, "port1", modes, eps=eps, mu=mu, remainder=rem)
            g = port.gamma(k0)
            assert tuple(g.shape) == (5,) and g.is_complex()
            mine = torch.tensor(my_gammas(modes, k0, eps, mu), dtype=C128)
            close(g, mine, rtol=1e-12, atol=0, what="gamma(k0) %s at %.0e" % (material, f))
            z = [complex(eps) * complex(mu) * k0 * k0 - md.kc ** 2 for md in modes]
            assert port.propagating(k0).tolist() == [zz.real > 0 for zz in z]
            expected = {0.0: 0.0, "first": complex(mine[0]), 1.5 - 2.0j: 1.5 - 2.0j}.get(rem) if not callable(rem) \
                else 0.5 + 0.25j
            close(torch.as_tensor(port.remainder_gamma(k0)).to(C128).reshape(()),
                  torch.tensor(expected, dtype=C128), rtol=1e-13, atol=1e-300, what="remainder_gamma")
            if material == (1.0, 1.0) and rem == 0.0:
                for md, gg, zz in zip(modes, g.tolist(), z):
                    if zz.real > 0:
                        assert abs(gg.real) <= 1e-14 * abs(gg) and gg.imag > 0, (md.kind, md.index, gg)
                    elif md.kind == "TE":
                        assert abs(gg.imag) <= 1e-14 * abs(gg) and gg.real > 0, (md.kind, md.index, gg)
                    else:
                        assert abs(gg.imag) <= 1e-14 * abs(gg) and gg.real < 0, (md.kind, md.index, gg)
    # k0 as a differentiable 0-d tensor: d gamma / d k0 against my derivative of the closed forms
    port = MMWP(st.vol, "port1", modes, eps=eps, mu=mu)
    k0 = torch.tensor(MR.k0_of(18e9), dtype=DT, requires_grad=True)
    g = port.gamma(k0)
    grads = [torch.autograd.grad(g[i].real, k0, retain_graph=True)[0] for i in range(5)]
    h = 1e-5 * float(k0)
    for i, md in enumerate(modes):
        fd = (MR.gamma_of(md.kind, float(k0) + h, md.kc, eps, mu) - MR.gamma_of(md.kind, float(k0) - h, md.kc,
                                                                                    eps, mu)) / (2 * h)
        close(grads[i], fd.real, rtol=1e-7, atol=1e-9 * abs(fd), what="d Re gamma / d k0 of %s" % md.kind)


# catches: a lossless double-negative medium (real eps, mu < 0) whose propagating modes take the root of the wave that
# comes in through the port (Im gamma < 0: an active port) instead of the backward wave beta < 0, the limit of the
# passive lossy medium (Im eps, Im mu < 0) and the sign port_modes takes; the evanescent modes keep decaying
@needs_8a
@pytest.mark.parametrize("material", [(-1.0, -1.0), (-2.2, -1.3), (-2.2 + 0j, -1.3 + 0j),
                                      (torch.tensor(-2.2, dtype=DT), -1.3)])
def test_a_lossless_double_negative_medium_gets_the_backward_wave(material):
    eps, mu = material
    e, m = complex(eps).real, complex(mu).real
    st = guide(4, 1)
    modes = pick(full_modes(), "TE10", "TE20", "TE11", "TM11", "TE01")
    for f in (9e9, 18e9):                       # TE11, TM11 evanescent at 9 GHz for eps mu = 2.86, propagating at 18
        k0 = MR.k0_of(f)
        g = MMWP(st.vol, "port1", modes, eps=eps, mu=mu).gamma(k0)
        mine = []
        for md in modes:
            b2 = e * m * k0 * k0 - md.kc ** 2
            beta = -math.sqrt(b2) if b2 > 0 else -1j * math.sqrt(-b2)        # the backward wave, or the decay
            mine.append(1j * beta / m if md.kind == "TE" else 1j * k0 * k0 * e / beta)
            if b2 > 0:
                assert mine[-1].imag > 0                                        # my closed forms absorb
        what = "gamma(k0) of eps = %s, mu = %s at %.0e" % (eps, mu, f)
        close(g, torch.tensor(mine, dtype=C128), rtol=1e-12, atol=0, what=what)
        # the passive limit (my reference's branch is unambiguous for a lossy medium): loss 1e-9 moves gamma by at
        # most 2e-8 relative here (TE20 at 9 GHz, the closest to its cut-off), the defect by 2
        lossy = [MR.gamma_of(md.kind, k0, md.kc, e - 1e-9j, m - 1e-9j) for md in modes]
        close(g, torch.tensor(lossy, dtype=C128), rtol=1e-6, atol=0, what=what + " against its passive limit")
        for md, gg in zip(modes, g.tolist()):
            if e * m * k0 * k0 > md.kc ** 2:
                assert abs(gg.real) <= 1e-14 * abs(gg) and gg.imag > 0, (md.kind, md.index, f, gg)


# catches: S-parameters through a lossless double-negative medium with the phase of a guide of positive eps and mu (the
# root of the wave that comes in through the port): through the guide filled with eps = -2, mu = -1, ports in that
# medium, they are those of the passive lossy medium in the limit (loss 1e-9) and the complex conjugates of those of
# eps = 2, mu = 1 (the system is minus the conjugate of that one); TE10 propagates without loss, and its transmission
# has the phase of the backward wave exp(+i |beta| L) to the discretisation error
@needs_8a
def test_scattering_through_a_double_negative_guide():
    from tensormesh.sparse import SparseMatrix
    st = guide(4, 1)
    modes = pick(full_modes(), "TE10", "TE20")                  # at 10 GHz for eps mu = 2: TE10 propagates, TE20 decays
    k0 = MR.k0_of(10e9)

    def sparams(eps, mu):
        ports = [MMWP(st.vol, name, modes, eps=eps, mu=mu) for name in ("port1", "port2")]
        A = SparseMatrix(st.S.values / mu - (k0 * k0 * eps) * st.M.values, st.S.row_indices, st.S.col_indices,
                         tuple(st.S.shape))
        return feature_sparams(st, ports, k0, A=A)[0]

    dng = sparams(-2.0, -1.0)
    close(dng, sparams(-2.0 - 1e-9j, -1.0 - 1e-9j), rtol=1e-7, atol=0, what="S against the passive limit")
    close(dng, sparams(2.0, 1.0).conj(), rtol=1e-12, atol=0, what="S against the mirror medium eps = 2, mu = 1")
    block = dng[np.ix_([0, 2], [0, 2])]                                       # TE10 at port1 and at port2
    close(block.conj().T @ block, np.eye(2, dtype=np.complex128), rtol=0, atol=1e-12, what="the TE10 block is lossless")
    beta = -math.sqrt(2 * k0 * k0 - modes[0].kc ** 2)                        # the backward wave
    off = cmath.phase(dng[2, 0] / cmath.exp(-1j * beta * PR.L))
    assert abs(off) < 0.3, "S21 of TE10 is %s, %.3f rad off the backward wave" % (dng[2, 0], off)


# catches: no ValueError when a TM mode is exactly at cut-off (beta = 0), and sparameters that do not raise
# when some N_k = gamma_k is zero (a TE mode exactly at cut-off); k0 that is not real positive is refused
@needs_8a
def test_cut_off_errors():
    st = guide(4, 1)
    modes = pick(full_modes(), "TE10", "TM11")
    port = MMWP(st.vol, "port1", modes)
    with pytest.raises(ValueError):
        port.gamma(float(modes[1].kc))
    assert torch.isfinite(torch.view_as_real(port.gamma(float(modes[1].kc) * 1.001))).all()
    for bad in (-1.0, 0.0):
        with pytest.raises(ValueError):
            port.gamma(bad)
    with pytest.raises((TypeError, ValueError)):
        port.gamma(1.0 + 1.0j)
    te = pick(full_modes(), "TE10", "TE20")
    ports = [MMWP(st.vol, name, te) for name in ("port1", "port2")]
    k0 = float(te[1].kc)                                  # TE20 exactly at cut-off: gamma = 0
    assert complex(ports[0].gamma(k0)[1]) == 0
    system = make_system(st.S, ports)
    with pytest.raises(ValueError):
        system.sparameters(st.A(k0), k0, scipy_solve(system.mask(st.pec)))


# catches: the dropped remainder "next" accepted; a remainder that is neither "first", a number nor a callable
@needs_8a
def test_remainder_arguments():
    st = guide(4, 1)
    modes = pick(full_modes(), "TE10", "TE20")
    with pytest.raises(ValueError):
        MMWP(st.vol, "port1", modes, remainder="next")
    with pytest.raises((TypeError, ValueError)):
        MMWP(st.vol, "port1", modes, remainder="none")
    with pytest.raises((TypeError, ValueError)):
        MMWP(st.vol, "port1", modes, remainder=[1.0])
    with pytest.raises((TypeError, ValueError)):
        MMWP(st.vol, "port1", [])
    port = MMWP(st.vol, "port1", modes)
    close(torch.as_tensor(port.remainder_gamma(MR.k0_of(9e9))).to(C128).reshape(()), torch.tensor(0j, dtype=C128),
          rtol=0, atol=0, what="default remainder 0.0")


# ======================================================================================
# the discrete modes, dense W_F^T T_FF^-1 W_F = I
# ======================================================================================
FIVE = ("TE10", "TE01", "TE20", "TE11", "TM11")
CASES = [(1, 4), (1, 8), (2, 2), (2, 4)]
IDS = ["k1-n4", "k1-n8", "k2-n2", "k2-n4"]


# catches: analytic norms (W = C_F / sqrt(m)), dropped off-diagonals of G (G_TE11,TM11 != 0
# on a uniform guide with a != b), un-equilibrated Loewdin, a Cholesky factor, a projection over the wrong DOFs:
# the port's columns must be T-orthonormal (dense W_F^T T_FF^-1 W_F = I with my T_FF, to round-off), zero outside
# my F, and equal to my equilibrated Loewdin W; gram = my G, profile_norms = my m, dirichlet = my rim (the PEC rim)
@needs_8a
@pytest.mark.parametrize("k, n", CASES, ids=IDS)
def test_columns_are_the_orthonormal_discrete_modes(k, n):
    st = guide(n, k)
    modes = pick(full_modes(), *FIVE)
    for name in ("port1", "port2"):
        port = MMWP(st.vol, name, modes)
        ref = MR.PortRef(st.V, st.facets(name), [md.profile for md in modes])
        W = port.columns
        assert isinstance(W, torch.Tensor) and tuple(W.shape) == (st.N, 5) and W.dtype == DT
        defect, outside = MR.orthonormality_defect(W, ref)
        off = np.abs(ref.Ghat - np.eye(5)).max()
        print("[measure] %s k=%d n=%d: |W^T T^-1 W - I| %.1e, |Ghat - I| %.2e, delta %s" % (
            name, k, n, defect, off, np.array2string(ref.delta(), precision=3)))
        assert off > 1e-6, "control: G has non-zero off-diagonals here"
        assert defect <= 1e-11 and outside == 0.0, "W_F^T T_FF^-1 W_F - I: %.2e, |W| outside F %.2e" % (defect,
                                                                                                         outside)
        close(W, torch.from_numpy(ref.W), rtol=1e-9, atol=1e-10, what="columns = my W = C^_F G^^-1/2")
        close(port.gram, torch.from_numpy(ref.G), rtol=1e-10, atol=1e-14, what="gram = C_F^T T_FF^-1 C_F")
        close(port.profile_norms, torch.from_numpy(ref.m), rtol=1e-11, atol=0, what="profile_norms = m_k")
        d = port.dirichlet
        assert d.dtype == torch.bool and tuple(d.shape) == (st.N,)
        assert torch.equal(d.cpu(), ref.D), "dirichlet: %d DOFs, mine %d" % (int(d.sum()), int(ref.D.sum()))
        assert torch.equal(ref.D, PR.port_dofs(st.V, st.facets(name)) & st.pec), "control: the PEC rim"


# ======================================================================================
# K = 1 with remainder="first" equals WavePort
# ======================================================================================
# catches: K = 1, remainder="first" not equal to WavePort -- the matrix (A_vol + gamma T on S's
# index tensors, no border unknown), the S-parameters (the general formula, also between non-congruent ports of the
# graded guide), the source (WavePort.source(gamma, a / sqrt(m_P)) on F, zero on the port's Dirichlet DOFs) and the
# amplitudes (sqrt(m_P) WavePort.amplitude(E), for any complex E, batched)
@needs_8a
@pytest.mark.parametrize("k, n, kind", [(1, 4, "empty"), (2, 2, "empty"), (1, 4, "warped"), (1, 4, "block")])
def test_k1_first_equals_waveport(k, n, kind):
    st = guide(n, k, kind=kind)
    te10 = pick(full_modes(), "TE10")
    ports = [MMWP(st.vol, name, te10, remainder="first") for name in ("port1", "port2")]
    singles = [WP(st.vol, name, te10[0].profile) for name in ("port1", "port2")]
    system = make_system(st.S, ports)
    for f in (9e9, 11e9):
        k0 = MR.k0_of(f)
        g = complex(MR.gamma_of("TE", k0, te10[0].kc))
        A = system.matrix(st.A(k0), k0)
        assert tuple(A.shape) == (st.N, st.N), "K = 1 with 'first' has no border unknown"
        assert A.has_same_layout(st.S), "K' = 0: the matrix stays on S's index tensors"
        ref = st.A(k0) + singles[0].matrix(g, like=st.S) + singles[1].matrix(g, like=st.S)
        close(dense_of(A), dense_of(ref), rtol=1e-12, atol=1e-12, what="matrix = A_vol + gamma (T_1 + T_2)")
        S_par = system.sparameters(st.A(k0), k0, scipy_solve(system.mask(st.pec)))
        E = PR.condensed_solve(ref, singles[0].source(g), st.pec)
        t1, t2 = complex(singles[0].amplitude(E)), complex(singles[1].amplitude(E))
        mp = [float(s.norm) for s in singles]
        S11, S21 = t1 - 1, math.sqrt(mp[1] / mp[0]) * t2
        close(S_par[0, 0], S11, rtol=1e-9, atol=1e-11, what="S11 = WavePort's")
        close(S_par[1, 0], S21, rtol=1e-9, atol=1e-11, what="S21 = WavePort's (general formula)")
        close(S_par[0, 1], S_par[1, 0], rtol=1e-11, atol=1e-13, what="reciprocity")
    k0 = MR.k0_of(10e9)
    g = complex(MR.gamma_of("TE", k0, te10[0].kc))
    for port, single in zip(ports, singles):
        a = 0.7 - 0.4j
        b = port.source(k0, torch.tensor([a], dtype=C128))
        free = ~single.dirichlet.cpu() & PR.port_dofs(st.V, single.facets.cpu())
        expected = single.source(g, a / math.sqrt(float(single.norm)))
        close(b[free], expected[free], rtol=1e-11, atol=1e-14, what="source on F")
        assert float(b[single.dirichlet].abs().max()) == 0.0, "source is zero on the port's Dirichlet DOFs"
        assert float(b[~PR.port_dofs(st.V, single.facets.cpu())].abs().max()) == 0.0, "source off the port"
        E = random_complex(11, 2, 3, st.N)
        t = port.amplitudes(E)
        assert tuple(t.shape) == (2, 3, 1)
        close(t[..., 0], math.sqrt(float(single.norm)) * single.amplitude(E), rtol=1e-11, atol=1e-13,
              what="amplitudes = sqrt(m_P) WavePort.amplitude")
        close(port.gram.reshape(()), single.norm, rtol=1e-11, atol=0, what="gram = m_P at K = 1")


# ======================================================================================
# PortSystem against my own bordered solve; apply
# ======================================================================================
def _remainder_cases(k0):
    return {"zero": (0.0, lambda modes: 0.0),
            "first": ("first", lambda modes: MR.gamma_of(modes[0].kind, k0, modes[0].kc)),
            "complex": (2.0 - 3.0j, lambda modes: 2.0 - 3.0j),
            "real": (-40.0, lambda modes: -40.0),
            "callable": (lambda k: 1.0 + 0.5j * k / k0, lambda modes: 1.0 + 0.5j)}


# catches: S-parameters of the bordered system that differ from my own solve (the
# remainder applied with the wrong sign or not at all, a wrong border column or corner, a source or read-out of the
# wrong scale, the wrong normalisation sqrt(gamma_q) / sqrt(gamma_p) or its branch (sqrt(gamma + 0j), +i
# sqrt|gamma| for the lossless evanescent TM11, gamma < 0), "first" without its border exemption): an asymmetric
# dielectric block between the ports, four modes, every remainder form, TE01 / TE20 evanescent at 12 GHz and
# propagating at 16 GHz, TM11 evanescent at both; the full S symmetric to round-off (evanescent entries included)
@needs_8a
@pytest.mark.parametrize("which", ["zero", "first", "complex", "real", "callable"])
def test_sparameters_equal_my_bordered_solve(which):
    st = guide(4, 1, kind="block")
    names = ("TE10", "TE01", "TE20", "TM11")
    for f in (12e9, 16e9):
        k0 = MR.k0_of(f)
        rem, mine = _remainder_cases(k0)[which]
        ports, modes = port_pair(st, names, remainder=rem)
        S_par, system = feature_sparams(st, ports, k0)
        refs = refs_of(st, modes)
        gam = my_gammas(modes, k0)
        gr = mine(modes)
        S_ref, _, _ = MR.system_solve(st.S, st.M, k0, st.pec, [(refs[0], gam, gr), (refs[1], gam, gr)])
        print("[measure] %s f=%.0e: |S - S_mine| %.2e, |S| max %.3f" % (which, f, np.abs(S_par - S_ref).max(),
                                                                     np.abs(S_ref).max()))
        close(S_par, S_ref, rtol=1e-8, atol=1e-10, what="S-parameters, remainder %s, f %.0e" % (which, f))
        assert np.abs(S_par - S_par.T).max() <= 1e-11 * max(1.0, np.abs(S_par).max()), "reciprocity"
        assert tuple(system.propagating(k0).shape) == (8,)
        assert system.propagating(k0).tolist() == [z > 0 for z in [k0 * k0 - md.kc ** 2 for md in modes]] * 2


# catches: apply(E, k0) that is not the port term gamma_r T E + W (Gamma - gamma_r) W^T E (mine), not
# batched over the leading dimensions of E, or not the action of PortSystem.matrix (its Schur complement minus the
# volume matrix, from the dense bordered matrix)
@needs_8a
@pytest.mark.parametrize("which", ["zero", "first", "complex", "callable"])
def test_apply_equals_the_bordered_action(which):
    st = guide(4, 1)
    k0 = MR.k0_of(16e9)
    rem, mine = _remainder_cases(k0)[which]
    modes = pick(full_modes(), "TE10", "TE01", "TE20", "TE11")
    port = MMWP(st.vol, "port1", modes, remainder=rem)
    ref = MR.PortRef(st.V, st.facets("port1"), [md.profile for md in modes])
    gam = np.array(my_gammas(modes, k0))
    gr = complex(mine(modes))
    E = random_complex(21, 2, 3, st.N)
    y = port.apply(E, k0)
    assert tuple(y.shape) == (2, 3, st.N)
    En = E.numpy()
    expected = gr * (ref.T_sparse() @ En.reshape(-1, st.N).T).T.reshape(En.shape) \
        + ((En @ ref.W) * (gam - gr)) @ ref.W.T
    close(y, torch.from_numpy(expected), rtol=1e-10, atol=1e-12, what="apply, remainder %s" % which)
    close(port.apply(E[0, 0], k0), y[0, 0], rtol=1e-12, atol=1e-14, what="apply of a single vector")
    system = make_system(st.S, [port])
    A = dense_of(system.matrix(st.A(k0), k0))
    N = st.N
    A11, A12, A21, A22 = A[:N, :N], A[:N, N:], A[N:, :N], A[N:, N:]
    schur = A11 - A12 @ np.linalg.solve(A22, A21) if A22.size else A11
    action = (schur - dense_of(st.A(k0))) @ En[1, 2]
    close(torch.from_numpy(action), y[1, 2], rtol=1e-9, atol=1e-11, what="apply = Schur complement of matrix")


# catches: rhs of the wrong shape or content ([N + K'] for amplitudes [K], [N + K', M] for [K, M], omitted
# ports zero, zero rows for the extra unknowns), split that does not return E [N, ...] and lambda [K', ...], mask
# that constrains an extra unknown, mode_slices not in port order, K' that does not exempt the modes whose admittance
# equals the remainder by construction ("first": mode 0 and modes of the same kind and kc, here TE01 / TE20 of the
# a = 2 b guide), and ports that are not MultiModeWavePorts (a single-mode WavePort is rejected)
@needs_8a
def test_rhs_split_mask_and_slices():
    st = guide(4, 1)
    k0 = MR.k0_of(16e9)
    m = full_modes()
    p1 = MMWP(st.vol, "port1", pick(m, "TE10", "TE01", "TE11"))                     # remainder 0: K' = 3
    p2 = MMWP(st.vol, "port2", pick(m, "TE01", "TE20", "TE10"), remainder="first")  # TE20 = TE01's kc: K' = 1
    system = make_system(st.S, [p1, p2])
    N, Kp = st.N, 4
    A = system.matrix(st.A(k0), k0)
    assert tuple(A.shape) == (N + Kp, N + Kp), "K' = 3 + 1 (TE20 has TE01's kind and kc under 'first')"
    assert [(s.start, s.stop) for s in slices_of(system)] == [(0, 3), (3, 6)]
    a = random_complex(3, 3)
    b = system.rhs(k0, {p1: a})
    assert tuple(b.shape) == (N + Kp,)
    close(b[:N], p1.source(k0, a), rtol=1e-13, atol=1e-15, what="rhs head")
    assert float(b[N:].abs().max()) == 0.0
    A1, A2 = random_complex(4, 3, 5), random_complex(5, 3, 5)
    B = system.rhs(k0, {p1: A1, p2: A2})
    assert tuple(B.shape) == (N + Kp, 5)
    for j in range(5):
        close(B[:N, j], p1.source(k0, A1[:, j]) + p2.source(k0, A2[:, j]), rtol=1e-12, atol=1e-14,
              what="rhs column %d" % j)
    assert float(B[N:].abs().max()) == 0.0
    for x in (random_complex(6, N + Kp), random_complex(7, N + Kp, 5)):
        E, lam = system.split(x)
        assert tuple(E.shape) == (N,) + tuple(x.shape[1:]) and tuple(lam.shape) == (Kp,) + tuple(x.shape[1:])
        close(E, x[:N], rtol=0, atol=0, what="split E")
        close(lam, x[N:], rtol=0, atol=0, what="split lambda")
    mask = system.mask(st.pec)
    assert mask.dtype == torch.bool and tuple(mask.shape) == (N + Kp,)
    assert torch.equal(mask[:N].cpu(), st.pec) and not bool(mask[N:].any())
    with pytest.raises((TypeError, ValueError)):
        PS(st.S, [p1, WP(st.vol, "port2", pick(m, "TE10")[0].profile)])


# catches: a volume matrix that is not on S's index tensors accepted (it must be checked like the Condenser
# does: equal content in new tensors is refused)
@needs_8a
def test_a_volume_matrix_on_other_index_tensors_is_refused():
    from tensormesh.sparse import SparseMatrix
    st = guide(4, 1)
    k0 = MR.k0_of(10e9)
    ports, _ = port_pair(st, ("TE10", "TE20"))
    system = make_system(st.S, ports)
    A = st.A(k0)
    copy = SparseMatrix(A.values, A.row_indices.clone(), A.col_indices.clone(), tuple(A.shape))
    with pytest.raises(ValueError):
        system.matrix(copy, k0)
    with pytest.raises(ValueError):
        system.sparameters(copy, k0, scipy_solve(system.mask(st.pec)))


# catches: bordered matrices whose index tensors change with the frequency or after update_points of
# the ports (a Condenser built on the first frequency must accept every later matrix), and a solution through the
# Condenser that differs from my own solve
@needs_8a
def test_a_condenser_accepts_every_frequency():
    from tensormesh import Condenser
    st = guide(4, 1)
    ports, modes = port_pair(st, ("TE10", "TE01", "TE20"))
    system = make_system(st.S, ports)
    cond = Condenser(system.mask(st.pec))
    refs = refs_of(st, modes)
    for step, f in enumerate((9e9, 12e9, 16e9, 10e9)):
        k0 = MR.k0_of(f)
        if step == 3:                                    # move the ports' points; the border rows are frozen
            points = st.mesh.points.detach().clone()
            points[:, 0] += 1e-4 * PR.A * torch.sin(points[:, 1] / PR.B)
            for p in ports:
                p.update_points(points)
        A = system.matrix(st.A(k0), k0)
        b = system.rhs(k0, {ports[0]: torch.tensor([1.0, 0.0, 0.0], dtype=C128)})
        A_, b_ = cond(A, b)
        x_ = scipy_solve(torch.zeros(A_.shape[0], dtype=torch.bool))(A_, b_)
        x = cond.recover(x_)
        if step < 3:
            gam = my_gammas(modes, k0)
            _, E_ref, _ = MR.system_solve(st.S, st.M, k0, st.pec, [(refs[0], gam, 0.0), (refs[1], gam, 0.0)])
            close(system.split(x)[0], torch.from_numpy(E_ref[:, 0]), rtol=1e-8, atol=1e-10,
                  what="E through the Condenser at %.0e" % f)


# catches: a bordered solve that loses accuracy where the volume matrix alone,
# A0 = S - k0^2 M with natural port faces, is singular (Woodbury would divide by it): at the discrete cavity
# resonance next to 9 GHz the S-parameters equal a dense solve of the explicit matrix A0 + sum W Gamma W^T, and they
# are continuous in k0 there
@needs_8a
def test_accuracy_across_a_resonance_of_the_volume_matrix():
    st = guide(4, 1)
    free = ~st.pec.numpy()
    Sff = PR.to_scipy(st.S)[free][:, free].tocsc()
    Mff = PR.to_scipy(st.M)[free][:, free].tocsc()
    sigma = MR.k0_of(9e9) ** 2
    lam, vec = spla.eigsh(Sff, k=1, M=Mff, sigma=sigma, which="LM")
    k_res = math.sqrt(float(lam[0]))
    v = vec[:, 0]
    residual = np.linalg.norm(Sff @ v - k_res ** 2 * (Mff @ v)) / np.linalg.norm(Sff @ v)
    print("[measure] resonance of A0 at %.6f GHz, |A0 v| / |S v| = %.1e" % (k_res * MR.C0 / (2 * math.pi) / 1e9,
                                                                         residual))
    assert residual <= 1e-9, "control: A0 is singular to round-off at k_res"
    ports, modes = port_pair(st, ("TE10", "TE01"))
    refs = refs_of(st, modes)
    out = []
    for k0 in (k_res, k_res * (1 + 1e-7)):
        S_par, system = feature_sparams(st, ports, k0)
        out.append(S_par)
        gam = np.array(my_gammas(modes, k0))
        A0 = (PR.to_scipy(st.S) - k0 * k0 * PR.to_scipy(st.M)).toarray().astype(np.complex128)
        for ref in refs:
            A0 = A0 + (ref.W * gam) @ ref.W.T
        Aff = A0[np.ix_(free, free)]
        cols = []
        for ref in refs:
            for kk in range(2):
                cols.append(2 * gam[kk] * ref.W[free, kk])
        Ef = np.linalg.solve(Aff, np.stack(cols, 1))
        E = np.zeros((st.N, 4), dtype=np.complex128)
        E[free] = Ef
        t = np.concatenate([ref.W.T @ E for ref in refs])
        sg = np.array([MR.sqrt_gamma(g) for g in list(gam) * 2])
        S_dense = (t - np.eye(4)) * sg[:, None] / sg[None, :]
        close(S_par, S_dense, rtol=1e-8, atol=1e-10, what="S at the resonance of A0 against the explicit matrix")
    close(out[0], out[1], rtol=1e-5, atol=1e-6, what="S continuous across the resonance")


# ======================================================================================
# rejections
# ======================================================================================
VANISHING = r"(?i)vanish|zero"


# catches (no per-mode check): [TE10, TE20] on a box one cell wide must raise ValueError naming TE20,
# whose projection vanishes (my G_22 / m_2 <= 1e-20; without the per-mode check the equilibration blows round-off up
# to a unit vector that passes the eigenvalue test), in either order
@needs_8a
@pytest.mark.parametrize("order", [("TE10", "TE20"), ("TE20", "TE10")])
def test_a_vanishing_projection_is_named(order):
    st = one_cell_box(3)
    modes = pick(full_modes(), *order)
    ref = MR.PortRef(st.V, st.facets("port1"), [md.profile for md in modes])
    ratio = dict(zip(order, ref.dg / ref.m))
    print("[measure] one cell wide: G_kk / m_k %s" % ratio)
    assert ratio["TE20"] <= 1e-20 and ratio["TE10"] > 1e-3, "control: TE20's projection vanishes, TE10's does not"
    with pytest.raises(ValueError) as info:
        MMWP(st.vol, "port1", modes)
    message = str(info.value)
    assert names_mode(message, "TE20"), message
    assert re.search(VANISHING, message), message


# catches: an aliased pair -- [TE10, TE30] on a box one cell wide, whose free traces see every odd TE_m0
# through one functional (my lambda_min(G^) <= 1e-12 with both G_kk / m_k > 1e-4) -- must raise ValueError naming
# both modes
@needs_8a
@pytest.mark.parametrize("ny", [2, 3])
def test_an_aliased_pair_is_named(ny):
    st = one_cell_box(ny)
    modes = pick(full_modes(), "TE10", "TE30")
    ref = MR.PortRef(st.V, st.facets("port1"), [md.profile for md in modes])
    print("[measure] one cell wide, ny=%d: G_kk / m_k %s, lambda(G^) %s" % (ny, ref.dg / ref.m, ref.lam))
    assert min(ref.dg / ref.m) > 1e-4 and ref.lam.min() <= 1e-12, "control: aliased, not vanishing"
    with pytest.raises(ValueError) as info:
        MMWP(st.vol, "port1", modes)
    message = str(info.value)
    assert names_mode(message, "TE10") and names_mode(message, "TE30"), message


#: on a box two cells wide at degree 1, [TE20, TE60] is aliased (lambda_min(G^) = 0); moving the middle grid
#: plane from a / 2 to a / 2 + 1e-4 a leaves lambda_min(G^) = 3.1e-7 (my reference), between the float64 and float32
#: aliasing tolerances (3.7e-11 and 2.4e-5) and far from both
NEAR_ALIASED_SHIFT = 1e-4


def two_cell_box(shift=0.0, ny=2):
    """A box two cells wide along x (the middle plane at a / 2 + shift a), ny cells along b, cells a / 2 long."""
    g = PR.Guide([0.0, PR.A / 2 + shift * PR.A, PR.A], np.linspace(0.0, PR.B, ny + 1), PR.axis(0.0, PR.L, (), PR.A / 2))
    return Setup(g.mesh, 1, g=g)


# catches: on a box two cells wide at degree 1, [TE20, TE60] is the aliased pair (named both), [TE20, TE40]
# the vanishing one (TE40 named) and [TE10, TE30] is not aliased (accepted, T-orthonormal)
@needs_8a
def test_aliasing_on_a_box_two_cells_wide():
    st = two_cell_box()
    m = modes_of(PR.A, PR.B, 40)
    ref = MR.PortRef(st.V, st.facets("port1"), [md.profile for md in pick(m, "TE10", "TE30")])
    assert ref.lam.min() > 0.5, "control: [TE10, TE30] are far from aliased on two cells (%s)" % ref.lam
    port = MMWP(st.vol, "port1", pick(m, "TE10", "TE30"))
    assert MR.orthonormality_defect(port.columns, ref)[0] <= 1e-11
    ref = MR.PortRef(st.V, st.facets("port1"), [md.profile for md in pick(m, "TE20", "TE60")])
    assert ref.lam.min() <= 1e-12 and min(ref.dg / ref.m) > 1e-3, "control: aliased (%s)" % ref.lam
    with pytest.raises(ValueError) as info:
        MMWP(st.vol, "port1", pick(m, "TE20", "TE60"))
    assert names_mode(str(info.value), "TE20") and names_mode(str(info.value), "TE60"), str(info.value)
    ref = MR.PortRef(st.V, st.facets("port1"), [md.profile for md in pick(m, "TE20", "TE40")])
    assert (ref.dg / ref.m)[1] <= 1e-20, "control: TE40 vanishes"
    with pytest.raises(ValueError) as info:
        MMWP(st.vol, "port1", pick(m, "TE20", "TE40"))
    assert names_mode(str(info.value), "TE40") and re.search(VANISHING, str(info.value)), str(info.value)


# catches (the float64 rtol on a float32 port): a nearly aliased pair (my lambda_min(G^) between 1e-9 and
# 1e-6) is accepted on a float64 port and must be refused, naming both modes, on a float32 port (rtol = eps^(2/3)
# of the port's dtype, 2.4e-5)
@needs_8a
def test_the_aliasing_tolerance_follows_the_port_dtype():
    st = two_cell_box(NEAR_ALIASED_SHIFT)
    modes = pick(modes_of(PR.A, PR.B, 40), "TE20", "TE60")
    ref = MR.PortRef(st.V, st.facets("port1"), [md.profile for md in modes])
    print("[measure] nearly aliased: lambda(G^) %s" % ref.lam)
    assert 1e-9 < ref.lam.min() < 1e-6, "control: between the float64 and float32 tolerances, far from both"
    port = MMWP(st.vol, "port1", modes)
    defect, _ = MR.orthonormality_defect(port.columns, ref)
    assert defect <= 1e-7, "float64 port: W_F^T T_FF^-1 W_F - I = %.1e" % defect
    vol32 = PR.volume(st.V)[0].float()
    with pytest.raises(ValueError) as info:
        MMWP(vol32, "port1", modes)
    message = str(info.value)
    assert names_mode(message, "TE20") and names_mode(message, "TE60"), message


# ======================================================================================
# the rim inferred from every mode
# ======================================================================================
# catches (the rim from mode 0 only, or as a union): on the half guide (PEC on x = 0, y = 0, y = b, a
# natural wall at x = a/2) TE20 of the full guide vanishes on the natural wall and TE10 does not; listing the
# vanishing mode first, the port's Dirichlet DOFs must be the intersection (the PEC walls only, my classification),
# in both orders and equal to dirichlet="pec"
@needs_8a
@pytest.mark.parametrize("k", [1, 2])
def test_the_rim_is_inferred_from_every_mode(k):
    st = guide(4, k, kind="half")
    m = full_modes()
    f = st.facets("port1")
    te20, te10 = pick(m, "TE20", "TE10")
    own = []
    for md in (te20, te10):
        cls = PR.classify_rim(st.mesh, f, md.profile, k, 2 * k, PR.EPS64)
        own.append(PR.edge_dofs(st.V, cls["edges"][cls["dirichlet"]], N=st.N))
    pec_rim = PR.port_dofs(st.V, f) & st.pec
    assert torch.equal(own[1], pec_rim), "control: TE10 alone gives the PEC rim"
    assert bool((own[0] & ~pec_rim).any()), "control: TE20 alone also marks the natural wall"
    for order in ([te20, te10], [te10, te20]):
        port = MMWP(st.vol, "port1", order)
        ref = MR.PortRef(st.V, f, [md.profile for md in order])
        assert torch.equal(ref.D, pec_rim), "control: my intersection is the PEC rim"
        got = port.dirichlet.cpu()
        assert torch.equal(got, pec_rim), "dirichlet of %s: %d DOFs, the PEC rim has %d (natural wall %d)" % (
            [md.kind + str(tuple(md.index)) for md in order], int(got.sum()), int(pec_rim.sum()),
            int((got & ~pec_rim).sum()))
        assert torch.equal(MMWP(st.vol, "port1", order, dirichlet="pec").dirichlet.cpu(), pec_rim)
        defect, _ = MR.orthonormality_defect(port.columns, ref)
        assert defect <= 1e-11


# catches (S-parameters on the half guide only with odd modes): [TE10, TE30] of the full guide on the half
# guide with its magnetic wall -- the S-parameters equal my bordered solve with my inferred rim, reciprocal and
# unitary on the propagating block to round-off, TE10 transmitted (|S21| within 2e-2 of 1)
@needs_8a
def test_half_guide_sparameters_with_odd_modes():
    st = guide(4, 1, kind="half")
    k0 = MR.k0_of(12e9)
    ports, modes = port_pair(st, ("TE10", "TE30"))
    S_par, system = feature_sparams(st, ports, k0)
    refs = refs_of(st, modes)
    gam = my_gammas(modes, k0)
    S_ref, _, _ = MR.system_solve(st.S, st.M, k0, st.pec, [(refs[0], gam, 0.0), (refs[1], gam, 0.0)])
    close(S_par, S_ref, rtol=1e-8, atol=1e-10, what="half guide S")
    prop = system.propagating(k0).numpy()
    assert prop.tolist() == [True, False, True, False]
    assert MR.unitarity_defect(S_par, prop) <= 1e-11
    assert np.abs(S_par - S_par.T).max() <= 1e-11
    assert abs(abs(S_par[2, 0]) - 1) <= 2e-2, abs(S_par[2, 0])


# ======================================================================================
# gradients
# ======================================================================================
def square_guide(n=3, length_cells=2):
    """A square guide a = b = 1.5 cm, n x n cells across, length_cells cells along z (uniform: the Kuhn mesh is
    symmetric under (x, y) <-> (y, x))."""
    a = 0.015
    xs = np.linspace(0.0, a, n + 1)
    zs = np.linspace(0.0, length_cells * a / n, length_cells + 1)
    g = PR.Guide(xs, xs, zs)
    return Setup(g.mesh, 1, g=g), a


def _port_loss(port, R1, R2):
    return (port.columns * R1).sum() + (port.gram * R2).sum()


# catches (plain eigh backward, NaN at a degeneracy): [TE11, TM11] on a square guide with a
# uniform mesh has G^ = I exactly (TE11 odd, TM11 even under (x, y) <-> (y, x); my |G^_12| <= 1e-13): the gradient of
# a functional of port.columns and port.gram with respect to the points, at these points, must be finite and equal
# central differences along a random direction that breaks the symmetry (so the off-diagonal D_ij enter); a second
# check at a perturbed, non-degenerate configuration
@needs_8a
def test_gradient_wrt_points_at_a_degenerate_pair():
    st, a = square_guide()
    modes = pick(modes_of(a, a, 8), "TE11", "TM11")
    ref = MR.PortRef(st.V, st.facets("port1"), [md.profile for md in modes])
    print("[measure] square guide: G^ %s, lambda %s" % (ref.Ghat.tolist(), ref.lam.tolist()))
    assert abs(ref.Ghat[0, 1]) <= 1e-13 and abs(ref.lam[1] - ref.lam[0]) <= 1e-13, "control: G^ = I exactly"
    port = MMWP(st.vol, "port1", modes)
    gen = torch.Generator().manual_seed(2)
    R1 = torch.randn(st.N, 2, generator=gen, dtype=DT)
    R2 = torch.randn(2, 2, generator=gen, dtype=DT)
    p0 = st.mesh.points.detach().clone().to(DT)
    direction = torch.randn(p0.shape, generator=gen, dtype=DT) * (a / 3)
    for base in (p0, p0 + 0.02 * direction):
        points = base.clone().requires_grad_(True)
        port.update_points(points)
        loss = _port_loss(port, R1, R2)
        grad, = torch.autograd.grad(loss, points)
        assert bool(torch.isfinite(grad).all()), "non-finite gradient at G^ = I"
        eps = 1e-6
        values = []
        with torch.no_grad():
            for s in (1, -1):
                port.update_points(base + s * eps * direction)
                values.append(float(_port_loss(port, R1, R2)))
        fd = (values[0] - values[1]) / (2 * eps)
        ad = float((grad * direction).sum())
        print("[measure] d loss / d points: autograd %.10e, central differences %.10e" % (ad, fd))
        close(ad, fd, rtol=1e-6, atol=1e-8 * abs(fd), what="directional derivative wrt the points")
    port.update_points(p0)


class _Remainder:
    """A picklable callable remainder k0 -> value (a 0-d tensor that may require grad)."""

    def __init__(self, value):
        self.value = value

    def __call__(self, k0):
        return self.value


def volume_matrix(st, k0):
    """S - k0^2 M on S's index tensors, differentiable in a tensor k0 (S and M share their index tensors, the
    assembler's cached pattern: checked)."""
    from tensormesh.sparse import SparseMatrix
    assert st.M.has_same_layout(st.S), "control: S and M on the same index tensors"
    return SparseMatrix(st.S.values - (k0 * k0) * st.M.values, st.S.row_indices, st.S.col_indices, tuple(st.S.shape))


def _bordered_loss(st, ports, k0, Rc):
    system = make_system(st.S, ports)
    mask = system.mask(st.pec)
    S_par = system.sparameters(volume_matrix(st, k0), k0, lambda A, rhs: MR.dense_solve(A, rhs, mask))
    return (S_par.real * Rc.real + S_par.imag * Rc.imag).sum(), S_par


def _central(fun, x0, h):
    return (fun(x0 + h) - fun(x0 - h)) / (2 * h)


# catches (the corner -|d|/d loses the gradient with respect to |d|): bordered S-parameters with at least
# one bordered mode (K' = 2: remainder 0.0, TE10 propagating and TE20 evanescent at 10 GHz) differentiated with
# respect to k0, the port's eps and mu (0-d tensors), against central differences of the same pipeline; then
# remainder="first" with K = 3 (k0 enters gamma_r) and a callable remainder (the derivative with respect to gamma_r,
# real and imaginary parts)
@needs_8a
def test_bordered_gradients():
    st = guide(4, 1, kind="block")
    modes = pick(full_modes(), "TE10", "TE20", "TE01")
    gen = torch.Generator().manual_seed(9)
    k00 = MR.k0_of(10e9)

    def run(k0, eps, mu, names, rem):
        mds = pick(modes, *names)
        ports = [MMWP(st.vol, nm, mds, eps=eps, mu=mu, remainder=rem) for nm in ("port1", "port2")]
        K = 2 * len(mds)
        Rc = torch.randn(K, K, generator=torch.Generator().manual_seed(K), dtype=DT) * (1 + 0j)
        Rc = Rc + 1j * torch.randn(K, K, generator=torch.Generator().manual_seed(K + 1), dtype=DT)
        return _bordered_loss(st, ports, k0, Rc)[0]

    for names, rem in ((("TE10", "TE20"), 0.0), (("TE10", "TE20", "TE01"), "first")):
        k0 = torch.tensor(k00, dtype=DT, requires_grad=True)
        eps = torch.tensor(1.2, dtype=DT, requires_grad=True)
        mu = torch.tensor(0.9, dtype=DT, requires_grad=True)
        loss = run(k0, eps, mu, names, rem)
        gk, ge, gm = torch.autograd.grad(loss, (k0, eps, mu))
        with torch.no_grad():
            fk = _central(lambda x: float(run(torch.tensor(x, dtype=DT), torch.tensor(1.2, dtype=DT),
                                              torch.tensor(0.9, dtype=DT), names, rem)), k00, 1e-6 * k00)
            fe = _central(lambda x: float(run(torch.tensor(k00, dtype=DT), torch.tensor(x, dtype=DT),
                                              torch.tensor(0.9, dtype=DT), names, rem)), 1.2, 1e-6)
            fm = _central(lambda x: float(run(torch.tensor(k00, dtype=DT), torch.tensor(1.2, dtype=DT),
                                              torch.tensor(x, dtype=DT), names, rem)), 0.9, 1e-6)
        print("[measure] %s %s: dk0 %.8e / %.8e, deps %.8e / %.8e, dmu %.8e / %.8e" % (
            names, rem, float(gk), fk, float(ge), fe, float(gm), fm))
        for got, fd, what in ((gk, fk, "k0"), (ge, fe, "eps"), (gm, fm, "mu")):
            close(got, fd, rtol=1e-5, atol=1e-7 * max(abs(fk * k00), abs(fe), abs(fm)), what="d/d%s %s" % (what, rem))
    # d / d gamma_r through a callable remainder
    g0 = complex(1.5 + 0.7j)
    holder = _Remainder(torch.tensor(g0, dtype=C128, requires_grad=True))
    loss = run(k00, 1.0, 1.0, ("TE10", "TE20"), holder)
    gr, = torch.autograd.grad(loss, holder.value)
    with torch.no_grad():
        def at(g):
            return float(run(k00, 1.0, 1.0, ("TE10", "TE20"), _Remainder(torch.tensor(g, dtype=C128))))
        fr = _central(lambda x: at(complex(x, g0.imag)), g0.real, 1e-4)
        fi = _central(lambda x: at(complex(g0.real, x)), g0.imag, 1e-4)
    print("[measure] d/dgamma_r: autograd %s, central differences %.8e %+.8ej" % (complex(gr), fr, fi))
    # the loss depends on gamma_r only through the trace outside the listed span (|d/dgamma_r| ~ 1e-4): the
    # border's dependence on d = gamma_k - gamma_r cancels the remainder term on the listed modes exactly
    close(gr.real, fr, rtol=1e-4, atol=1e-9, what="d/d Re gamma_r")
    close(gr.imag, fi, rtol=1e-4, atol=1e-9, what="d/d Im gamma_r")


# catches (a where() without the masked denominator gives NaN; the corner -|d|/d is NaN at d = 0): a
# callable remainder of port 1 equal to gamma_TE20(k0) exactly makes d = 0 for its TE20 -- the border column must be
# zero and the corner -1, their gradient with respect to the remainder finite and exactly zero, the S-parameters equal
# to my solve (where TE20 needs no border) and their gradients finite
@needs_8a
def test_an_exact_zero_d_has_a_finite_zero_gradient():
    st = guide(4, 1, kind="block")
    modes = pick(full_modes(), "TE10", "TE20")
    k0 = MR.k0_of(10e9)
    probe = MMWP(st.vol, "port1", modes)
    holder = _Remainder(probe.gamma(k0)[1].detach().clone().to(C128).requires_grad_(True))
    ports = [MMWP(st.vol, "port1", modes, remainder=holder), MMWP(st.vol, "port2", modes)]
    system = make_system(st.S, ports)
    A = system.matrix(volume_matrix(st, k0), k0)
    N, n = st.N, A.shape[0]
    assert n == N + 4, "every mode is bordered with a callable remainder"
    dense = dense_of(A)
    zero = [j for j in range(N, n) if np.all(dense[j, :N] == 0) and np.all(dense[:N, j] == 0)]
    assert len(zero) == 1, "exactly one border unknown (TE20 of port 1) with d = 0: %s" % zero
    j = zero[0]
    assert dense[j, j] == -1, "corner -1 at d = 0, got %s" % dense[j, j]
    sel = (A.row_indices == j) | (A.col_indices == j)
    part = A.values[sel]
    assert bool(torch.isfinite(torch.view_as_real(part)).all())
    grad, = torch.autograd.grad((part.real + part.imag).sum(), holder.value, allow_unused=True)
    assert grad is None or (bool(torch.isfinite(torch.view_as_real(grad)).all()) and complex(grad) == 0), grad
    Rc = random_complex(31, 4, 4)
    loss, S_par = _bordered_loss(st, ports, k0, Rc)
    gk, = torch.autograd.grad(loss, holder.value)
    assert bool(torch.isfinite(torch.view_as_real(gk)).all()), "non-finite gradient of S at d = 0"
    refs = refs_of(st, modes)
    gam = my_gammas(modes, k0)
    gr = complex(holder.value.detach())
    S_ref, _, _ = MR.system_solve(st.S, st.M, k0, st.pec, [(refs[0], gam, gr), (refs[1], gam, 0.0)])
    close(S_par.detach(), S_ref, rtol=1e-8, atol=1e-10, what="S at d = 0")


# ======================================================================================
# the empty guide
# ======================================================================================
#: the empty guide: L = 3.5 cm and 18 GHz put |sin(beta_k L)| >= 0.5 for TE10, TE01 / TE20 and TE11 / TM11
EMPTY_LENGTH, EMPTY_F = 0.035, 18e9
#: lists of modes that the port does not couple (G^ = I by the symmetry of the port mesh)
DECOUPLED = (("TE10", "TE20"), ("TE01", "TE11"))
_EMPTY = {}


def empty_case(k, n, names=FIVE):
    """The empty guide (length 3.5 cm, 18 GHz) with the modes ``names`` at both ports, computed once: the feature's
    S-parameters with remainder 0.0 and "first", my references (dense ports, my bordered solve, the rank-one
    reference of every mode alone, the analytic-norm port through my solve as the control)."""
    if (k, n, names) in _EMPTY:
        return _EMPTY[k, n, names]
    st = guide(n, k, length=EMPTY_LENGTH)
    k0 = MR.k0_of(EMPTY_F)
    modes = pick(full_modes(), *names)
    K = len(modes)
    refs = refs_of(st, modes)
    gam = my_gammas(modes, k0)
    S0, system = feature_sparams(st, [MMWP(st.vol, nm, modes) for nm in ("port1", "port2")], k0)
    SF, _ = feature_sparams(st, [MMWP(st.vol, nm, modes, remainder="first") for nm in ("port1", "port2")], k0)
    r11 = []
    for i in range(K):
        lam, _ = PR.bordered_rank_one(st.S, st.M, k0, st.pec, [(refs[0].c[:, i], refs[0].dg[i]),
                                                              (refs[1].c[:, i], refs[1].dg[i])], [gam[i], gam[i]])
        r11.append(complex(lam[0]) - 1)
    saved = [ref.W for ref in refs]
    for ref in refs:                                    # the control: the analytic-norm port, W = C_F / sqrt(m)
        W = np.zeros_like(ref.W)
        W[ref.free.numpy()] = ref.C_F.numpy() / np.sqrt(ref.m)
        ref.W = W
    A0, _, _ = MR.system_solve(st.S, st.M, k0, st.pec, [(refs[0], gam, 0.0), (refs[1], gam, 0.0)])
    AF, _, _ = MR.system_solve(st.S, st.M, k0, st.pec, [(refs[0], gam, gam[0]), (refs[1], gam, gam[0])])
    for ref, W in zip(refs, saved):
        ref.W = W
    M0, _, _ = MR.system_solve(st.S, st.M, k0, st.pec, [(refs[0], gam, 0.0), (refs[1], gam, 0.0)])
    MF, _, _ = MR.system_solve(st.S, st.M, k0, st.pec, [(refs[0], gam, gam[0]), (refs[1], gam, gam[0])])
    sin = [abs(math.sin(MR.beta_of(k0, md.kc).real * EMPTY_LENGTH)) for md in modes]
    _EMPTY[k, n, names] = dict(st=st, k0=k0, modes=modes, K=K, refs=refs, S0=S0, SF=SF, M0=M0, MF=MF, A0=A0,
                               AF=AF, r11=np.array(r11), delta=refs[0].delta(), sin=np.array(sin),
                               ghat=np.abs(refs[0].Ghat - np.eye(K)).max(), prop=system.propagating(k0).numpy()[:K])
    return _EMPTY[k, n, names]


def _name(md):
    return "%s%d%d" % (md.kind, *tuple(md.index))


#: |S11,kk - S11,kk^rank-one| <= RANK_ONE_FRACTION delta_k for modes the port does not couple (measured: at most
#: 0.047 delta_k at degree 1, n = 8, and 0.115 delta_k at degree 2, n = 4)
RANK_ONE_FRACTION = 0.25


# catches (analytic norms, analytic c_k, any S11 biased by delta_k): the complex S11,kk of every
# propagating mode of a list the port does not couple ([TE10, TE20], [TE01, TE11]: G^ = I) against my rank-one
# reference for that mode alone, |S11,kk - S11,kk^ref| <= 0.25 delta_k (it is O(h^4k)); the control, a
# port with analytic norms through my own solve, is off by at least 0.5 delta_k |sin(beta_k L)|; also the whole S
# equal to my bordered solve (remainder 0.0 and "first")
@needs_8a
@pytest.mark.parametrize("names", DECOUPLED, ids=["te10-te20", "te01-te11"])
@pytest.mark.parametrize("k, n", [(1, 8), (2, 4)], ids=["k1-n8", "k2-n4"])
def test_empty_guide_s11_against_the_rank_one_reference(k, n, names):
    case = empty_case(k, n, names)
    close(case["S0"], case["M0"], rtol=1e-8, atol=1e-10, what="S against my bordered solve, remainder 0")
    close(case["SF"], case["MF"], rtol=1e-8, atol=1e-10, what="S against my bordered solve, remainder 'first'")
    assert case["ghat"] <= 1e-12, "control: the port does not couple these modes (|G^ - I| %.1e)" % case["ghat"]
    for i, md in enumerate(case["modes"]):
        err = abs(case["S0"][i, i] - case["r11"][i])
        control = abs(case["A0"][i, i] - case["r11"][i])
        d = case["delta"][i]
        print("[measure] k=%d n=%d %s: delta %.3e |sin bL| %.2f |S11| %.3e |S11 - ref| %.3e (%.3f delta) "
              "analytic %.3e" % (k, n, _name(md), d, case["sin"][i], abs(case["S0"][i, i]), err, err / d, control))
        assert case["prop"][i] and case["sin"][i] >= 0.5 and d <= 0.1, "control: propagating, resolved, sin"
        assert control >= 0.5 * d * case["sin"][i], "control: analytic norms are off by delta_k |sin(beta_k L)|"
        assert err <= RANK_ONE_FRACTION * d, "%s: |S11,kk - S11,kk^rank-one| = %.3f delta_k" % (_name(md), err / d)


# catches: with listed modes that the port couples (the five modes: G^_TE10,TE01 and the TE20 / TE11 /
# TM11 block non-zero) the rank-one reference of each mode alone reflects the partner modes that the multi-mode port
# absorbs, so the two differ by more than on uncoupled lists (up to 0.24 delta_k at degree 1, n = 8); the difference
# must still be O(h^4k): it falls faster than delta_k by at least 0.75 in the rate (measured: at least 0.98 at degree 1
# between n = 4 and 8, 1.8 at degree 2 between n = 2 and 4), while the analytic-norm control stays at the level of
# delta_k |sin(beta_k L)|
@needs_8a
@pytest.mark.parametrize("k", [1, 2])
def test_empty_guide_coupled_modes_against_the_rank_one_reference(k):
    ns = (4, 8) if k == 1 else (2, 4)
    cases = [empty_case(k, n) for n in ns]
    for i, md in enumerate(cases[0]["modes"]):
        errs = [abs(c["S0"][i, i] - c["r11"][i]) for c in cases]
        deltas = [c["delta"][i] for c in cases]
        rate, rate_d = R.rate(*errs), R.rate(*deltas)
        control = abs(cases[1]["A0"][i, i] - cases[1]["r11"][i])
        print("[measure] k=%d %s: |S11 - ref| %.3e -> %.3e (rate %.2f), delta %.3e -> %.3e (rate %.2f), analytic "
              "%.3e" % (k, _name(md), errs[0], errs[1], rate, deltas[0], deltas[1], rate_d, control))
        assert rate >= rate_d + 0.75, "%s: |S11,kk - S11,kk^rank-one| falls at rate %.2f, delta_k at %.2f" % (
            _name(md), rate, rate_d)
        assert control >= 0.3 * deltas[1] * cases[1]["sin"][i], "control: analytic norms are off by delta_k"
    assert max(c["ghat"] for c in cases) > 1e-4, "control: the port couples these modes"


#: 1 - |S21,kk| <= FIRST_FRACTION delta_k with remainder "first" at degree 1, n = 8 (measured at most 0.33 delta_k on
#: the uncoupled lists; analytic norms give 1.2 to 2.7 delta_k)
FIRST_FRACTION = 0.5


# catches (analytic norms): with remainder="first" the remainder absorbs what is not the launched
# discrete mode; 1 - |S21,kk| of a resolved propagating mode is O(h^4k) with the discrete modes and about delta_k
# Im(gamma_r) / Im(gamma_k) with analytic norms (the control, through my own solve). At degree 1 the first is at most
# 0.5 delta_k and the second at least delta_k. (At degree 2 on these meshes delta_k is so small that the absorption
# of the trace outside the listed span dominates both: no separation, so degree 2 is not tested.)
@needs_8a
@pytest.mark.parametrize("names", DECOUPLED, ids=["te10-te20", "te01-te11"])
def test_empty_guide_transmission_with_remainder_first(names):
    case = empty_case(1, 8, names)
    K = case["K"]
    for i, md in enumerate(case["modes"]):
        loss = 1 - abs(case["SF"][K + i, i])
        control = 1 - abs(case["AF"][K + i, i])
        d = case["delta"][i]
        print("[measure] k=1 n=8 %s first: 1 - |S21| %.3e (%.3f delta), analytic %.3e (%.3f delta)" % (
            _name(md), loss, loss / d, control, control / d))
        assert control >= d, "control: analytic norms lose about delta_k or more"
        assert loss <= FIRST_FRACTION * d, "%s: 1 - |S21,kk| = %.3f delta_k with 'first'" % (_name(md), loss / d)


# catches (dropped off-diagonals, analytic norms): with remainder 0.0 (and a real remainder)
# the propagating block of the full S of the lossless guide is unitary and the full S (evanescent entries included)
# symmetric, to round-off; the five modes, which the port couples
@needs_8a
@pytest.mark.parametrize("k, n", CASES, ids=IDS)
def test_empty_guide_power_and_reciprocity_to_round_off(k, n):
    case = empty_case(k, n)
    prop = np.concatenate([case["prop"], case["prop"]])
    S0 = case["S0"]
    u, r = MR.unitarity_defect(S0, prop), np.abs(S0 - S0.T).max()
    print("[measure] k=%d n=%d: unitarity %.1e, reciprocity %.1e" % (k, n, u, r))
    assert u <= 1e-11 and r <= 1e-11
    close(S0, case["M0"], rtol=1e-8, atol=1e-10, what="S against my bordered solve")
    st, k0, modes = case["st"], case["k0"], case["modes"]
    S_real, _ = feature_sparams(st, [MMWP(st.vol, nm, modes, remainder=-40.0) for nm in ("port1", "port2")], k0)
    assert MR.unitarity_defect(S_real, prop) <= 1e-11 and np.abs(S_real - S_real.T).max() <= 1e-11


# ======================================================================================
# non-zero off-diagonal G -- conversion at rate 2k, invariance to scaling and order
# ======================================================================================
#: the conversions vanish at rate 2k; on these meshes (pre-asymptotic for the higher modes) the rate between n and 2n
#: must be at least 0.8 * 2k (measured with an independent implementation: TE11 -> TM11 1.89 at degree 1, 5.1 at degree
#: 2; TE10 -> TE30 on the graded guide 5.1 and 6.3)
CONVERSION_RATE_MIN = {1: 1.6, 2: 3.2}


def _graded_conversion(k, n):
    st = guide(n, k, kind="graded")
    k0 = MR.k0_of(24e9)
    ports, modes = port_pair(st, ("TE10", "TE30"))
    S_par, _ = feature_sparams(st, ports, k0)
    ref = MR.PortRef(st.V, st.facets("port1"), [md.profile for md in modes])
    return max(abs(S_par[1, 0]), abs(S_par[3, 0])), ref.Ghat[0, 1]


def _te11_tm11_conversion(k, n):
    case = empty_case(k, n)
    K = case["K"]
    i, j = [[_name(md) for md in case["modes"]].index(nm) for nm in ("TE11", "TM11")]
    return max(abs(case["S0"][j, i]), abs(case["S0"][K + j, i])), case["refs"][0].Ghat[i, j]


# catches: a conversion between listed modes of an empty guide that does not vanish at rate 2k where
# G^_12 != 0: TE11 -> TM11 (reflected and transmitted) on the uniform guide with a != b among the five modes, and
# TE10 -> TE30 on the graded guide at 24 GHz
@needs_8a
@pytest.mark.parametrize("k", [1, 2])
@pytest.mark.parametrize("which", ["te11-tm11", "graded-te10-te30"])
def test_mode_conversion_vanishes_at_rate_2k(k, which):
    ns = (4, 8) if k == 1 else (2, 4)
    fun = _te11_tm11_conversion if which == "te11-tm11" else _graded_conversion
    out = [fun(k, n) for n in ns]
    rate = R.rate(out[0][0], out[1][0])
    print("[measure] %s k=%d n=%s: conversion %.3e -> %.3e (rate %.2f), G^_12 %.2e -> %.2e" % (
        which, k, ns, out[0][0], out[1][0], rate, out[0][1], out[1][1]))
    assert abs(out[0][1]) > 1e-6 and abs(out[1][1]) > 1e-6, "control: G^_12 is not zero"
    assert rate >= CONVERSION_RATE_MIN[k], "conversion rate %.2f < %.2f" % (rate, CONVERSION_RATE_MIN[k])


# catches (un-equilibrated Loewdin, Cholesky): the port's columns, matrix and S-parameters invariant to positive
# per-mode profile scaling and equivariant to the order of the modes, to round-off, where G has non-zero
# off-diagonals ([TE11, TM11] on the uniform guide, [TE10, TE30] on the graded guide)
@needs_8a
@pytest.mark.parametrize("kind, names, f", [("empty", ("TE11", "TM11"), 18e9), ("graded", ("TE10", "TE30"), 24e9)],
                         ids=["te11-tm11", "graded-te10-te30"])
def test_invariance_to_profile_scaling_and_mode_order(kind, names, f):
    st = guide(4, 1, kind=kind)
    k0 = MR.k0_of(f)
    base = pick(full_modes(), *names)
    variants = {"plain": base, "scaled": [scaled(base[0], 3.7), scaled(base[1], 0.4)], "reversed": base[::-1]}
    out = {}
    for key, modes in variants.items():
        ports = [MMWP(st.vol, nm, modes) for nm in ("port1", "port2")]
        S_par, _ = feature_sparams(st, ports, k0)
        out[key] = (S_par, ports[0].columns.detach().cpu().numpy())
    ref = MR.PortRef(st.V, st.facets("port1"), [md.profile for md in base])
    print("[measure] %s: G^_12 %.2e" % (names, ref.Ghat[0, 1]))
    assert abs(ref.Ghat[0, 1]) > 1e-5, "control: G^ is not diagonal"
    S, W = out["plain"]
    close(out["scaled"][1], W, rtol=1e-10, atol=1e-12, what="columns with scaled profiles")
    close(out["scaled"][0], S, rtol=1e-10, atol=1e-12, what="S with scaled profiles")
    perm = [1, 0, 3, 2]
    close(out["reversed"][1], W[:, [1, 0]], rtol=1e-10, atol=1e-12, what="columns with the modes reversed")
    close(out["reversed"][0], S[np.ix_(perm, perm)], rtol=1e-10, atol=1e-12, what="S with the modes reversed")


# ======================================================================================
# precision and update_points
# ======================================================================================
# catches: a float32 port whose columns, gram and profile norms are not float32 (the face solve in
# float64, W cast back), not T-orthonormal to float32 accuracy, or not close to the float64 port's
@needs_8a
def test_a_float32_port():
    st = guide(4, 1)
    modes = pick(full_modes(), "TE10", "TE01", "TE11")
    p64 = MMWP(st.vol, "port1", modes)
    p32 = MMWP(PR.volume(st.V)[0].float(), "port1", modes)
    assert p32.dtype == torch.float32
    for attr in ("columns", "gram", "profile_norms"):
        assert getattr(p32, attr).dtype == torch.float32, attr
    ref = MR.PortRef(st.V, st.facets("port1"), [md.profile for md in modes])
    defect, _ = MR.orthonormality_defect(p32.columns.to(DT), ref)
    print("[measure] float32 port: |W^T T^-1 W - I| %.1e" % defect)
    assert defect <= 1e-5
    close(p32.columns, p64.columns, rtol=1e-4, atol=1e-5, what="float32 columns")
    close(p32.gram, p64.gram, rtol=1e-5, atol=1e-7, what="float32 gram")
    assert torch.equal(p32.dirichlet.cpu(), p64.dirichlet.cpu())


# catches (update_points as WavePort's, all or nothing): points of the wrong shape leave the port as it was;
# new points give the columns of a port built on them
@needs_8a
def test_update_points():
    st = guide(4, 1)
    modes = pick(full_modes(), "TE10", "TE20", "TE11")
    port = MMWP(st.vol, "port1", modes)
    before = port.columns.clone()
    with pytest.raises((ValueError, TypeError, RuntimeError)):
        port.update_points(st.mesh.points.detach()[:, :2].clone())
    close(port.columns, before, rtol=0, atol=0, what="columns kept after a failed update_points")
    moved = st.mesh.points.detach().clone().to(DT)
    moved[:, 0] = moved[:, 0] + 0.05 * PR.A * torch.sin(math.pi * moved[:, 0] / PR.A) * (moved[:, 1] / PR.B)
    port.update_points(moved)
    ref = MR.PortRef(st.V, st.facets("port1"), [md.profile for md in modes], dirichlet=port.dirichlet.cpu(),
                     points=moved)
    close(port.columns, torch.from_numpy(ref.W), rtol=1e-9, atol=1e-10, what="columns at the new points")


# catches (construction and attributes follow WavePort): field, n_dofs, facets, x, normal, FxW,
# quadrature_order, dtype and device of a MultiModeWavePort equal those of a WavePort on the same facets
@needs_8a
@pytest.mark.parametrize("k", [1, 2])
def test_attributes_follow_waveport(k):
    st = guide(4 if k == 1 else 2, k)
    modes = pick(full_modes(), "TE10", "TE01")
    port = MMWP(st.vol, "port2", modes)
    single = WP(st.vol, "port2", modes[0].profile)
    assert port.field == single.field == "E" and port.n_dofs == single.n_dofs == st.N
    assert port.quadrature_order == single.quadrature_order == 2 * k
    assert port.dtype == single.dtype and port.device == single.device
    assert torch.equal(port.facets.cpu(), single.facets.cpu())
    assert torch.equal(port.facets.cpu(), st.facets("port2"))
    for attr in ("x", "normal", "FxW"):
        close(getattr(port, attr), getattr(single, attr), rtol=1e-14, atol=1e-15, what=attr)
