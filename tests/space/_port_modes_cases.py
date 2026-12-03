"""Shared set-ups of the tests of unit 8b: the guard, the API as the tests read it, cached meshes, volume problems
and solves. The expected values never come from here: see ``_port_modes_reference.py`` and
``_loaded_mode_matching.py``.

API points the design leaves open, as these tests read them (reported to the coordinator):

* ``PortModes.beta``, ``.gamma``, ``.propagating`` (a tensor, or a method without arguments), ``.kinds``,
  ``.n_modes``, ``.k0``, ``.degree``, ``.quadrature_order``, ``.dirichlet`` (bool over the DOFs of
  ``FunctionSpace(mesh, "N1curl", degree)``), ``.profile(k[, quadrature_order])`` and
  ``.admittance_profile(k[, quadrature_order])`` ``[F, Qf, 3]`` at the points of a ``MultiModeWavePort`` on the
  same facets (the tests take the tangential part themselves);
* a differentiable mesh: ``mesh.points`` replaced by a tensor that requires grad before ``port_modes``;
* ``PortSystem.border`` entries start with ``(port, mode)``; a third entry, when present, is the block.
"""
import functools
import importlib
import math

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

from . import _port_modes_reference as PM
from . import _port_norm_reference as PR
from . import _reference as R
from ._reference import DT

C128 = torch.complex128


# ======================================================================================
# the guard and the API
# ======================================================================================
def _have_8b():
    try:
        ports = importlib.import_module("tensormesh.space")
    except ModuleNotFoundError as error:
        if error.name in ("tensormesh", "tensormesh.space"):
            return False
        raise                                   # a broken import inside the module must fail, not skip
    return all(hasattr(ports, name) for name in ("port_modes", "PortModes"))


HAVE_8B = _have_8b()
needs_8b = pytest.mark.skipif(
    not HAVE_8B, reason="feature not implemented yet: tensormesh.space has no port_modes and PortModes "
                        "(unit 8b, em-ports-pml design)")


def api(name):
    ports = importlib.import_module("tensormesh.space")
    if not hasattr(ports, name):
        pytest.fail("tensormesh.space does not define %r (unit 8b)" % name)
    return getattr(ports, name)


def port_modes(*args, **kwargs):
    return api("port_modes")(*args, **kwargs)


def MMWP(*args, **kwargs):
    return api("MultiModeWavePort")(*args, **kwargs)


def PS(*args, **kwargs):
    return api("PortSystem")(*args, **kwargs)


def FS(mesh, family, degree):
    return R.api("FunctionSpace")(mesh, family=family, degree=degree)


def betas(modes):
    return torch.as_tensor(modes.beta).detach().cpu().to(C128)


def beta2(modes):
    b = betas(modes)
    return b * b


def propagating(modes):
    p = modes.propagating
    p = p() if callable(p) else p
    return torch.as_tensor(p).detach().cpu().bool()


def gammas(modes):
    return torch.as_tensor(modes.gamma).detach().cpu().to(C128)


def count(modes):
    return int(modes.n_modes)


def tangential(field, n):
    field = torch.as_tensor(field).detach().cpu()
    n = torch.as_tensor(n).detach().cpu().to(DT)
    if field.is_complex():
        n = n.to(field.dtype)
    else:
        field = field.to(DT)
    return field - (field * n).sum(-1, keepdim=True) * n


def fields(modes, k, port):
    """(e_t, g) of mode k at the port's points, tangential parts, complex128."""
    e = tangential(modes.profile(k), port.normal).to(C128)
    g = tangential(modes.admittance_profile(k), port.normal).to(C128)
    return e, g


def l2(field, w):
    return float(((field.abs() ** 2).sum(-1) * torch.as_tensor(w).detach().cpu().to(DT)).sum().sqrt())


def relative_offdiag(M):
    """max_{k != l} |M_kl| / sqrt(|M_kk M_ll|)."""
    M = torch.as_tensor(M).detach().cpu().to(C128)
    d = torch.diagonal(M).abs().sqrt()
    out = (M.abs() / torch.outer(d, d)).fill_diagonal_(0)
    return float(out.max()) if out.numel() > 1 else 0.0


def names_k0(message, k0):
    """Whether an error message names the frequency or k0 (any of a few printed forms)."""
    f = k0 * PM.C0 / (2 * math.pi)
    for v in (k0, f, f / 1e9):
        for fmt in ("%r", "%.6g", "%.5g", "%.4g", "%.3g", "%g", "%.2f", "%.1f"):
            if fmt % v in message:
                return True
    return False


# ======================================================================================
# geometries (all from connectivity)
# ======================================================================================
#: the homogeneous rectangle of the rate tests: TE10, TE01, TE20 apart, TE11 / TM11 analytically degenerate
RA, RB, RF = 0.02, 0.011, 18e9
#: the bottom-half-loaded guide (E-plane slab eps_r = 4 in 0 < y < b / 2), 10 GHz
LA, LB, LD, LEPS, LF = 0.02, 0.01, 0.005, 4.0, 10e9
LOADED = PM.LoadedGuide(LA, LB, LD, LEPS)
LK0 = PM.k0_of(LF)


@functools.lru_cache(maxsize=None)
def rect_layer(n, a=RA, b=RB):
    """One layer of the rectangle a x b with 2n x n cells."""
    return PM.layer_mesh(a, b, 2 * n, n)


@functools.lru_cache(maxsize=None)
def loaded_layer(n):
    """(mesh, eps [E]): one layer of the loaded guide with 2n x n cells (the interface y = b / 2 a grid plane)."""
    mesh = PM.layer_mesh(LA, LB, 2 * n, n)
    eps = torch.where(PM.cells_where(mesh, lambda x, y, z: y < LD), LEPS, 1.0).to(DT)
    return mesh, eps


@functools.lru_cache(maxsize=None)
def square_layer(n, a=0.02):
    """One layer of the square a x a, Kuhn cells (symmetric under x <-> y only)."""
    return PM.layer_mesh(a, a, n, n)


@functools.lru_cache(maxsize=None)
def crisscross_square(n, a=0.02):
    """One layer of the square a x a on my C4v-symmetric crisscross mesh (n x n squares, four triangles each)."""
    return PM.crisscross_box(a, a, n, n, a / n)


class Volume:
    """A mesh, its N1curl space of degree k, the volume assembler and S = int curl E . curl F, M = int eps E . F
    (hand-made forms), the mask of the walls (side set pec) and helpers."""

    def __init__(self, mesh, k, eps_cell=None, pec_extra=None):
        self.mesh, self.k, self.eps = mesh, k, eps_cell
        self.V = FS(mesh, "N1curl", k)
        self.vol, self.S, self.M = PR.volume(self.V, eps_cell)
        self.N = self.V.n_dofs
        mask = self.vol.layout.boundary_mask("E", selector="pec").cpu()
        if pec_extra is not None:
            mask = mask | pec_extra
        self.pec = mask

    def A(self, k0):
        return self.S - (k0 * k0) * self.M

    def facets(self, name):
        return PM.side_facets(self.mesh, name)


_VOLUMES = {}


def volume(key, builder, k):
    """A cached Volume keyed by (key, k); ``builder()`` returns (mesh, eps or None)."""
    if (key, k) not in _VOLUMES:
        mesh, eps = builder()
        _VOLUMES[key, k] = Volume(mesh, k, eps)
    return _VOLUMES[key, k]


def straight_loaded(n, length=0.015):
    """(mesh, eps): the loaded guide over [0, length] with 2n x n cells across and h = a / (2n) along z."""
    h = LA / (2 * n)
    mesh = PM.box(PM.grid(0, LA, 2 * n), PM.grid(0, LB, n), PM.stops([0.0, length], h))
    eps = torch.where(PM.cells_where(mesh, lambda x, y, z: y < LD), LEPS, 1.0).to(DT)
    return mesh, eps


def step_guide(n, L1=0.015, L2=0.015):
    """(mesh, eps): the E-plane step: empty for z < 0, loaded (eps_r in y < b/2) for z > 0; port1 at z = -L1 (empty
    side), port2 at z = L2 (loaded side); 2n x n cells across, h = a / (2n) along z."""
    h = LA / (2 * n)
    mesh = PM.box(PM.grid(0, LA, 2 * n), PM.grid(0, LB, n), PM.stops([-L1, 0.0, L2], h))
    eps = torch.where(PM.cells_where(mesh, lambda x, y, z: (y < LD) & (z > 0)), LEPS, 1.0).to(DT)
    return mesh, eps


# ======================================================================================
# solves
# ======================================================================================
def scipy_solve(mask):
    """solve(A, rhs) for PortSystem.sparameters: x = 0 on ``mask`` (bool [N + K']), SciPy's LU on the rest."""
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


def system_solve(system, pec):
    """The solve of PortSystem.sparameters with E = 0 on the walls (the extra unknowns never constrained)."""
    return scipy_solve(system.mask(pec))


def dense_of(A):
    """A SparseMatrix as a dense complex128 numpy array (duplicates summed)."""
    n = A.shape[0]
    out = np.zeros((n, A.shape[1]), dtype=np.complex128)
    np.add.at(out, (A.row_indices.cpu().numpy(), A.col_indices.cpu().numpy()),
              A.values.detach().cpu().to(C128).numpy())
    return out


def mode_vectors(modes, trace, tol=1e-10):
    """X [N, K] (complex): my projection of every profile onto the port's 3-D trace space (a PortTrace on the
    port's facets at the modes' quadrature order); the profile must lie in that space (residual below ``tol``)."""
    cols = []
    for k in range(count(modes)):
        X, err = trace.project(modes.profile(k))
        assert err < tol, "the profile of mode %d is not in the trace space of the port (residual %.1e)" % (k, err)
        cols.append(X)
    return torch.stack(cols, 1)


class LayerPort:
    """port_modes on a mesh, a MultiModeWavePort on the same facets (an assembler of one N1curl field of the
    modes' degree), my PortTrace there (its points checked against the port's) and my projections X of the
    profiles. ``kwargs`` go to port_modes."""

    def __init__(self, mesh, facets, k0, k=1, eps=None, port_kwargs=None, **kwargs):
        self.mesh, self.k0, self.k = mesh, k0, k
        self.modes = port_modes(mesh, facets, k0, eps=eps, degree=k, **kwargs)
        self.V = FS(mesh, "N1curl", k)
        self.vol = PR.volume(self.V, None)[0]
        self.port = MMWP(self.vol, facets, self.modes, **(port_kwargs or {}))
        ids = PM.side_facets(mesh, facets) if isinstance(facets, str) else torch.as_tensor(facets).long()
        self.trace = PM.PortTrace(self.V, ids, int(self.modes.quadrature_order))
        assert tuple(self.trace.x.shape) == tuple(self.port.x.shape), "the port's points are not my facet rule's"
        assert float((self.trace.x - self.port.x.detach().cpu().to(DT)).abs().max()) <= 1e-12 * float(
            self.trace.x.abs().max()), "the port's points are not those of my facet rule"
        self.K = count(self.modes)
        self.X = mode_vectors(self.modes, self.trace)

    def R(self):
        return self.port.columns.detach().cpu().to(C128)

    def fields(self, k):
        return fields(self.modes, k, self.port)

    def free(self):
        return ~self.port.dirichlet.detach().cpu()


def random_complex(seed, *shape):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=gen, dtype=DT) + 1j * torch.randn(*shape, generator=gen, dtype=DT)
