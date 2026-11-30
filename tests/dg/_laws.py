"""Meshes, spaces and test laws of the DG tests.

The user functions of the test laws are plain module-level functions of their parameters, called both by
the laws (subclasses of ``ConservationLaw``, built lazily because the feature may not exist yet) and by my
dense references in ``_reference_dg.py``. The built classes are module globals under their own names, so
that laws pickle.
"""
import numpy as np
import torch

from ..space import _reference as R
from . import _reference_dg as G
from ._reference_dg import DT

# ======================================================================================
# meshes and spaces
# ======================================================================================
_MESHES = {}
_SPACES = {}

#: hand-made meshes of three cells (sizes differ, both orientations), straight or curved
HAND = {"hand2": (2, False), "hand2c": (2, True), "hand3": (3, False), "hand3c": (3, True)}


def mesh(name):
    """A cached mesh: a fixture of tests/space/_reference.py (with its side sets) or a hand-made one."""
    if name in R.BUILDERS:
        return R.fixture(name)
    if name not in _MESHES:
        D, curved = HAND[name]
        _MESHES[name] = G.hand_mesh(D, order=2 if curved else 1, curved=curved)
    return _MESHES[name]


def fresh_mesh(name):
    """A new mesh object of the fixture (for tests that change or compare meshes)."""
    if name in R.BUILDERS:
        return R.fresh(name)
    D, curved = HAND[name]
    return G.hand_mesh(D, order=2 if curved else 1, curved=curved)


def dim(name):
    return mesh(name).entities.dim


def mesh_order(name):
    return R.element_type2order[mesh(name).default_element_type]


def space(name, degree):
    """A cached "DG" space of the given degree on mesh(name)."""
    key = (name, degree)
    if key not in _SPACES:
        from tensormesh.space import FunctionSpace
        _SPACES[key] = FunctionSpace(mesh(name), "DG", degree)
    return _SPACES[key]


def two_groups(m):
    """{"a": every other boundary facet (ascending), "b": the others}, facet id tensors."""
    bf = m.entities.boundary_facets.cpu()
    return {"a": bf[0::2].clone(), "b": bf[1::2].clone()}


def orders_of(law):
    return law.quadrature_order, law.facet_quadrature_order


def random_state(V, C, seed, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    return scale * torch.randn(V.n_dofs, C, generator=g, dtype=DT)


def euler_state(V, seed, speed=0.4, rho=(0.8, 1.2), pressure=(0.8, 1.2)):
    """Admissible conservative DOFs (every DOF a state with rho, p in the ranges, |v_i| <= speed); for p <= 2
    the interpolated states stay admissible at every quadrature point."""
    g = torch.Generator().manual_seed(seed)
    return G.random_euler_states((V.n_dofs,), V.dim, g, rho=rho, speed=speed, pressure=pressure)


# ======================================================================================
# plain user functions
# ======================================================================================
def scalar_flux(u, x, t, b):
    """F = (s + 0.3 s^2)(1 + 0.1 sum x)(1 + 0.2 t) b: nonlinear, depends on x and t; [..., 1, D]."""
    s = u[..., 0]
    k = (1 + 0.1 * x.sum(-1)) * (1 + 0.2 * t)
    return ((s + 0.3 * s * s) * k)[..., None, None] * b


def scalar_speed(u, n, x, t, b):
    """|dF/du . n| = |1 + 0.6 s| (1 + 0.1 sum x)(1 + 0.2 t) |b . n|, [...]."""
    s = u[..., 0]
    k = (1 + 0.1 * x.sum(-1)) * (1 + 0.2 * t)
    return (1 + 0.6 * s).abs() * k * (n * b).sum(-1).abs()


def scalar_source(u, x, t):
    return torch.sin(x[..., :1]) - 0.5 * u + 0.1 * t


def scalar_exterior(u, n, x, t):
    """The exterior state, without the batch dimensions: [*points, 1]."""
    return torch.cos(x[..., 1:2]) + 0.2 * t


SYSTEM_C = 3


def system_matrix(D):
    g = torch.Generator().manual_seed(1234 + D)
    return torch.randn(D, SYSTEM_C, SYSTEM_C, generator=g, dtype=DT) * 0.5


def system_flux(u, x, t, A):
    """F[c, d] = sum_k A[d, c, k] u_k + 0.1 (d + 1) u_c u_{c-1}: [..., 3, D]."""
    D = A.shape[0]
    lin = torch.einsum("dck,...k->...cd", A, u)
    w = torch.arange(1, D + 1, dtype=u.dtype, device=u.device)
    return lin + 0.1 * (u * torch.roll(u, 1, -1))[..., :, None] * w


def system_numerical_flux(um, up, n, x, t, A):
    """Central flux plus a dissipation that depends on x (not Rusanov): [..., 3]."""
    Fm = (system_flux(um, x, t, A) * n[..., None, :]).sum(-1)
    Fp = (system_flux(up, x, t, A) * n[..., None, :]).sum(-1)
    alpha = 1.5 + 0.2 * (x * x).sum(-1, keepdim=True)
    return 0.5 * (Fm + Fp) - 0.5 * alpha * (up - um)


def system_boundary_flux(name, u, n, x, t, A):
    """Group "a": F(u) . n + 0.3 u; any other group: F(u) . n - 0.2 cos(x_0) (the same in every component)."""
    F = (system_flux(u, x, t, A) * n[..., None, :]).sum(-1)
    if name == "a":
        return F + 0.3 * u
    return F - 0.2 * torch.cos(x[..., :1])


# ======================================================================================
# lazily built test laws
# ======================================================================================
_BUILT = {}


def law_class(name, maker=None):
    """The test law ``name``, built once from ``maker(ConservationLaw)`` (or the maker registered below) and
    published as a module global of that name (so that it pickles)."""
    if name not in _BUILT:
        cls = (maker or _MAKERS[name])(G.dg("ConservationLaw"))
        cls.__module__ = __name__
        cls.__name__ = cls.__qualname__ = name
        globals()[name] = cls
        _BUILT[name] = cls
    return _BUILT[name]


def _scalar(Base):
    class Scalar(Base):
        components = 1

        def __post_init__(self, b):
            self.register_buffer("b", torch.as_tensor(b, dtype=self.dtype, device=self.device))

        def flux(self, u, x, t):
            return scalar_flux(u, x, t, self.b)

        def max_speed(self, u, n, x, t):
            return scalar_speed(u, n, x, t, self.b)

        def source(self, u, x, t):
            return scalar_source(u, x, t)

        def boundary_state(self, name, u, n, x, t):
            return scalar_exterior(u, n, x, t)
    return Scalar


def _system(Base):
    class System(Base):
        components = SYSTEM_C

        def __post_init__(self, A):
            self.register_buffer("A", torch.as_tensor(A, dtype=self.dtype, device=self.device))

        def flux(self, u, x, t):
            return system_flux(u, x, t, self.A)

        def numerical_flux(self, um, up, n, x, t):
            return system_numerical_flux(um, up, n, x, t, self.A)

        def boundary_flux(self, name, u, n, x, t):
            return system_boundary_flux(name, u, n, x, t, self.A)
    return System


_MAKERS = {"Scalar": _scalar, "System": _system}


SCALAR_B = [1.0, 0.5, -0.25]


def scalar_law(name, degree, groups=None, **kwargs):
    """A Scalar law on mesh(name) with b = SCALAR_B[:D] and the boundary groups (default two_groups)."""
    V = space(name, degree)
    groups = two_groups(V.mesh) if groups is None else groups
    return law_class("Scalar").from_space(V, SCALAR_B[:V.dim], boundary=groups, **kwargs)


def scalar_parts(D):
    """(flux, Rusanov flux, boundary flux) of the Scalar law as plain functions, for my references."""
    b = torch.tensor(SCALAR_B[:D], dtype=DT)

    def flux(u, x, t):
        return scalar_flux(u, x, t, b)

    def speed(u, n, x, t):
        return scalar_speed(u, n, x, t, b)
    nf = G.rusanov(flux, speed)

    def bflux(u, n, x, t):
        return nf(u, G.broadcast(scalar_exterior(u, n, x, t), u.shape), n, x, t)
    return flux, nf, bflux


def scalar_reference(V, U, t, groups, orders, points=None):
    """(volume, facet) of my dense residual for a Scalar law on V with the boundary groups {name: ids}."""
    flux, nf, bflux = scalar_parts(V.dim)
    return G.dense_residual(V.mesh, V.degree, V.cell_dofs, U, t, flux, nf, source=scalar_source,
                            groups=[(ids, bflux) for ids in groups.values()], orders=orders, points=points)


def system_law(name, degree, groups=None, **kwargs):
    V = space(name, degree)
    groups = two_groups(V.mesh) if groups is None else groups
    return law_class("System").from_space(V, system_matrix(V.dim), boundary=groups, **kwargs)


def system_reference(V, U, t, groups, orders, points=None):
    A = system_matrix(V.dim)

    def flux(u, x, t):
        return system_flux(u, x, t, A)

    def nf(um, up, n, x, t):
        return system_numerical_flux(um, up, n, x, t, A)
    bfl = [(ids, (lambda nm: lambda u, n, x, t: system_boundary_flux(nm, u, n, x, t, A))(name))
           for name, ids in groups.items()]
    return G.dense_residual(V.mesh, V.degree, V.cell_dofs, U, t, flux, nf, groups=bfl, orders=orders, points=points)


def euler_boundary_flux(cond, riemann, gamma=G.GAMMA):
    """B(u, n, x, t) = Fhat(u, u_b, n) for a condition "wall", a constant state [C] or a callable (x, t)."""
    nf = G.hllc_toro if riemann == "hllc" else G.euler_rusanov

    def B(u, n, x, t):
        if isinstance(cond, str):
            ub = G.euler_wall_state(u, n)
        elif callable(cond):
            ub = G.broadcast(cond(x, t), u.shape)
        elif isinstance(cond, torch.Tensor):
            ub = G.broadcast(cond.detach().cpu().to(DT), u.shape)
        else:                                            # a sequence or array: in float64, never via float32
            ub = G.broadcast(torch.tensor(np.asarray(cond, dtype=np.float64), dtype=DT), u.shape)
        return nf(u, ub, n, gamma)
    return B


def euler_reference(V, U, t, riemann, groups, conditions, orders, gamma=G.GAMMA, points=None):
    """(volume, facet) of my dense residual for CompressibleEuler on V with the boundary groups {name: ids} and
    the conditions {name: "wall" | state [C] | callable(x, t)}."""
    def flux(u, x, t):
        return G.euler_flux(u, gamma)

    def nf(um, up, n, x, t):
        return (G.hllc_toro if riemann == "hllc" else G.euler_rusanov)(um, up, n, gamma)
    bfl = [(ids, euler_boundary_flux(conditions[name], riemann, gamma)) for name, ids in groups.items()]
    return G.dense_residual(V.mesh, V.degree, V.cell_dofs, U, t, flux, nf, groups=bfl, orders=orders, points=points)
