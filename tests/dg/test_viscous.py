"""Tests of the viscous terms of ``ConservationLaw`` (BR2): liftings, the viscous residual, its properties, the fused
path, the private hooks, ``time_step``, gradients, devices, caches and errors.

Specification: sections 2.1, 3.1 to 3.3 and 4 (tests 1, 2, 3, 5, 7) of the viscous design (draft 3), with sections 6
and 7 (normative; 7 over 6): has_viscous (6.1), the hooks with cells and a per-call context (6.2, 7.1), time_step
with max(1, eta / (D + 1)) and viscous_step_factor (6.3, 7.6), symmetry on straight cells only (6.4), the fused path
(6.5, 7.4), the interface details and errors (6.7, 7.8), the additions of 6.9 (sorted frame, det J < 0, curved cells,
compactness, empty meshes and groups, the fused path against the split methods).

Every expected value comes from ``_viscous_reference.py``: my own bases, facet geometry, matching points, normals and
exact mass matrices (tests/space/_reference.py), my own liftings by dense solves, my own BR2 residual and time step --
never from the law. Skipped with "feature not implemented yet" while ConservationLaw has no lifted_gradient; the
periodic checks also while tensormesh.Mesh has no make_periodic (unit 7a).
"""
import copy
import math

import numpy as np
import pytest
import torch
import torch.nn as nn

from ..space import _reference as R
from . import _reference_dg as G
from . import _viscous_reference as V
from ._viscous_reference import DT, close, needs_cuda, needs_periodic, needs_viscous

pytestmark = needs_viscous


# ======================================================================================
# test laws (built lazily: the feature may not exist)
# ======================================================================================
def state_a(u, n, x, t):
    """The viscous boundary state of group "a": depends on u, x and t, [..., 2]."""
    return torch.stack([torch.cos(x[..., 0]) + 0.2 * t + 0.1 * u[..., 1], 0.5 + 0.3 * u[..., 0] * x[..., -1]], -1)


def state_b(u, n, x, t):
    """The viscous boundary state of group "b": a constant without batch dimensions, [2]."""
    return torch.tensor([0.3, -0.2], dtype=x.dtype, device=x.device)


def robin_b(u, ub, q, n, x, t):
    """An overridden boundary viscous flux of group "b": [..., 2]. The viscous boundary state arrives broadcast to the
    shape of u (6.7), although state_b returns [C]."""
    assert tuple(ub.shape) == tuple(u.shape), "the viscous boundary state is not broadcast: %s" % (tuple(ub.shape),)
    qn = (q * n[..., None, :]).sum(-1)
    return 0.4 * (u - ub) + 0.3 * qn + 0.1 * torch.sin(x[..., :1])


def diffusivity2(u, x, t):
    """A state- and x-dependent bound for the nonlinear flux (any non-negative function serves the formula tests)."""
    return 1.0 + 0.3 * u[..., 0] ** 2 + 0.05 * (x * x).sum(-1) + 0.1 * t


_CLASSES = {}


def law_class(name):
    if name in _CLASSES:
        return _CLASSES[name]
    Base = V.law_base()

    class Diff2(Base):
        """C = 2, no inviscid flux: the nonlinear viscous flux, states of groups "a" and "b"."""
        components = 2

        def viscous_flux(self, u, grad_u, x, t):
            return V.nonlinear_vflux(u, grad_u, x, t, None)

        def viscous_boundary_state(self, name, u, n, x, t):
            return (state_a if name == "a" else state_b)(u, n, x, t)

        def diffusivity(self, u, x, t):
            return diffusivity2(u, x, t)

    class Diff2Robin(Diff2):
        """Diff2 with an overridden boundary viscous flux on group "b" (the default on the others)."""

        def boundary_viscous_flux(self, name, u, ub, grad_u, n, x, t):
            if name == "b":
                return robin_b(u, ub, grad_u, n, x, t)
            return super().boundary_viscous_flux(name, u, ub, grad_u, n, x, t)

    class Heat(Base):
        """u_t = div(nu grad u), C = 1, nu a buffer; homogeneous Dirichlet data unless ``exterior`` is given."""
        components = 1

        def __post_init__(self, nu=1.0, exterior=None):
            self.register_buffer("nu", torch.as_tensor(nu, dtype=self.dtype, device=self.device))
            self.exterior = exterior

        def viscous_flux(self, u, grad_u, x, t):
            return self.nu * grad_u

        def viscous_boundary_state(self, name, u, n, x, t):
            if self.exterior is None:
                return torch.zeros((), dtype=self.dtype, device=self.device)
            if self.exterior == "neumann":
                return u
            return self.exterior(x, t)[..., None]

        def diffusivity(self, u, x, t):
            return self.nu

    class Anisotropic(Base):
        """G = A grad u with a constant A [C, D, C, D] (C = 2), the boundary state the interior trace (no jump)."""
        components = 2

        def __post_init__(self, A):
            self.register_buffer("A", torch.as_tensor(A, dtype=self.dtype, device=self.device))

        def viscous_flux(self, u, grad_u, x, t):
            return torch.einsum("cdke,...ke->...cd", self.A, grad_u)

        def viscous_boundary_state(self, name, u, n, x, t):
            return u

        def diffusivity(self, u, x, t):
            return torch.ones((), dtype=self.dtype, device=self.device)

    class AnisotropicExact(Anisotropic):
        """Anisotropic with the exact trace of a given function as the boundary state."""

        def __post_init__(self, A, exact):
            super().__post_init__(A)
            self.exact = exact

        def viscous_boundary_state(self, name, u, n, x, t):
            return self.exact(x)

    class Mixed(Diff2):
        """Diff2 plus an inviscid flux (Rusanov), a source, and the inviscid boundary states of the unit-5 tests."""

        def flux(self, u, x, t):
            b = torch.tensor([1.0, 0.5, -0.25][:x.shape[-1]], dtype=self.dtype, device=self.device)
            return mixed_flux(u, x, t, b)

        def max_speed(self, u, n, x, t):
            b = torch.tensor([1.0, 0.5, -0.25][:x.shape[-1]], dtype=self.dtype, device=self.device)
            return mixed_speed(u, n, x, t, b)

        def source(self, u, x, t):
            return mixed_source(u, x, t)

        def boundary_state(self, name, u, n, x, t):
            return mixed_exterior(u, n, x, t)

    class Inviscid(Base):
        """The Mixed law without viscous terms (has_viscous False), with a boundary state."""
        components = 2

        def flux(self, u, x, t):
            b = torch.tensor([1.0, 0.5, -0.25][:x.shape[-1]], dtype=self.dtype, device=self.device)
            return mixed_flux(u, x, t, b)

        def max_speed(self, u, n, x, t):
            b = torch.tensor([1.0, 0.5, -0.25][:x.shape[-1]], dtype=self.dtype, device=self.device)
            return mixed_speed(u, n, x, t, b)

        def boundary_state(self, name, u, n, x, t):
            return mixed_exterior(u, n, x, t)

    class InviscidFluxOnly(Inviscid):
        """An inviscid law whose class overrides boundary_flux and not boundary_state (no viscous boundary state)."""
        boundary_state = Base.boundary_state

        def boundary_flux(self, name, u, n, x, t):
            return u * 0.5

    class NoViscousState(Base):
        """A viscous law without viscous_boundary_state and boundary_state (and without diffusivity)."""
        components = 1

        def viscous_flux(self, u, grad_u, x, t):
            return grad_u

    class HookDiffusivity(Heat):
        """Heat without a public diffusivity: the private hook gives a per-cell value (7.1, 6.2)."""
        diffusivity = Base.diffusivity

        def __post_init__(self, nu=1.0, exterior=None, factors=None):
            super().__post_init__(nu, exterior)
            self.register_buffer("factors", torch.as_tensor(factors, dtype=self.dtype, device=self.device))

        def _diffusivity_at(self, u, x, t, cells, context):
            f = self.factors if cells is None else self.factors[cells]
            return (self.nu * f)[:, None] * torch.ones_like(u[..., 0])

    for cls in (Diff2, Diff2Robin, Heat, Anisotropic, AnisotropicExact, Mixed, Inviscid, InviscidFluxOnly,
                NoViscousState, HookDiffusivity):
        _CLASSES[cls.__name__] = cls
    return _CLASSES[name]


def mixed_flux(u, x, t, b):
    """F_c = (u_c + 0.2 u_0 u_c)(1 + 0.1 sum x) b: [..., 2, D]."""
    k = 1 + 0.1 * x.sum(-1)
    return ((u + 0.2 * u[..., :1] * u) * k[..., None])[..., None] * b


def mixed_speed(u, n, x, t, b):
    k = 1 + 0.1 * x.sum(-1)
    return (1 + 0.4 * u[..., 0].abs() + 0.2 * u[..., 1].abs()) * k * (n * b).sum(-1).abs()


def mixed_source(u, x, t):
    return torch.sin(x[..., :1]) - 0.5 * u + 0.1 * t


def mixed_exterior(u, n, x, t):
    return torch.stack([torch.cos(x[..., 1]) + 0.2 * t, 0.4 - 0.1 * x[..., 0]], -1)


def ref_groups(groups, robin=False):
    """The groups of Diff2 / Diff2Robin for dense_br2."""
    out = []
    for name, ids in groups.items():
        state = state_a if name == "a" else state_b
        bflux = None
        if robin and name == "b":
            bflux = (lambda u, ub, q, n, x, t, cells: robin_b(u, ub, q, n, x, t))
        out.append((ids, state, bflux))
    return out


def nonlinear(u, q, x, t, cells):
    return V.nonlinear_vflux(u, q, x, t, cells)


def orders(law):
    return law.quadrature_order, law.facet_quadrature_order


MESHES = {
    "chain2": lambda: V.chain_mesh(2),
    "chain2c": lambda: V.chain_mesh(2, curved=True),
    "hand2": lambda: V.hand_mesh(2),
    "hand2c": lambda: V.hand_mesh(2, curved=True),
    "hand3": lambda: V.hand_mesh(3),
    "hand3c": lambda: V.hand_mesh(3, curved=True),
    "chain3c": lambda: V.chain_mesh(3, curved=True),
    "small-tri": lambda: V.fixture("small-tri"),
    "small-tri6c": lambda: V.fixture("small-tri6c"),
    "small-tet": lambda: V.fixture("small-tet"),
}


def mesh(name):
    return MESHES[name]()


def diff2(name, p, robin=False, family="DG", **kwargs):
    m = mesh(name)
    W = V.space(m, p, family if family == "DG" else V.SortedDG(p))
    groups = V.two_groups(m)
    law = law_class("Diff2Robin" if robin else "Diff2").from_space(W, boundary=groups, **kwargs)
    return law, groups


# ======================================================================================
# construction: viscous_penalty, has_viscous, p = 0, missing methods
# ======================================================================================
# catches (2.1, 6.7): another default penalty than D + 2, a penalty not stored as a float, bool / non-real values
# accepted, non-positive / NaN / infinite values accepted, the penalty validated on viscous laws only
@pytest.mark.parametrize("name", ["hand2", "hand3"])
def test_viscous_penalty_default_and_validation(name):
    m = mesh(name)
    D = m.entities.dim
    W = V.space(m, 1)
    law = law_class("Diff2").from_space(W, boundary=V.two_groups(m))
    assert isinstance(law.viscous_penalty, float) and law.viscous_penalty == D + 2
    inviscid = law_class("Inviscid").from_space(W)
    assert isinstance(inviscid.viscous_penalty, float) and inviscid.viscous_penalty == D + 2
    given = law_class("Diff2").from_space(W, boundary=V.two_groups(m), viscous_penalty=7)
    assert isinstance(given.viscous_penalty, float) and given.viscous_penalty == 7.0
    for Cls, kwargs in ((law_class("Diff2"), dict(boundary=V.two_groups(m))), (law_class("Inviscid"), {})):
        for bad in (True, False, "3", 2 + 1j, [3.0]):
            with pytest.raises(TypeError):
                Cls.from_space(W, viscous_penalty=bad, **kwargs)
        for bad in (0, 0.0, -1.0, float("nan"), float("inf"), -float("inf")):
            with pytest.raises(ValueError):
                Cls.from_space(W, viscous_penalty=bad, **kwargs)


# catches (6.1, 1 constraint 1): has_viscous not "the class overrides viscous_flux" by default; an inviscid law that
# gets viscous behaviour (requirements, NotImplementedError on p = 0)
def test_has_viscous_default():
    W = V.space(mesh("hand2"), 1)
    assert law_class("Diff2").from_space(W, boundary=V.two_groups(W.mesh)).has_viscous is True
    assert law_class("Inviscid").from_space(W).has_viscous is False
    assert law_class("InviscidFluxOnly").from_space(W).has_viscous is False
    euler = V.dg("CompressibleEuler").from_space(W, conditions={"boundary": "wall"})
    assert euler.has_viscous is False
    p0 = V.space(mesh("hand2"), 0)
    law = law_class("Inviscid").from_space(p0)                         # p = 0 stays available without viscous terms
    U = V.random_state(p0, 2, seed=1)
    assert torch.isfinite(law.rhs(U)).all()


# catches (2.1, 6.1): p = 0 with viscous terms not rejected at construction (NotImplementedError)
@pytest.mark.parametrize("D", [2, 3])
def test_p0_with_viscous_terms_raises(D):
    m = mesh("hand2" if D == 2 else "hand3")
    with pytest.raises(NotImplementedError):
        law_class("Diff2").from_space(V.space(m, 0), boundary=V.two_groups(m))
    with pytest.raises(NotImplementedError):
        law_class("Heat").from_space(V.space(m, 0))


VISCOUS_METHODS = ("viscous_volume_residual", "viscous_facet_residual", "volume_residual", "facet_residual",
                   "residual", "rhs", "lifted_gradient", "time_step")


# catches (6.7, 7.1, 7.8): the missing viscous boundary state not detected on the class by one of the methods (also
# on an empty mesh with an empty declared group); time_step without diffusivity; viscous_volume_residual /
# viscous_facet_residual on an inviscid law; lifted_gradient on an inviscid law without a viscous boundary state;
# a law without a boundary group needing a boundary state
@pytest.mark.parametrize("empty", [False, True])
def test_missing_methods(empty):
    if empty:
        m = R.empty_mesh(2)
        groups = {"wall": []}
    else:
        m = mesh("hand2")
        groups = None
    W = V.space(m, 1)
    law = law_class("NoViscousState").from_space(W, boundary=groups)
    U = torch.zeros(W.n_dofs, 1, dtype=DT)
    for method in VISCOUS_METHODS:
        with pytest.raises(NotImplementedError):
            getattr(law, method)(U)
    heat_like = law_class("Heat").from_space(W, boundary=groups)
    heat_like.lifted_gradient(U)
    heat_like.residual(U)
    no_diffusivity = type("NoDiffusivity", (law_class("Heat"),), {"diffusivity": V.law_base().diffusivity})
    with pytest.raises(NotImplementedError):
        no_diffusivity.from_space(W, boundary=groups).time_step(U)
    no_diffusivity.from_space(W, boundary=groups).residual(U)       # the residual does not need it
    inviscid = law_class("Inviscid").from_space(W, boundary=groups)
    U2 = torch.zeros(W.n_dofs, 2, dtype=DT)
    for method in ("viscous_volume_residual", "viscous_facet_residual"):
        with pytest.raises(NotImplementedError):
            getattr(inviscid, method)(U2)
    inviscid.lifted_gradient(U2)                                      # any law with a viscous boundary state
    flux_only = law_class("InviscidFluxOnly").from_space(W, boundary=groups)
    with pytest.raises(NotImplementedError):
        flux_only.lifted_gradient(U2)
    flux_only.residual(U2)                                            # the inviscid residual is unchanged


# catches (2.1 with unit 5 9.4 / 10.8): a viscous_flux of the wrong shape accepted (it returns the full shape), results
# of viscous_boundary_state / boundary_viscous_flux / diffusivity that broadcast from the right (a constant [C], a
# Python number) refused or not broadcast to the batch
def test_result_shapes_of_the_new_user_functions():
    m = mesh("hand2")
    W = V.space(m, 1)
    groups = V.two_groups(m)
    Bad = type("BadShape", (law_class("Diff2"),), {"viscous_flux": lambda self, u, grad_u, x, t: grad_u[..., 0]})
    U = torch.stack([V.random_state(W, 2, seed=5), V.random_state(W, 2, seed=6)])
    with pytest.raises(ValueError):
        Bad.from_space(W, boundary=groups).residual(U)

    class Broadcasting(law_class("Diff2")):
        def boundary_viscous_flux(self, name, u, ub, grad_u, n, x, t):
            return torch.tensor([0.25, -0.5], dtype=self.dtype, device=self.device)        # [C]

        def diffusivity(self, u, x, t):
            return 0.5                                                                       # a Python number
    law = Broadcasting.from_space(W, boundary=groups)
    const = lambda u, ub, q, n, x, t, cells: torch.tensor([0.25, -0.5], dtype=DT)
    ref = V.dense_br2(W, U, 0.0, nonlinear, [(ids, state_a if nm == "a" else state_b, const)
                                             for nm, ids in groups.items()], orders(law), law.viscous_penalty)
    close(law.residual(U), ref["volume"] + ref["facet"], what="a constant boundary viscous flux, broadcast")
    want = heat_time_step_reference(law, U, 0.0, 0.5, lambda u, x, t, c: torch.full(u.shape[:-1], 0.5, dtype=DT),
                                    [(ids, state_a if nm == "a" else state_b) for nm, ids in groups.items()])
    close(law.time_step(U), want, rtol=1e-12, atol=0, what="a Python number as diffusivity")


# ======================================================================================
# test 1: liftings
# ======================================================================================
# catches (3.1, test 1, 6.9): a lifting with the wrong sign, without the factor 1/2 on interior facets or 1 on the
# boundary, with the boundary state not entering the jump, the plus side's lifting taken from the minus side, the
# normal reversed, det J instead of |det J| (cells of both orientations), the affine shortcut on curved cells, the
# mass of another rule, liftings missing in the lifted gradient, eta in the lifted gradient, the viscous boundary
# state not broadcast (group "b" returns [C]): lifted_gradient against my dense liftings, batched, at a time t != 0
@pytest.mark.parametrize("name", ["chain2", "hand2", "hand2c", "hand3", "hand3c", "chain3c"])
@pytest.mark.parametrize("p", [1, 2])
def test_lifted_gradient_against_dense_reference(name, p):
    if name in ("hand3c", "chain3c") and p == 2:
        pytest.skip("cost: curved tetrahedra at p = 1 only")
    law, groups = diff2(name, p)
    W = law.space
    U = torch.stack([V.random_state(W, 2, seed=10 + p), V.random_state(W, 2, seed=20 + p)])
    t = 0.37
    ref = V.dense_br2(W, U, t, nonlinear, ref_groups(groups), orders(law), law.viscous_penalty, need_residual=False)
    got = law.lifted_gradient(U, t)
    assert tuple(got.shape) == tuple(ref["lifted"].shape)
    close(got, ref["lifted"], what="lifted_gradient")
    close(law.lifted_gradient(U[1], torch.tensor(t, dtype=DT)), ref["lifted"][1], what="unbatched, t a tensor")
    assert float(ref["L"].abs().max()) > 1e-2 * float(ref["grad"].abs().max()), "the data must jump"


# catches (6.9): the liftings of a sorted-frame discontinuous family (several table rows) read with the wrong rows,
# straight and curved
@pytest.mark.parametrize("name", ["hand2", "hand2c", "hand3"])
def test_lifted_gradient_sorted_frame(name):
    law, groups = diff2(name, 2, family="sorted")
    W = law.space
    U = V.random_state(W, 2, seed=31)
    ref = V.dense_br2(W, U, 0.2, nonlinear, ref_groups(groups), orders(law), law.viscous_penalty, need_residual=False)
    close(law.lifted_gradient(U, 0.2), ref["lifted"], what="lifted_gradient, sorted frame")


# catches (3.1, test 1): a nonzero lifting of continuous data that matches the boundary state (the trace returned by
# viscous_boundary_state, or the exact polynomial on straight cells), straight and curved cells
@pytest.mark.parametrize("name", ["small-tri", "small-tri6c", "hand3c", "small-tet"])
def test_lifted_gradient_of_continuous_data(name):
    m = mesh(name)
    p = 2 if name != "hand3c" else 1
    W = V.space(m, p)
    A = torch.zeros(2, W.dim, 2, W.dim, dtype=DT)
    law = law_class("Anisotropic").from_space(W, A)                  # boundary state: the trace itself

    def g(x):
        return torch.stack([torch.sin(1.3 * x[..., 0] + 0.4) * torch.cos(0.7 * x[..., -1]), x[..., 0] * x[..., 1]], -1)
    U = V.nodal_state(W, g)
    T = V.tables(W, law.quadrature_order)
    cd = torch.as_tensor(W.cell_dofs).long()
    grad = torch.einsum("eqnd,enc->eqcd", T["der"], U[cd])
    close(law.lifted_gradient(U), grad, rtol=1e-10, atol=1e-11, what="continuous data: lifted = broken gradient")
    if p == 2 and name in ("small-tri", "small-tet"):
        def poly(x):                                                   # degree 2: reproduced by the interpolant
            return torch.stack([1 + x[..., 0] * x[..., 1] - 0.5 * x[..., 1] ** 2, 0.3 * x[..., 0] - x[..., -1] ** 2], -1)
        exact = law_class("AnisotropicExact").from_space(W, A, poly)
        Up = V.nodal_state(W, poly)
        gp = torch.einsum("eqnd,enc->eqcd", T["der"], Up[cd])
        close(exact.lifted_gradient(Up), gp, rtol=1e-10, atol=1e-11, what="exact boundary state")


# catches (6.7, 7.8): lifted_gradient refused at p = 0 or on inviscid laws; the Green-Gauss gradient of p = 0 data
# (the lifting alone) wrong
@pytest.mark.parametrize("name", ["hand2", "hand3c"])
def test_lifted_gradient_p0_inviscid(name):
    m = mesh(name)
    W = V.space(m, 0)
    law = law_class("Inviscid").from_space(W, boundary=V.two_groups(m))
    U = V.random_state(W, 2, seed=41)
    groups = [(ids, mixed_exterior, None) for ids in V.two_groups(m).values()]
    ref = V.dense_br2(W, U, 0.1, nonlinear, groups, orders(law), law.viscous_penalty, need_residual=False)
    close(law.lifted_gradient(U, 0.1), ref["lifted"], what="p = 0: the lifting alone")
    assert float(ref["grad"].abs().max()) == 0.0


# ======================================================================================
# test 2: the viscous residual
# ======================================================================================
# catches (3.2, test 2, 6.9, 7.4): a wrong sign of the volume term or of either side of an interior facet or of the
# boundary term, the global lifting missing in the volume term or multiplied by eta, eta on the wrong term, the global
# lifting instead of eta r_f on facets (BR1), the plus side's lifting from the minus side, the central flux with one
# gradient, u- instead of u_b in the boundary viscous flux, the default boundary_viscous_flux not G(u_b, q) . n, an
# overridden boundary_viscous_flux not used, det J instead of |det J|, the affine shortcut on curved cells; volume /
# facet / residual / rhs against my dense BR2 residual with a nonlinear state-dependent G, batched, on cells of both
# orientations, straight and curved, 2-D and 3-D, with the default and a given penalty
@pytest.mark.parametrize("name", ["chain2", "hand2", "hand2c", "hand3", "hand3c"])
@pytest.mark.parametrize("p", [1, 2])
@pytest.mark.parametrize("robin", [False, True])
def test_viscous_residual_against_dense_reference(name, p, robin):
    if name == "hand3c" and p == 2:
        pytest.skip("cost: curved tetrahedra at p = 1 only")
    penalty = None if not robin else 7.5
    law, groups = diff2(name, p, robin=robin, viscous_penalty=penalty)
    W = law.space
    U = torch.stack([V.random_state(W, 2, seed=50 + p), V.random_state(W, 2, seed=60 + p, scale=0.5)])
    t = 0.21
    ref = V.dense_br2(W, U, t, nonlinear, ref_groups(groups, robin), orders(law), law.viscous_penalty)
    close(law.viscous_volume_residual(U, t), ref["volume"], what="viscous_volume_residual")
    close(law.viscous_facet_residual(U, t), ref["facet"], what="viscous_facet_residual")
    close(law.volume_residual(U, t), ref["volume"], what="volume_residual (no flux, no source)")
    close(law.facet_residual(U, t), ref["facet"], what="facet_residual (no flux)")
    close(law.residual(U, t), ref["volume"] + ref["facet"], what="residual")
    M = V.mass_blocks(W)
    close(law.rhs(U, t), torch.stack([G.solve_blocks(M, W.cell_dofs, (ref["volume"] + ref["facet"])[b])
                                      for b in range(2)]), rtol=1e-9, atol=1e-9, what="rhs = M^-1 R")
    assert float(ref["facet"].abs().max()) > 1e-3 and float(ref["volume"].abs().max()) > 1e-3


# catches (6.9): the viscous residual of a sorted-frame family (table rows per cell_perm), straight and curved
@pytest.mark.parametrize("name", ["hand2", "hand2c", "hand3"])
def test_viscous_residual_sorted_frame(name):
    law, groups = diff2(name, 2, robin=True, family="sorted")
    W = law.space
    U = V.random_state(W, 2, seed=71)
    ref = V.dense_br2(W, U, 0.4, nonlinear, ref_groups(groups, True), orders(law), law.viscous_penalty)
    close(law.residual(U, 0.4), ref["volume"] + ref["facet"], what="residual, sorted frame")


# catches (2.1, 6.7, 1 constraint 1): the inviscid and viscous terms not added, the source dropped from
# volume_residual, the inviscid requirements lost: the Mixed law (flux, Rusanov, source, inviscid boundary states,
# viscous boundary states) equals my unit-5 dense residual plus my dense BR2 terms
@pytest.mark.parametrize("name", ["hand2c", "hand3", "small-tri"])
def test_inviscid_plus_viscous_residual(name):
    m = mesh(name)
    W = V.space(m, 2 if name != "hand3" else 1)
    groups = V.two_groups(m)
    law = law_class("Mixed").from_space(W, boundary=groups)
    U = V.random_state(W, 2, seed=81)
    t = 0.3
    D = W.dim
    b = torch.tensor([1.0, 0.5, -0.25][:D], dtype=DT)

    def flux(u, x, t):
        return mixed_flux(u, x, t, b)

    def speed(u, n, x, t):
        return mixed_speed(u, n, x, t, b)
    nf = G.rusanov(flux, speed)

    def bflux(u, n, x, t):
        return nf(u, G.broadcast(mixed_exterior(u, n, x, t), u.shape), n, x, t)
    vol_i, fac_i = G.dense_residual(m, W.degree, W.cell_dofs, U, t, flux, nf, source=mixed_source,
                                    groups=[(ids, bflux) for ids in groups.values()], orders=orders(law))
    ref = V.dense_br2(W, U, t, nonlinear, ref_groups(groups), orders(law), law.viscous_penalty)
    close(law.volume_residual(U, t), vol_i + ref["volume"], what="volume_residual = inviscid + viscous")
    close(law.facet_residual(U, t), fac_i + ref["facet"], what="facet_residual = inviscid + viscous")
    close(law.residual(U, t), vol_i + fac_i + ref["volume"] + ref["facet"], what="residual")
    close(law.viscous_volume_residual(U, t), ref["volume"], what="viscous_volume_residual alone")
    # 3.3.3: integral(rhs) = - int B (inviscid) + int S + int B^v
    bi = G.boundary_integrals(m, W.degree, W.cell_dofs, U, t, [(ids, bflux) for ids in groups.values()],
                              law.facet_quadrature_order)
    si = G.source_integral(m, W.degree, W.cell_dofs, U, t, mixed_source, law.quadrature_order)
    close(law.integral(law.rhs(U, t)), si - bi + ref["bint"], rtol=1e-10, atol=1e-11, what="conservation, all terms")


# catches (6.7): volume_residual without the source for a law without flux
def test_pure_diffusion_volume_residual_includes_source():
    W = V.space(mesh("hand2c"), 2)
    groups = V.two_groups(W.mesh)
    Cls = type("Diff2Source", (law_class("Diff2"),), {"source": lambda self, u, x, t: mixed_source(u, x, t)})
    law = Cls.from_space(W, boundary=groups)
    U = V.random_state(W, 2, seed=91)
    ref = V.dense_br2(W, U, 0.5, nonlinear, ref_groups(groups), orders(law), law.viscous_penalty)
    T = V.tables(W, law.quadrature_order)
    cd = torch.as_tensor(W.cell_dofs).long()
    uq = torch.einsum("eqn,enc->eqc", T["value"], U[cd])
    local = torch.einsum("eqn,eqc,eq->enc", T["value"], mixed_source(uq, T["x"], torch.tensor(0.5, dtype=DT)),
                         T["JxW"])
    S = torch.zeros_like(U)
    G._scatter(S, cd, local)
    close(law.volume_residual(U, 0.5), ref["volume"] + S, what="volume_residual = viscous volume + source")
    close(law.residual(U, 0.5), ref["volume"] + ref["facet"] + S, what="residual with the source")


# ======================================================================================
# test 3: consistency, symmetry and sign, conservation, compactness
# ======================================================================================
def anisotropic(D, seed=0):
    """A constant coupling tensor A [2, D, 2, D] (G_cd = sum_ke A_cdke d_e u_k), symmetric positive in (c d), (k e)."""
    g = torch.Generator().manual_seed(1000 + seed)
    B = torch.randn(2 * D, 2 * D, generator=g, dtype=DT)
    S = B @ B.T / (2 * D) + 0.5 * torch.eye(2 * D, dtype=DT)
    return S.reshape(2, D, 2, D)


# catches (3.3.1, test 3): an inconsistent viscous residual (wrong facet average, liftings of continuous data not
# zero, the boundary term not G(u_b, grad u) . n): for continuous piecewise linear data the residual is the
# distributional divergence tested with the averages, sum_f int_f [G . n] {phi_i}
@pytest.mark.parametrize("name", ["small-tri", "hand2", "small-tet"])
def test_consistency_continuous_p1(name):
    m = mesh(name)
    W = V.space(m, 1)
    A = anisotropic(W.dim)
    law = law_class("Anisotropic").from_space(W, A)

    def g(x):
        return torch.stack([torch.sin(1.3 * x[..., 0] + 0.4) + x[..., -1] ** 2, torch.exp(0.5 * x[..., 1])], -1)
    U = V.nodal_state(W, g)
    expected = V.consistency_rhs(W, A, U, orders(law))
    got = law.viscous_volume_residual(U) + law.viscous_facet_residual(U)
    close(got, expected, rtol=1e-10, atol=1e-11, what="R_v of continuous P1 data")
    assert float(expected.abs().max()) > 1e-3


# catches (3.3.1): M^-1 R_v not the L2 projection of div G for a global polynomial of degree p with its exact trace
# as boundary state (straight cells, G = A grad u, the default rules exact)
@pytest.mark.parametrize("name, p", [("small-tri", 1), ("small-tri", 2), ("small-tri", 3), ("hand2", 3),
                                     ("small-tet", 1), ("small-tet", 2)])
def test_consistency_polynomial(name, p):
    m = mesh(name)
    W = V.space(m, p)
    D = W.dim
    A = anisotropic(D, seed=p)
    exps = R.exponents(D, p)
    coef = torch.randn(2, len(exps), generator=V.gen(7 + p), dtype=DT)

    def poly(x):
        flat = x.reshape(-1, D).to(DT)
        vals, _ = R.monomials(flat, exps)
        return (vals @ coef.T).reshape(x.shape[:-1] + (2,))
    law = law_class("AnisotropicExact").from_space(W, A, poly)
    U = V.nodal_state(W, poly)

    def div_G(x):
        flat = x.reshape(-1, D).detach().clone().requires_grad_(True)
        u = poly(flat)
        grads = torch.stack([torch.autograd.grad(u[:, k].sum(), flat, create_graph=True)[0] for k in range(2)], 1)
        Gx = torch.einsum("cdke,nke->ncd", A, grads)
        div = torch.zeros(flat.shape[0], 2, dtype=DT)
        for c in range(2):
            for d in range(D):
                g, = torch.autograd.grad(Gx[:, c, d].sum(), flat, retain_graph=True, allow_unused=True)
                if g is not None:
                    div[:, c] += g[:, d].detach()
        return div.reshape(x.shape[:-1] + (2,))
    expected = V.projection_rhs(W, div_G, G.positive_order(G.cell_element(D), max(1, 2 * p)))
    got = law.viscous_volume_residual(U) + law.viscous_facet_residual(U)
    close(got, expected, rtol=1e-9, atol=1e-10, what="R_v = (div G, phi_i) for a polynomial of degree %d" % p)


def operator_matrix(law, n_dofs, C=1):
    """The matrix of u -> R_v(u) (linear for the Heat law with homogeneous data), by autograd."""
    u0 = torch.zeros(n_dofs, C, dtype=DT)

    def fn(u):
        return law.viscous_volume_residual(u) + law.viscous_facet_residual(u)
    J = torch.autograd.functional.jacobian(fn, u0)
    return J.reshape(n_dofs * C, n_dofs * C)


#: meshes on which the spectrum is measured (straight cells only, 6.4)
SPECTRUM_MESHES = [("hand2", 1), ("hand2", 2), ("chain2", 1), ("small-tri", 1), ("small-tri", 2), ("hand3", 1),
                   ("small-tet", 1)]


# catches (3.3.2, 6.4, test 3): a non-symmetric operator (the volume term without the global lifting, eta on the wrong
# term, the plus side's lifting from the minus side, a wrong lifting factor), an operator that is not negative definite
# with Dirichlet data at the default penalty and at 2 (D + 2)
@pytest.mark.parametrize("name, p", SPECTRUM_MESHES)
def test_symmetry_and_definiteness(name, p):
    m = mesh(name)
    W = V.space(m, p)
    for penalty in (None, 2.0 * (W.dim + 2)):
        law = law_class("Heat").from_space(W, nu=0.7, viscous_penalty=penalty)
        A = operator_matrix(law, W.n_dofs)
        scale = float(A.abs().max())
        close(A, A.T, rtol=0, atol=1e-12, what="symmetry (penalty %s)" % penalty)
        ev = torch.linalg.eigvalsh(0.5 * (A + A.T))
        assert float(ev.max()) < -1e-8 * scale, "not negative definite with Dirichlet data: %r" % float(ev.max())


# catches (3.3.2, test 3): a penalty that does not enter the operator (eta ignored, or always the default): far below
# the threshold D + 1 a positive eigenvalue appears on a mesh found here; the test reports the largest eigenvalue on
# every candidate mesh and fails only if none shows one (it would then be dropped, as test 3 says)
def test_small_penalty_loses_definiteness():
    found = []
    for name, p in SPECTRUM_MESHES + [("hand2", 3)]:
        m = mesh(name)
        W = V.space(m, p)
        law = law_class("Heat").from_space(W, nu=1.0, viscous_penalty=0.05, exterior="neumann")
        A = operator_matrix(law, W.n_dofs)
        top = float(torch.linalg.eigvalsh(0.5 * (A + A.T)).max())
        found.append((name, p, top / float(A.abs().max())))
    print("largest eigenvalue / max |A| at eta = 0.05:", found)
    assert any(r > 1e-6 for _, _, r in found), "no positive eigenvalue at eta = 0.05 on %r" % found


# catches (3.3.2, 6.4, 6.9 7.8): the constants not in the kernel on a connected periodic mesh, or a larger kernel
@needs_periodic
@pytest.mark.parametrize("D, p", [(2, 1), (2, 2), (3, 1)])
def test_periodic_kernel_is_the_constants(D, p):
    if D == 2:
        m = V.structured_mesh((3, 4), (0.0, 0.0), (1.0, 1.0), seed=3).make_periodic([1.0, 0.0], [0.0, 1.0])
    else:
        m = V.structured_mesh((3,), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), seed=4)
        m.make_periodic([1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0])
    W = V.space(m, p)
    law = law_class("Heat").from_space(W, nu=1.0)
    assert len(law.boundary) == 0
    A = operator_matrix(law, W.n_dofs)
    close(A, A.T, rtol=0, atol=1e-12, what="symmetry, periodic")
    ev = torch.linalg.eigvalsh(0.5 * (A + A.T))
    scale = float(A.abs().max())
    assert int((ev.abs() < 1e-9 * scale).sum()) == 1 and float(ev.max()) < 1e-9 * scale
    ones = torch.ones(W.n_dofs, 1, dtype=DT)
    close(law.residual(ones), torch.zeros_like(ones), rtol=0, atol=1e-12, what="R(constant) = 0")


# catches (3.3.3, test 3): integral(rhs) not equal to the boundary integral of B^v (a residual that is not
# conservative: the facet terms of the two sides with different factors, a lifting of the boundary state on the
# wrong cell), straight and curved, with the default and an overridden boundary viscous flux, plus the inviscid and
# source integrals for the Mixed law
@pytest.mark.parametrize("name", ["hand2", "hand2c", "hand3c", "small-tri6c"])
def test_conservation_with_boundaries(name):
    law, groups = diff2(name, 2 if name != "hand3c" else 1, robin=True)
    W = law.space
    U = torch.stack([V.random_state(W, 2, seed=101), V.random_state(W, 2, seed=102)])
    ref = V.dense_br2(W, U, 0.6, nonlinear, ref_groups(groups, True), orders(law), law.viscous_penalty)
    close(law.integral(law.rhs(U, 0.6)), ref["bint"], rtol=1e-10, atol=1e-11, what="integral(rhs) = int B^v")
    close(law.residual(U, 0.6).sum(-2), ref["bint"], rtol=1e-10, atol=1e-11, what="sum of R over the DOFs")


# catches (3.3.3): integral(rhs) not zero on a fully periodic mesh
@needs_periodic
@pytest.mark.parametrize("D", [2, 3])
def test_conservation_periodic(D):
    if D == 2:
        m = V.structured_mesh((3, 3), (0.0, 0.0), (2.0, 1.0), seed=5)
        m.make_periodic([2.0, 0.0], [0.0, 1.0])
        p = 2
    else:
        m = V.structured_mesh((3,), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), seed=6)
        m.make_periodic([1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0])
        p = 1
    W = V.space(m, p)
    law = law_class("Diff2").from_space(W)
    U = V.random_state(W, 2, seed=103)
    I = law.integral(law.rhs(U, 0.1))
    scale = float(law.residual(U, 0.1).abs().max())
    close(I, torch.zeros(2, dtype=DT), rtol=0, atol=1e-12 * max(scale, 1.0), what="integral(rhs) = 0, periodic")


# catches (6.9, 3.1): a non-compact scheme (the global lifting on facets, BR1, couples a cell with the neighbours of
# its neighbours): on a chain of three cells the residual of one end cell does not depend on the other end cell
@pytest.mark.parametrize("D, curved", [(2, False), (2, True), (3, False), (3, True)])
def test_compactness(D, curved):
    m = V.chain_mesh(D, curved=curved)
    W = V.space(m, 2 if D == 2 else 1)
    law = law_class("Diff2").from_space(W, boundary=V.two_groups(m))
    U0 = V.random_state(W, 2, seed=111)
    J = torch.autograd.functional.jacobian(lambda u: law.residual(u, 0.0), U0)      # [n, 2, n, 2]
    a, b = V.CHAIN_PAIR[D]
    cd = torch.as_tensor(W.cell_dofs).long()
    block = J[cd[a]][:, :, cd[b]]
    near = J[cd[a]][:, :, cd[3 - a - b]]
    assert float(near.abs().max()) > 1e-3, "the neighbour must couple"
    assert float(block.abs().max()) <= 1e-13 * float(J.abs().max()), \
        "dR_K%d / du_K%d = %.3e: the scheme is not compact" % (a, b, float(block.abs().max()))


# ======================================================================================
# the fused path, overrides, hooks, context (6.5, 7.1, 7.4)
# ======================================================================================
# catches (6.5, 7.4): a fused residual that differs from volume_residual + facet_residual (a term dropped, the
# inviscid state used for the viscous jump, the source missing)
@pytest.mark.parametrize("which", ["Diff2Robin", "Mixed", "Heat"])
def test_fused_path_equals_split_methods(which):
    m = mesh("hand2c")
    W = V.space(m, 2)
    kwargs = dict(boundary=V.two_groups(m)) if which != "Heat" else dict(exterior=lambda x, t: torch.sin(x[..., 0] + t))
    law = law_class(which).from_space(W, **kwargs)
    C = law.components
    U = torch.stack([V.random_state(W, C, seed=121), V.random_state(W, C, seed=122)])
    split = law.volume_residual(U, 0.3) + law.facet_residual(U, 0.3)
    close(law.residual(U, 0.3), split, rtol=1e-12, atol=1e-12, what="fused residual = split sum")
    if which != "Mixed":                                               # no inviscid flux, no source
        close(law.residual(U, 0.3), law.viscous_volume_residual(U, 0.3) + law.viscous_facet_residual(U, 0.3),
              rtol=1e-12, atol=1e-12, what="residual = viscous parts")


# catches (7.4): volume_residual / facet_residual that inline the viscous terms instead of calling
# self.viscous_volume_residual / self.viscous_facet_residual (an override then has no effect on residual)
def test_overriding_viscous_methods_changes_residual():
    m = mesh("hand2")
    W = V.space(m, 1)
    groups = V.two_groups(m)
    base = law_class("Mixed").from_space(W, boundary=groups)
    U = V.random_state(W, 2, seed=131)
    vv, vf = base.viscous_volume_residual(U), base.viscous_facet_residual(U)
    total = base.residual(U)
    Double = type("DoubleVolume", (law_class("Mixed"),),
                  {"viscous_volume_residual": lambda self, u, t=0.0: 2 * super(Double, self).viscous_volume_residual(u, t)})
    law = Double.from_space(W, boundary=groups)
    close(law.residual(U), total + vv, rtol=1e-12, atol=1e-12, what="overridden viscous_volume_residual")
    close(law.volume_residual(U), base.volume_residual(U) + vv, rtol=1e-12, atol=1e-12, what="volume_residual")
    Triple = type("TripleFacet", (law_class("Mixed"),),
                  {"viscous_facet_residual": lambda self, u, t=0.0: 3 * super(Triple, self).viscous_facet_residual(u, t)})
    law = Triple.from_space(W, boundary=groups)
    close(law.residual(U), total + 2 * vf, rtol=1e-12, atol=1e-12, what="overridden viscous_facet_residual")
    close(law.facet_residual(U), base.facet_residual(U) + 2 * vf, rtol=1e-12, atol=1e-12, what="facet_residual")


# catches (7.1, 8.6): _viscous_context not called exactly once per call of an entry method (twice when a split method
# is called from another one; never by lifted_gradient), its result not passed to the hooks
def test_viscous_context_once_per_call():
    m = mesh("hand2")
    W = V.space(m, 1)
    groups = V.two_groups(m)
    calls, seen = [], []
    sentinel = object()

    class Counted(law_class("Diff2")):
        def _viscous_context(self, u, t):
            calls.append(tuple(u.shape))
            return sentinel

        def _viscous_flux_at(self, u, grad_u, x, t, cells, context):
            seen.append(context is sentinel)
            return super()._viscous_flux_at(u, grad_u, x, t, cells, context)

        def _diffusivity_at(self, u, x, t, cells, context):
            seen.append(context is sentinel)
            return super()._diffusivity_at(u, x, t, cells, context)
    law = Counted.from_space(W, boundary=groups)
    U = V.random_state(W, 2, seed=141)
    for method in ("residual", "volume_residual", "facet_residual", "viscous_volume_residual",
                   "viscous_facet_residual", "lifted_gradient", "rhs", "time_step"):
        calls.clear()
        seen.clear()
        getattr(law, method)(U)
        # lifted_gradient computes no context (8.6, which amends 7.1 for it), so a _viscous_context may call it
        expected = 0 if method == "lifted_gradient" else 1
        assert len(calls) == expected, "%s: _viscous_context called %d times" % (method, len(calls))
        if expected:
            assert calls[0] == tuple(U.shape)
        if method != "lifted_gradient":
            assert seen and all(seen), "%s: a hook did not receive the context" % method


# catches (6.2, 7.1): cells not passed to the hooks (None at the facets, the minus cells on both sides, the plus cells on
# the boundary): a per-cell viscosity through _viscous_flux_at gives my dense residual with that viscosity, and the
# hook sees cells None at the cell points, the cells of the side at facet points
@pytest.mark.parametrize("name", ["hand2", "hand3c"])
def test_hooks_receive_the_cells(name):
    m = mesh(name)
    W = V.space(m, 1)
    groups = V.two_groups(m)
    E = m.entities.n_cell
    factors = torch.linspace(0.5, 2.0, E, dtype=DT)
    records = []

    class PerCell(law_class("Diff2")):
        def _viscous_flux_at(self, u, grad_u, x, t, cells, context):
            records.append(None if cells is None else cells.detach().cpu().clone())
            base = super()._viscous_flux_at(u, grad_u, x, t, cells, context)
            f = factors.to(u.dtype)
            f = f[:, None, None, None] if cells is None else f[cells.cpu()][:, None, None, None]
            return base * f.to(base.device)
    law = PerCell.from_space(W, boundary=groups)
    U = V.random_state(W, 2, seed=151)

    def vflux(u, q, x, t, cells):
        return V.nonlinear_vflux(u, q, x, t, cells) * factors[cells][:, None, None, None]
    ref = V.dense_br2(W, U, 0.2, vflux, ref_groups(groups), orders(law), law.viscous_penalty)
    records.clear()
    close(law.residual(U, 0.2), ref["volume"] + ref["facet"], what="per-cell viscous flux through the hook")
    assert any(r is None for r in records), "cells is None at the cell points"
    ent = m.entities
    fc = ent.facet_cells.cpu()
    lists = [r.tolist() for r in records if r is not None]
    want = [fc[ent.interior_facets.cpu(), 0].tolist(), fc[ent.interior_facets.cpu(), 1].tolist()]
    want += [fc[ids, 0].tolist() for ids in groups.values()]
    for w in want:
        assert w in lists, "the cells %r of a side were not passed" % (w,)


# catches (6.5, 7.4): boundary_state and the viscous boundary state evaluated more than once per group in the fused
# residual, or merged when the class overrides viscous_boundary_state
def test_fused_path_evaluates_each_boundary_state_once():
    m = mesh("hand2")
    W = V.space(m, 1)
    groups = V.two_groups(m)
    counts = {}

    class Counting(law_class("Mixed")):
        def boundary_state(self, name, u, n, x, t):
            counts["inviscid", name] = counts.get(("inviscid", name), 0) + 1
            return super().boundary_state(name, u, n, x, t)

        def viscous_boundary_state(self, name, u, n, x, t):
            counts["viscous", name] = counts.get(("viscous", name), 0) + 1
            return super().viscous_boundary_state(name, u, n, x, t)
    law = Counting.from_space(W, boundary=groups)
    U = V.random_state(W, 2, seed=161)
    law.residual(U, 0.1)
    assert counts == {("inviscid", "a"): 1, ("inviscid", "b"): 1, ("viscous", "a"): 1, ("viscous", "b"): 1}, counts
    shared = {}

    class SharedState(law_class("Mixed")):
        viscous_boundary_state = V.law_base().viscous_boundary_state

        def boundary_state(self, name, u, n, x, t):
            shared[name] = shared.get(name, 0) + 1
            return mixed_exterior(u, n, x, t)
    law = SharedState.from_space(W, boundary=groups)
    law.residual(U, 0.1)
    assert shared == {"a": 1, "b": 1}, shared


# ======================================================================================
# test 5: time_step
# ======================================================================================
def heat_time_step_reference(law, U, t, cfl, diffusivity, groups, lam=None):
    W = law.space
    nu = V.cell_nus(W, U, t, orders(law), diffusivity, groups)
    if lam is None:
        lam = torch.zeros_like(nu)
    return V.viscous_time_step(W, lam, nu, cfl, law.viscous_penalty, float(type(law).viscous_step_factor),
                               law.mass_order, law.facet_quadrature_order)


# catches (2.1, 6.3, 7.6): another formula than cfl min 1 / (lambda s + c_v max(1, eta / (D + 1)) nu s^2) (s not
# squared, the penalty factor missing or without max(1, .), nu at the cell points only, the facet points of one side
# only, the viscous boundary state not counted), viscous_step_factor not the documented float, the minimum over the
# batch missing; a law with an inviscid flux adds lambda s
@pytest.mark.parametrize("name", ["hand2", "hand2c", "hand3"])
@pytest.mark.parametrize("penalty", [None, 1.0, 13.0])
def test_time_step_formula(name, penalty):
    law, groups = diff2(name, 2 if name != "hand3" else 1, viscous_penalty=penalty)
    W = law.space
    assert isinstance(type(law).viscous_step_factor, float) and type(law).viscous_step_factor > 0
    U = torch.stack([V.random_state(W, 2, seed=171), V.random_state(W, 2, seed=172, scale=2.0)])
    ref_groups_nu = [(ids, state_a if nm == "a" else state_b) for nm, ids in groups.items()]

    def nu_ref(u, x, t, cells):
        return diffusivity2(u, x, t)
    got = law.time_step(U, 0.25, cfl=0.4)
    want = heat_time_step_reference(law, U, 0.25, 0.4, nu_ref, ref_groups_nu)
    close(got, want, rtol=1e-12, atol=0, what="time_step")
    assert got.dim() == 0 and got.dtype == DT and not got.requires_grad


# catches (6.3, 6.9): nu_K without the diffusivity of the viscous boundary state: a state that is far more diffusive
# outside than inside decides the step
def test_time_step_counts_the_viscous_boundary_state():
    m = mesh("hand2")
    W = V.space(m, 1)
    Cls = type("OutsideHot", (law_class("Heat"),), {
        "diffusivity": lambda self, u, x, t: self.nu * (1 + u[..., 0] ** 2),
        "viscous_boundary_state": lambda self, name, u, n, x, t: torch.full_like(u, 10.0)})
    law = Cls.from_space(W, nu=0.5)
    U = 0.1 * V.random_state(W, 1, seed=181)
    groups = [(m.entities.boundary_facets.cpu(), lambda u, n, x, t: torch.full_like(u, 10.0))]
    want = heat_time_step_reference(law, U, 0.0, 0.5, lambda u, x, t, c: 0.5 * (1 + u[..., 0] ** 2), groups)
    close(law.time_step(U), want, rtol=1e-12, atol=0, what="time_step with the boundary state")
    without = heat_time_step_reference(law, U, 0.0, 0.5, lambda u, x, t, c: 0.5 * (1 + u[..., 0] ** 2),
                                       [(ids, None) for ids, _ in groups])
    assert float(without) > 1.5 * float(want), "the control must differ"


# catches (2.1, 7.1): lambda_K left out for a viscous law with flux, nu left out; the Mixed law: lambda s + nu term
def test_time_step_with_inviscid_flux():
    m = mesh("hand2c")
    W = V.space(m, 2)
    groups = V.two_groups(m)
    law = law_class("Mixed").from_space(W, boundary=groups)
    U = V.random_state(W, 2, seed=191)
    b = torch.tensor([1.0, 0.5], dtype=DT)
    lam = V.cell_lambdas(W, U, 0.0, orders(law), max_speed=lambda u, n, x, t: mixed_speed(u, n, x, t, b),
                         groups=[(ids, mixed_exterior) for ids in groups.values()])
    nu_groups = [(ids, state_a if nm == "a" else state_b) for nm, ids in groups.items()]
    want = heat_time_step_reference(law, U, 0.0, 0.5, lambda u, x, t, c: diffusivity2(u, x, t), nu_groups, lam=lam)
    close(law.time_step(U), want, rtol=1e-12, atol=0, what="time_step with lambda and nu")


# catches (7.1): time_step that requires the public diffusivity although the class overrides _diffusivity_at, or calls
# the hook without the cells (or with the cells of the wrong side): on the chain of three cells K0 - K1 - K2 the end
# cells see different neighbours, so nu_K depends on which cell's value each facet point gets
@pytest.mark.parametrize("factors", [(4.0, 1.0, 0.5), (0.5, 1.0, 4.0), (1.0, 0.25, 3.0)])
def test_time_step_with_the_diffusivity_hook(factors):
    m = mesh("chain2")
    W = V.space(m, 1)
    factors = torch.tensor(factors, dtype=DT)
    law = law_class("HookDiffusivity").from_space(W, nu=0.3, factors=factors)
    U = V.random_state(W, 1, seed=201)
    groups = [(m.entities.boundary_facets.cpu(), lambda u, n, x, t: torch.zeros_like(u))]
    want = heat_time_step_reference(law, U, 0.0, 0.5, lambda u, x, t, cells: 0.3 * factors[cells][:, None]
                                    * torch.ones_like(u[..., 0]), groups)
    close(law.time_step(U), want, rtol=1e-12, atol=0, what="time_step through _diffusivity_at")


# catches (2.1, 6.3, test 5): time_step that does not scale like 1 / nu, h^2 and 1 / max(1, eta / (D + 1)), or is not
# inf for zero diffusivity; the empty batch
@pytest.mark.parametrize("D", [2, 3])
def test_time_step_scaling(D):
    if D == 2:
        m1 = V.structured_mesh((2, 2), (0.0, 0.0), (1.0, 1.0), seed=1)
        m2 = V.structured_mesh((2, 2), (0.0, 0.0), (0.5, 0.5), seed=1)
    else:
        m1 = V.structured_mesh((1,), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), seed=1)
        m2 = V.structured_mesh((1,), (0.0, 0.0, 0.0), (0.5, 0.5, 0.5), seed=1)
    W1, W2 = V.space(m1, 2), V.space(m2, 2)
    U = V.random_state(W1, 1, seed=211)
    Heat = law_class("Heat")
    base = float(Heat.from_space(W1, nu=0.2).time_step(U))
    assert math.isclose(float(Heat.from_space(W1, nu=0.8).time_step(U)), base / 4, rel_tol=1e-12)
    assert math.isclose(float(Heat.from_space(W2, nu=0.2).time_step(U)), base / 4, rel_tol=1e-12)
    default_factor = (D + 2) / (D + 1)                                # max(1, eta / (D + 1)) at eta = D + 2
    big = float(Heat.from_space(W1, nu=0.2, viscous_penalty=4.0 * (D + 1)).time_step(U))
    assert math.isclose(big, base * default_factor / 4, rel_tol=1e-12), "eta = 4 (D + 1): factor 4"
    small = float(Heat.from_space(W1, nu=0.2, viscous_penalty=0.5).time_step(U))
    assert math.isclose(small, base * default_factor, rel_tol=1e-12), "eta < D + 1: factor 1"
    zero = Heat.from_space(W1, nu=0.0)
    assert math.isinf(float(zero.time_step(U)))
    assert math.isinf(float(Heat.from_space(W1, nu=0.2).time_step(U[None][:0])))


# catches (1 constraint 1, 2.1): time_step of laws without viscous terms changed (the unit-5 formula)
def test_time_step_without_viscous_terms_unchanged():
    m = mesh("hand2c")
    W = V.space(m, 1)
    law = law_class("Inviscid").from_space(W)
    U = V.random_state(W, 2, seed=221)
    b = torch.tensor([1.0, 0.5], dtype=DT)
    want = G.time_step_reference(m, 1, W.cell_dofs, U, 0.0, 0.5, (law.quadrature_order, law.facet_quadrature_order,
                                                                  law.mass_order),
                                 max_speed=lambda u, n, x, t: mixed_speed(u, n, x, t, b),
                                 groups=[(m.entities.boundary_facets.cpu(), mixed_exterior)])
    close(law.time_step(U), want, rtol=1e-12, atol=0, what="inviscid time_step")


def ssprk3_amplification(z):
    return 1 + z + z * z / 2 + z ** 3 / 6


#: the stability limit of SSPRK3 on the negative real axis: |R(-x)| <= 1 for x <= X_SSPRK3
X_SSPRK3 = 2.5127453266183286


def heat_operator_spectrum(law, n_dofs):
    """The eigenvalues of M^-1 dR_v/du (real, <= 0 for the symmetric BR2 operator and an SPD mass)."""
    A = operator_matrix(law, n_dofs)
    M = torch.autograd.functional.jacobian(lambda u: law.mass(u), torch.zeros(n_dofs, 1, dtype=DT))
    M = M.reshape(n_dofs, n_dofs)
    Lc = torch.linalg.cholesky(0.5 * (M + M.T))
    S = torch.linalg.solve_triangular(Lc, torch.linalg.solve_triangular(Lc, A, upper=False).T, upper=False)
    return torch.linalg.eigvalsh(0.5 * (S + S.T))


STABILITY = [(2, 1), (2, 2), (2, 3), (3, 1), (3, 2), (3, 3)]
#: the stable cfl must exceed MIN_STABLE_CFL. 2.1 asks c_v to make cfl = 0.5 stable with a margin of at least 2 on
#: the implementer's measurements; the limit depends a little on the mesh: on the verifier's mock (c_v = 1) the
#: stable cfl was 1.056 / 1.173 / 1.275 (2-D, p = 1 / 2 / 3, 3 x 3 Dirichlet box) and 1.193 / 1.333 / 1.491 (3-D, one
#: cube), within 4 % of the periodic boxes (1.094 / 1.175 / 1.296, 1.226 / 1.365) and of the penalty 2 (D + 2)
#: (1.011 / 1.113 / 1.196, 1.176 / 1.297 / 1.450); asserted: a margin of 1.8 (10 % below 2 for mesh dependence)
MIN_STABLE_CFL = 0.9


# catches (6.3, 7.6, test 5): a time step that is not stable at cfl = 0.5 for the heat equation with SSPRK3 (nu_K or
# the s^2 term missing, the penalty factor missing), measured from the spectrum; the heat equation then runs some
# hundreds of steps at cfl = 0.5 without growing and blows up beyond the measured limit
@pytest.mark.parametrize("D, p", STABILITY)
def test_heat_equation_stability(D, p):
    if D == 2:
        m = V.structured_mesh((3, 3), (0.0, 0.0), (1.0, 1.0), seed=7)
    else:
        m = V.structured_mesh((1,), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), seed=8)
    W = V.space(m, p)
    law = law_class("Heat").from_space(W, nu=0.3)
    ev = heat_operator_spectrum(law, W.n_dofs)
    U0 = V.random_state(W, 1, seed=231)
    dt = float(law.time_step(U0, cfl=0.5))
    limit = 0.5 * X_SSPRK3 / (dt * float(-ev.min()))                  # the largest stable cfl
    print("D = %d, p = %d: stable up to cfl = %.3f (margin %.2f)" % (D, p, limit, limit / 0.5))
    assert limit > MIN_STABLE_CFL, "cfl = 0.5 has a margin below 1.8: the stable limit is %.3f" % limit
    rhs = lambda t, u: law.rhs(u, t)
    u = U0
    for _ in range(300):
        u = G.ssprk3_shu_osher(rhs, 0.0, u, dt)
    assert float(u.norm()) <= float(U0.norm()), "the heat equation grew at cfl = 0.5"
    dt_bad = dt * 1.3 * limit / 0.5
    u = U0
    for _ in range(300):
        u = G.ssprk3_shu_osher(rhs, 0.0, u, dt_bad)
    assert not float(u.norm()) < 1e3 * float(U0.norm()), "no blow-up at 1.3 times the measured limit"


# ======================================================================================
# test 7: gradients, precision, devices, caches, state
# ======================================================================================
def directional_fd(f, x, d, eps=1e-6):
    return (f(x + eps * d) - f(x - eps * d)) / (2 * eps)


# catches (1 constraint 2, test 7): rhs not differentiable in the state or the points (a detached lifting, a cached
# mass that ignores the points), a double backward that fails, on straight and curved meshes
@pytest.mark.parametrize("name", ["hand2", "hand2c"])
def test_gradients_state_and_points(name):
    m = mesh(name)
    W = V.space(m, 2)
    groups = V.two_groups(m)
    law = law_class("Diff2Robin").from_space(W, boundary=groups)
    U = V.random_state(W, 2, seed=241, scale=0.5)
    weights = torch.randn(W.n_dofs, 2, generator=V.gen(242), dtype=DT)

    def loss(u):
        return (law.rhs(u, 0.3) * weights).sum() + 0.1 * (law.lifted_gradient(u, 0.3) ** 2).sum()
    u = U.clone().requires_grad_(True)
    g, = torch.autograd.grad(loss(u), u, create_graph=True)
    d = torch.randn(U.shape, generator=V.gen(243), dtype=DT)
    close((g * d).sum(), directional_fd(loss, U, d), rtol=1e-6, atol=1e-8, what="d loss / d u")
    hv, = torch.autograd.grad((g * d).sum(), u)
    fd = directional_fd(lambda w: torch.autograd.grad(loss(w.requires_grad_(True)), w)[0], U.clone(), d)
    close(hv, fd, rtol=1e-5, atol=1e-7, what="second derivative (double backward)")
    points = m.points.detach().clone().to(DT)
    P = points.clone().requires_grad_(True)
    law_p = law_class("Diff2Robin").from_space(W, boundary=groups)
    law_p.update_points(P)
    lp = (law_p.rhs(U, 0.3) * weights).sum()
    gp, = torch.autograd.grad(lp, P)
    dP = torch.randn(points.shape, generator=V.gen(244), dtype=DT) * 1e-1

    def at_points(Q):
        fresh = law_class("Diff2Robin").from_space(W, boundary=groups)
        fresh.update_points(Q)
        return (fresh.rhs(U, 0.3) * weights).sum()
    close((gp * dP).sum(), directional_fd(at_points, points, dP), rtol=1e-6, atol=1e-8, what="d loss / d points")


# catches (test 7): float32 broken (a float64 table or constant forced into the computation); measured on the mock:
# max |rhs32 - rhs64| / max |rhs64| = 7.8e-7, asserted 1e-4
def test_float32():
    m = mesh("hand2c")
    W = V.space(m, 2)
    groups = V.two_groups(m)
    law = law_class("Diff2Robin").from_space(W, boundary=groups)
    U = V.random_state(W, 2, seed=251)
    ref = law.rhs(U, 0.2)
    law32 = law_class("Diff2Robin").from_space(W, boundary=groups).float()
    got = law32.rhs(U.float(), 0.2)
    assert got.dtype == torch.float32
    close(got.double(), ref, rtol=1e-4, atol=1e-4, what="float32")
    assert law32.lifted_gradient(U.float()).dtype == torch.float32
    assert law32.time_step(U.float()).dtype == torch.float32


# catches (test 7): a device mix-up on CUDA (an index or table left on the CPU), results that differ from the CPU
@needs_cuda
@pytest.mark.parametrize("name", ["hand2c", "hand3"])
@needs_viscous                                      # evaluated first: the feature guard decides the skip reason
def test_cuda_equals_cpu(name):
    m = mesh(name)
    W = V.space(m, 1)
    groups = V.two_groups(m)
    law = law_class("Diff2Robin").from_space(W, boundary=groups)
    U = V.random_state(W, 2, seed=261)
    cpu = (law.rhs(U, 0.2), law.lifted_gradient(U, 0.2), law.time_step(U, 0.2))
    gpu_law = copy.deepcopy(law).cuda()
    Ug = U.cuda()
    got = (gpu_law.rhs(Ug, 0.2), gpu_law.lifted_gradient(Ug, 0.2), gpu_law.time_step(Ug, 0.2))
    for a, b, what in zip(got, cpu, ("rhs", "lifted_gradient", "time_step")):
        assert a.device.type == "cuda", what
        close(a.cpu(), b, rtol=1e-10, atol=1e-10, what="CUDA " + what)


# catches (test 7): stale caches of the liftings after update_points (mass factors, h), or changed state_dict keys
@pytest.mark.parametrize("name", ["hand2", "hand2c"])
def test_update_points_and_state_dict(name):
    m = mesh(name)
    W = V.space(m, 2)
    groups = V.two_groups(m)
    law = law_class("Diff2Robin").from_space(W, boundary=groups)
    U = V.random_state(W, 2, seed=271)
    keys = sorted(law.state_dict().keys())
    law.residual(U), law.lifted_gradient(U), law.time_step(U), law.viscous_volume_residual(U)
    law.viscous_facet_residual(U), law.rhs(U)
    assert sorted(law.state_dict().keys()) == keys
    A = torch.tensor([[1.3, 0.2, 0.0], [0.1, 0.9, 0.0], [0.0, 0.1, 1.1]], dtype=DT)[:W.dim, :W.dim]
    moved = m.points.detach().clone().to(DT) @ A.T + 0.1
    law.update_points(moved)
    ref = V.dense_br2(W, U, 0.0, nonlinear, ref_groups(groups, True), orders(law), law.viscous_penalty, points=moved)
    M = V.mass_blocks(W, points=moved)
    close(law.rhs(U), G.solve_blocks(M, W.cell_dofs, ref["volume"] + ref["facet"]), rtol=1e-9, atol=1e-9,
          what="rhs after update_points")
    close(law.lifted_gradient(U), ref["lifted"], what="lifted_gradient after update_points")


# catches (6.9): the new methods on an empty mesh (shapes, zeros, inf) and with an empty boundary group (the user
# functions called for it, results that change)
def test_empty_mesh_and_empty_group():
    W0 = V.space(R.empty_mesh(2), 1)
    law = law_class("Heat").from_space(W0, nu=0.5)
    U0 = torch.zeros(0, 1, dtype=DT)
    for method in ("viscous_volume_residual", "viscous_facet_residual", "residual", "rhs"):
        out = getattr(law, method)(U0)
        assert tuple(out.shape) == (0, 1), method
    lg = law.lifted_gradient(U0)
    assert lg.shape[0] == 0 and tuple(lg.shape[-2:]) == (1, 2)
    assert math.isinf(float(law.time_step(U0)))
    m = mesh("hand2")
    W = V.space(m, 1)
    groups = V.two_groups(m)
    calls = []

    class Recording(law_class("Diff2Robin")):
        def viscous_boundary_state(self, name, u, n, x, t):
            calls.append(name)
            return super().viscous_boundary_state(name, u, n, x, t)

        def boundary_viscous_flux(self, name, u, ub, grad_u, n, x, t):
            calls.append(name)
            return super().boundary_viscous_flux(name, u, ub, grad_u, n, x, t)
    with_empty = Recording.from_space(W, boundary={"a": groups["a"], "empty": [], "b": groups["b"]})
    plain = law_class("Diff2Robin").from_space(W, boundary=groups)
    U = V.random_state(W, 2, seed=281)
    close(with_empty.residual(U), plain.residual(U), rtol=1e-13, atol=1e-13, what="an empty group changes nothing")
    close(with_empty.lifted_gradient(U), plain.lifted_gradient(U), rtol=1e-13, atol=1e-13, what="lifted, empty group")
    close(with_empty.time_step(U), plain.time_step(U), rtol=1e-13, atol=0, what="time_step, empty group")
    assert "empty" not in calls
