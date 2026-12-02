"""Tests of the shock capturing of ``tensormesh.dg`` (unit 7c): the cell-wise artificial viscosity.

Specification: ``dg-shock-capturing-design.md`` draft 3 (sections 1 to 5, with the clarifications of sections 6 and 7,
which override, 7 over 6), on top of unit 7b (BR2 viscous terms) and unit 5 (the residual). Written from the
specification only, with references of my own (``_shock_reference.py``, self-tested in ``test_shock_reference.py``):
the sensor from my own orthonormal basis and my own quadrature, the ramp, the scale, the neighbour sweep, the dense
artificial residual of a few cells with a frozen ``eps``, the time step of 7b with ``nu + eps~``. The problems (smooth
flows, square wave, Burgers, Sod) are in ``test_shock_capturing_problems.py``.

Every test skips while ``tensormesh.dg`` has no ``ArtificialViscosity`` (reason "feature not implemented yet: ...");
the periodic sweep also while ``Mesh`` has no ``make_periodic``. The comment above each test names the design items it
pins and the errors it catches.

How a frozen, jumping ``eps`` is made through the public interface (7.7): ``LinearAdvection`` with a constant velocity,
``sweeps=0`` and a callable sensor that ignores the state and returns, at the residual's cell points, ``a + alpha_K
psi_top(xi_q)`` (``psi_top`` a top-degree function of my orthonormal basis), so that ``s_K = log10(alpha_K^2 / (a^2 +
alpha_K^2))`` is chosen cell by cell.
"""
import copy
import math
import numbers
import pickle
import warnings

import meshio
import numpy as np
import pytest
import torch
import torch.nn as nn

from tensormesh import Mesh

from ..space import _reference as R
from . import _laws as L
from . import _reference_dg as G
from . import _shock_reference as S
from ._reference_dg import DT, close

pytestmark = S.needs_av

VEL = [1.0, 0.6, -0.4]
CUDA = torch.cuda.is_available()


# ======================================================================================
# helpers
# ======================================================================================
def LA():
    return G.dg("LinearAdvection")


def EU():
    return G.dg("CompressibleEuler")


def NS():
    return G.dg("CompressibleNavierStokes")


def AV(*args, **kwargs):
    return S.AV(*args, **kwargs)


def advection(V, av=None, velocity=None, inflow=0.0, diffusion=None, **kw):
    velocity = VEL[:V.dim] if velocity is None else velocity
    return LA().from_space(V, velocity, inflow=inflow, diffusion=diffusion, shock_capturing=av, **kw)


def euler(V, av=None, conditions=None, **kw):
    if conditions is None:
        conditions = {"boundary": "wall"} if V.mesh.entities.boundary_facets.numel() else {}
    return EU().from_space(V, conditions=conditions, shock_capturing=av, **kw)


def navier_stokes(V, av=None, wall=None, mu=0.05, **kw):
    wall = NS().wall() if wall is None else wall
    return NS().from_space(V, mu=mu, conditions={"boundary": wall}, shock_capturing=av, **kw)


def mesh_of(D):
    return "tri" if D == 2 else "tet"


def orders(V):
    """(cell, facet, mass) default orders of the residual (unit 5)."""
    o = G.default_orders(V.dim, V.degree, R.element_type2order[V.mesh.default_element_type])
    return o["cell"], o["facet"], o["mass"]


def cell_sizes(law):
    return G.cell_sizes(law.mesh, law.mass_order, law.facet_quadrature_order)


class SortedDG:
    """The nodal DG basis defined on the sorted reference cell (a scalar discontinuous family in the sorted frame,
    passed as an object)."""
    frame = "sorted"
    mapping = "identity"
    value_shape = ()
    derivative = "grad"
    name = "verifier-shock-dg-sorted"

    def supports(self, cell, degree):
        return cell in (R.Triangle, R.Tetrahedron) and degree >= 0

    def dofs_per_entity(self, cell, degree):
        nb = R.lagrange_nodes(cell.dim, degree).shape[0]
        return (0,) * cell.dim + (nb,)

    def tabulate(self, cell, degree, points):
        val, grad = R.lagrange_basis(cell.dim, degree)(torch.as_tensor(points, dtype=DT))
        return {"value": val, "grad": grad}

    def dual(self, cell, degree):
        nodes = R.lagrange_nodes(cell.dim, degree)
        return [None] * cell.dim + [(nodes, torch.eye(nodes.shape[0], dtype=DT))]


def space(mesh, p, frame="mesh"):
    from tensormesh.space import FunctionSpace
    return FunctionSpace(mesh, SortedDG() if frame == "sorted" else "DG", p)


def node_points(V, frame="mesh"):
    """[E, nb, D]: the mesh reference coordinates of the nodal DOFs of every cell (sigma_K(node) in the sorted
    frame)."""
    mesh, D = V.mesh, V.dim
    E = mesh.entities.n_cell
    nodes = R.lagrange_nodes(D, V.degree)[None].expand(E, -1, -1)
    if frame == "mesh":
        return nodes
    corners = mesh.cells[mesh.default_element_type].cpu().long()[:, :D + 1]
    perm, _ = R.sorted_frame(corners)
    return R.sigma_of(nodes, perm)


def reference_dofs(V, fn, frame="mesh"):
    """DOFs [n_dofs, C] of u_h(xi) = fn(cells [E], xi [E, nb, D]) -> [E, nb, C] in the mesh reference coordinates of
    every cell (exact for a polynomial of degree <= p in xi)."""
    xi = node_points(V, frame)
    vals = torch.as_tensor(fn(torch.arange(xi.shape[0]), xi), dtype=DT)
    C = vals.shape[-1]
    U = torch.zeros(V.n_dofs, C, dtype=DT)
    U[V.cell_dofs.cpu().reshape(-1)] = vals.reshape(-1, C)
    return U


def physical_dofs(V, fn):
    """Nodal DOFs [n_dofs, C] of a function of the physical coordinates, fn(y [..., D]) -> [..., C] (mesh frame)."""
    D = V.dim
    return S.nodal_dofs(V.mesh, V.degree, V.cell_dofs, V.n_dofs,
                        lambda cells, y: fn(y.reshape(-1, D)).reshape(y.shape[0], y.shape[1], -1))


def top_field(D, p, a, alpha, beta=None):
    """fn(cells, xi) = a_K + alpha_K psi_top(xi) (+ beta_K psi_1(xi)), [E, nb, 1]."""
    a, alpha = torch.as_tensor(a, dtype=DT), torch.as_tensor(alpha, dtype=DT)

    def fn(cells, xi):
        E, nb = xi.shape[:2]
        P = S.psi(D, p, xi.reshape(-1, D)).reshape(E, nb, -1)
        v = a[cells, None] + alpha[cells, None] * P[..., -1]
        if beta is not None:
            v = v + torch.as_tensor(beta, dtype=DT)[cells, None] * P[..., 1]
        return v[..., None]
    return fn


def alpha_for(s, a):
    """alpha with log10(alpha^2 / (a^2 + alpha^2)) = s (s = -inf: alpha = 0)."""
    r = 10.0 ** torch.as_tensor(s, dtype=DT)
    return torch.as_tensor(a, dtype=DT) * torch.sqrt(r / (1 - r))


def reference_sensor(V, U, frame="mesh", rule=None, indicator=None, dtype=torch.float64):
    """My s_K: u_h from my own bases at the points of ``rule`` (default: my own rule exact for degree 2p), modal
    energies with my orthonormal basis and the reference weights, the constants of ``dtype``."""
    mesh, D, p = V.mesh, V.dim, V.degree
    xi, w = R.own_rule_for(D, 2 * p) if rule is None else rule
    values = (S.mesh_frame_values if frame == "mesh" else S.sorted_frame_values)(mesh, p, V.cell_dofs, U, xi)
    g = values[..., 0] if indicator is None else indicator(values)
    et, ea = S.modal_energies(g, xi, w, D, p)
    return S.sensor_value(et, ea, dtype)


def frozen_sensor(V, s_target, a=1.0):
    """A callable sensor that ignores the state: at the residual's cell rule (default order) the values a + alpha_K
    psi_top(xi_q), s_K = s_target[K]. Returns (callable, s [E] as the design computes it)."""
    D, p = V.dim, V.degree
    xi, _ = G.library_rule(D, orders(V)[0])
    alpha = alpha_for(s_target, a)
    fixed = a + alpha[:, None] * S.psi(D, p, xi)[:, -1][None, :]                        # [E, Q]

    def g(u):
        return fixed.to(dtype=u.dtype, device=u.device).expand(u.shape[:-1])
    s = S.sensor_value(alpha ** 2, a * a + alpha ** 2)
    return g, s


def frozen_eps(law, s, strength, threshold, width, lam):
    """eps_K = c theta(s_K) h_K lambda / p before any sweep (my h, my ramp)."""
    theta = S.ramp(s, threshold, width)
    return S.scale(theta, cell_sizes(law), lam, strength, law.degree)


def adv_speed(D):
    return S.advection_av_speed(VEL[:D])


def spread(E, lo, hi, seed):
    """E values in [lo, hi], shuffled."""
    g = torch.Generator().manual_seed(seed)
    return lo + (hi - lo) * torch.rand(E, generator=g, dtype=DT)


def ramp_state(V, s_lo, s_hi, seed, a_lo=0.6, a_hi=1.4, frame="mesh"):
    """A scalar state with s_K spread in [s_lo, s_hi] (a + alpha psi_top in every cell)."""
    E = V.mesh.entities.n_cell
    a = spread(E, a_lo, a_hi, seed)
    alpha = alpha_for(spread(E, s_lo, s_hi, seed + 1), a)
    return reference_dofs(V, top_field(V.dim, V.degree, a, alpha), frame)


def euler_dofs(V, rho, v, p, gamma=G.GAMMA):
    """Conservative nodal DOFs [n_dofs, D + 2] from nodal values of rho [n_dofs], v [D] or [n_dofs, D], p
    [n_dofs] (exact polynomials when rho is one and v, p are constant)."""
    rho = torch.as_tensor(rho, dtype=DT)
    v = torch.as_tensor(v, dtype=DT).expand(rho.shape + (V.dim,))
    p = torch.as_tensor(p, dtype=DT).expand(rho.shape)
    return G.euler_conservative(rho, v, p, gamma)


def finite_derivatives(fn, U, what, seed=0):
    """fn(U) and its first and second derivatives (a Hessian-vector product) are finite."""
    g = torch.Generator().manual_seed(seed)
    U = U.detach().clone().requires_grad_(True)
    out = fn(U)
    assert bool(torch.isfinite(out).all()), "%s: non-finite values" % what
    w = torch.randn(out.shape, generator=g, dtype=DT).to(out.dtype)
    (grad,) = torch.autograd.grad((out * w).sum(), U, create_graph=True)
    assert bool(torch.isfinite(grad).all()), "%s: non-finite first derivative" % what
    if grad.requires_grad:
        v = torch.randn(U.shape, generator=g, dtype=DT).to(U.dtype)
        (hess,) = torch.autograd.grad((grad * v).sum(), U, allow_unused=True)
        if hess is not None:
            assert bool(torch.isfinite(hess).all()), "%s: non-finite second derivative" % what
    return out.detach()


def residual_matrix(law, plain, n):
    """The matrix of u -> law.residual(u) - plain.residual(u) (linear for a frozen eps), from one batched call."""
    I = torch.eye(n, dtype=DT)[..., None]
    return (law.residual(I) - plain.residual(I))[..., 0].T


# ======================================================================================
# 2.1, 6.6, 7.6: ArtificialViscosity
# ======================================================================================
# pins (2.1, 7.6, 8.2): the export, the module, the signature and its defaults (strength 0.25, width 0.5, one sweep,
# threshold_offset keyword-only), the class attribute default_threshold_offset = 1.4
def test_interface_and_defaults():
    import importlib
    import tensormesh.dg as dgm
    cls = S.av_class()
    assert dgm.ArtificialViscosity is cls and "ArtificialViscosity" in getattr(dgm, "__all__", ["ArtificialViscosity"])
    assert importlib.import_module("tensormesh.dg.shock").ArtificialViscosity is cls
    assert issubclass(cls, nn.Module) and hasattr(cls, "default_threshold_offset")
    av = cls()
    assert av.sensor is None and av.sweeps == 1 and av.threshold is None and av.threshold_offset is None
    for name, value in (("strength", 0.25), ("width", 0.5)):
        v = getattr(av, name)
        assert isinstance(v, torch.Tensor) and v.dtype == torch.float64 and v.device.type == "cpu" and v.dim() == 0
        assert float(v) == value
    assert cls.default_threshold_offset == 1.4
    av = cls(2, 0.3, -2.0, 0.7, 2, threshold_offset=1.5)
    assert av.sensor == 2 and av.sweeps == 2
    assert [float(getattr(av, n)) for n in ("strength", "threshold", "width", "threshold_offset")] == [0.3, -2.0, 0.7,
                                                                                                        1.5]
    with pytest.raises(TypeError):
        cls(None, 1.0, None, 0.5, 1, 2.0)                    # threshold_offset is keyword-only


# pins (6.6, 7.6, 8.5): numbers become float64 CPU buffers (also when assigned), nn.Parameters are registered, other
# tensors are kept as they are (not buffers, not parameters); the validation of numbers and tensors (integer tensors
# raise TypeError)
# catches: strength-negative, int-tensor-accepted
@pytest.mark.parametrize("name", ["strength", "threshold", "width", "threshold_offset"])
def test_numeric_parameter_rule(name):
    cls = S.av_class()
    good = {"strength": 0.3, "threshold": -2.5, "width": 0.8, "threshold_offset": 1.7}[name]
    av = cls(**{name: good})
    v = getattr(av, name)
    assert isinstance(v, torch.Tensor) and not isinstance(v, nn.Parameter)
    assert v.dtype == torch.float64 and v.device.type == "cpu" and v.dim() == 0 and float(v) == good
    assert any(b is v for b in av.buffers())
    assert any(t.data_ptr() == v.data_ptr() for t in av.state_dict().values()), "not in the state_dict"
    setattr(av, name, 2 * good)
    v = getattr(av, name)
    assert v.dtype == torch.float64 and any(b is v for b in av.buffers()) and float(v) == 2 * good
    par = nn.Parameter(torch.tensor(good, dtype=DT))
    av = cls(**{name: par})
    assert getattr(av, name) is par and any(q is par for q in av.parameters())
    plain = torch.tensor(good, dtype=DT, requires_grad=True)
    av = cls(**{name: plain})
    assert getattr(av, name) is plain
    assert not any(q is plain for q in av.parameters()) and not any(b is plain for b in av.buffers())
    if name in ("strength",):
        assert float(cls(strength=0.0).strength) == 0.0                  # zero is allowed (6.6)
    bad = [(True, TypeError), ("1", TypeError), (1 + 2j, TypeError), (float("nan"), ValueError),
           (float("inf"), ValueError), (torch.tensor([good], dtype=DT), ValueError), (torch.tensor(True), TypeError),
           (torch.tensor(1 + 1j), TypeError), (torch.tensor(1), TypeError)]
    if name == "strength":
        bad.append((-0.1, ValueError))
    if name == "width":
        bad += [(0.0, ValueError), (-1.0, ValueError)]
    for value, error in bad:
        with pytest.raises(error):
            cls(**{name: value})
        av = cls()
        with pytest.raises(error):
            setattr(av, name, value)


# pins (6.6): sweeps is a non-negative Python int, not a parameter
# catches: sweeps-float
def test_sweeps_rule():
    cls = S.av_class()
    for value in (0, 1, 3):
        assert cls(sweeps=value).sweeps == value
    for value, error in ((True, TypeError), (1.0, TypeError), (torch.tensor(1), TypeError), ("1", TypeError),
                         (-1, ValueError)):
        with pytest.raises(error):
            cls(sweeps=value)
        av = cls()
        with pytest.raises(error):
            av.sweeps = value
        assert av.sweeps == 1
    av = cls()
    av.sweeps = 2
    assert av.sweeps == 2 and not any("sweeps" in key for key in av.state_dict())


# pins (2.1, 6.7, 7.6): the sensor argument (None, an int, the three names, a callable), read-only after construction;
# a bool or another type is a TypeError, an unknown name a ValueError
def test_sensor_argument_rule():
    cls = S.av_class()
    for sensor in (None, 0, 2, "density", "pressure", "density_pressure", lambda u: u[..., 0]):
        cls(sensor=sensor)
    av = cls(sensor="pressure")
    with pytest.raises(AttributeError):
        av.sensor = "density"
    assert av.sensor == "pressure"
    for sensor in (True, False, 1.5, [0], {"density": 1}):
        with pytest.raises(TypeError):
            cls(sensor=sensor)
    for sensor in ("velocity", "Density", ""):
        with pytest.raises(ValueError):
            cls(sensor=sensor)


class _ModuleSensor(nn.Module):
    """A learnable indicator u_0 + a u_0^2 (an nn.Module sensor, 8.5)."""

    def __init__(self):
        super().__init__()
        self.a = nn.Parameter(torch.tensor(0.3, dtype=DT))

    def forward(self, u):
        return u[..., 0] + self.a * u[..., 0] ** 2


# pins (8.5): NumPy integers are accepted as a sensor index; an nn.Module sensor is registered as a submodule (its
# parameters are the instance's and the law's, in their state_dicts) and the sensor is differentiable in them
# catches: numpy-index-rejected, sensor-module-unregistered
def test_numpy_index_and_module_sensors():
    V = L.space("tri", 1)
    U = L.random_state(V, 1, seed=7)
    ref = advection(V, av=AV(sensor=0)).sensor(U)
    for index in (np.int64(0), np.int32(0)):
        close(advection(V, av=AV(sensor=index)).sensor(U), ref, rtol=0, atol=0, what="a NumPy index")
    Ue = L.euler_state(V, seed=8)
    close(euler(V, av=AV(sensor=np.int64(3))).sensor(Ue), euler(V, av=AV(sensor=3)).sensor(Ue), rtol=0, atol=0)
    module = _ModuleSensor()
    av = AV(sensor=module)
    assert av.sensor is module
    assert any(m is module for m in av.modules()) and any(q is module.a for q in av.parameters())
    law = advection(V, av=av)
    assert any(t.data_ptr() == module.a.data_ptr() for t in law.state_dict().values())
    rule = G.library_rule(2, orders(V)[0])
    close(law.sensor(U), reference_sensor(V, U, rule=rule, indicator=lambda v: v[..., 0] + 0.3 * v[..., 0] ** 2),
          atol=1e-9, what="the module sensor")
    (g,) = torch.autograd.grad(law.sensor(U).sum(), module.a)
    assert bool(torch.isfinite(g)) and float(g.abs()) > 0


# pins (2.2, 6.2, 6.6, 6.7, 7.6, 8.5): from_space(shock_capturing=...), law.shock_capturing, has_viscous with shock
# capturing (LinearAdvection: also without diffusion), assignment of another instance or None, del (None), the law
# without shock capturing unchanged again; TypeError for anything else; NotImplementedError for p = 0 at construction
# and on assignment; a named sensor on a law that is not a CompressibleEuler and an int outside [0, C) raise
# ValueError; a failed assignment leaves the attribute unchanged
# catches: p0-allowed, assign-unchecked, named-any-law, assign-keeps-failed, del-unsupported
def test_attach_validate_and_has_viscous():
    V, V0 = L.space("tri", 1), L.space("tri", 0)
    av = AV()
    law = advection(V, av=av)
    assert law.shock_capturing is av and law.has_viscous
    plain = advection(V)
    assert plain.shock_capturing is None and not plain.has_viscous
    plain.shock_capturing = av
    assert plain.shock_capturing is av and plain.has_viscous
    U = L.random_state(V, 1, seed=4)
    r0 = advection(V).residual(U)
    plain.shock_capturing = None
    assert plain.shock_capturing is None and not plain.has_viscous
    close(plain.residual(U), r0, rtol=1e-14, atol=1e-14, what="the law without shock capturing again")
    plain.shock_capturing = av
    del plain.shock_capturing                                  # sets it to None (8.5)
    assert plain.shock_capturing is None and not plain.has_viscous
    other = AV(strength=0.5)
    law.shock_capturing = other
    assert law.shock_capturing is other
    assert advection(V, diffusion=0.1).has_viscous and advection(V, av=av, diffusion=0.1).has_viscous
    e = euler(V, av=AV())
    assert e.has_viscous and not euler(V).has_viscous
    for bad in (5, "density", S.av_class(), nn.Linear(1, 1), {"strength": 1.0}):
        with pytest.raises(TypeError):
            law.shock_capturing = bad
        assert law.shock_capturing is other
    with pytest.raises(TypeError):
        advection(V, av=5)
    with pytest.raises(NotImplementedError):
        advection(V0, av=AV())
    with pytest.raises(NotImplementedError):
        euler(V0, av=AV())
    law0 = advection(V0)
    with pytest.raises(NotImplementedError):
        law0.shock_capturing = AV()
    assert law0.shock_capturing is None and not law0.has_viscous
    for sensor in ("density", "pressure", "density_pressure"):
        with pytest.raises(ValueError):
            advection(V, av=AV(sensor=sensor))
        with pytest.raises(ValueError):
            law.shock_capturing = AV(sensor=sensor)
        assert law.shock_capturing is other
    for sensor in (1, 5, -1):                                  # C = 1 for LinearAdvection
        with pytest.raises(ValueError):
            advection(V, av=AV(sensor=sensor))
    assert euler(V, av=AV(sensor=3)).shock_capturing.sensor == 3   # C = 4 in 2-D
    for sensor in (4, -1):
        with pytest.raises(ValueError):
            euler(V, av=AV(sensor=sensor))
    with pytest.raises(ValueError):
        e.shock_capturing = AV(sensor=7)
    assert e.shock_capturing.sensor is None


# pins (6.7, 7.6): a callable sensor must return a real floating tensor of exactly the leading shape of its argument
# (no squeezing): ValueError otherwise, whenever the sensor is evaluated (sensor, viscosity, the residual)
# catches: callable-squeeze
def test_callable_sensor_results():
    V = L.space("tri", 1)
    U = L.random_state(V, 1, seed=5)
    bad = [lambda u: u, lambda u: u[..., 0, 0], lambda u: 1.0, lambda u: u[..., 0].detach().numpy(),
           lambda u: u[..., 0] > 0, lambda u: u[..., 0] * (1 + 0j), lambda u: u[..., 0].sum()]
    for fn in bad:
        for call in ("sensor", "viscosity", "rhs"):
            with pytest.raises(ValueError):
                law = advection(V, av=AV(sensor=fn))
                getattr(law, call)(U)
    law = advection(V, av=AV(sensor=lambda u: u[..., 0] ** 2))
    close(law.sensor(U), reference_sensor(V, U, rule=G.library_rule(2, orders(V)[0]),
                                          indicator=lambda v: v[..., 0] ** 2), atol=1e-9, what="the callable u^2")


# pins (2.2, 6.7): sensor and viscosity raise ValueError without shock capturing
def test_diagnostics_need_shock_capturing():
    V = L.space("tri", 1)
    U = L.random_state(V, 1, seed=6)
    for law in (advection(V), advection(V, diffusion=0.1), euler(V)):
        Ui = U if law.components == 1 else L.euler_state(V, seed=6)
        with pytest.raises(ValueError):
            law.sensor(Ui)
        with pytest.raises(ValueError):
            law.viscosity(Ui)


def _no_speed_class():
    """A law with flux, numerical_flux and boundary_state but no wave speed (no max_speed, no cell_speed)."""
    Base = G.dg("ConservationLaw")

    class NoSpeed(Base):
        components = 1

        def __post_init__(self, b):
            self.register_buffer("b", torch.as_tensor(b, dtype=self.dtype, device=self.device))

        def flux(self, u, x, t):
            return u[..., None] * self.b

        def numerical_flux(self, um, up, n, x, t):
            bn = (self.b * n).sum(-1)[..., None]
            return 0.5 * bn * (um + up) - 0.5 * bn.abs() * (up - um)

        def boundary_state(self, name, u, n, x, t):
            return torch.zeros_like(u)

    class PureDiffusion(Base):
        components = 1

        def viscous_flux(self, u, grad_u, x, t):
            return 0.3 * grad_u

        def diffusivity(self, u, x, t):
            return torch.full(u.shape[:-1], 0.3, dtype=u.dtype, device=u.device)

        def boundary_state(self, name, u, n, x, t):
            return torch.zeros_like(u)
    return NoSpeed, PureDiffusion


# pins (3.1, 6.7, 7.4): with shock capturing a law without a wave speed raises NotImplementedError at the entry of
# viscosity, the residual methods and time_step, also on an empty mesh; sensor works on any law; lifted_gradient does
# not compute eps (works, and equals the one without shock capturing)
# catches: time-step-no-check
@pytest.mark.parametrize("empty", [False, True])
def test_missing_wave_speed(empty):
    from tensormesh.space import FunctionSpace
    NoSpeed, PureDiffusion = _no_speed_class()
    mesh = R.empty_mesh(2) if empty else L.mesh("tri")
    V = FunctionSpace(mesh, "DG", 1)
    U = torch.zeros(V.n_dofs, 1, dtype=DT) if empty else L.random_state(V, 1, seed=8)
    for law, plain in ((NoSpeed.from_space(V, [1.0, 0.3], shock_capturing=AV()), NoSpeed.from_space(V, [1.0, 0.3])),
                       (PureDiffusion.from_space(V, shock_capturing=AV()), PureDiffusion.from_space(V))):
        for call in ("rhs", "residual", "volume_residual", "facet_residual", "viscous_volume_residual",
                     "viscous_facet_residual", "viscosity", "time_step"):
            with pytest.raises(NotImplementedError):
                getattr(law, call)(U)
        s = law.sensor(U)
        assert tuple(s.shape) == (mesh.entities.n_cell,) and bool(torch.isfinite(s).all())
        plain.rhs(U)
        close(law.lifted_gradient(U), plain.lifted_gradient(U), what="lifted_gradient with shock capturing")
    PureDiffusion.from_space(V).time_step(U)                  # without shock capturing a pure diffusion law steps


# ======================================================================================
# 3.1, 6.3: the sensor
# ======================================================================================
SENSOR_CASES = [(2, 1, "mesh"), (2, 2, "mesh"), (2, 3, "mesh"), (2, 2, "sorted"), (2, 3, "sorted"), (3, 1, "mesh"),
                (3, 2, "mesh"), (3, 2, "sorted")]


# pins (3.1, 6.3, 7.5): s_K = log10(clamp(E_top / (E_all + delta), min = r_min)) with the modal energies of the
# orthonormal basis ordered by degree, on shuffled meshes of both orientations and on a sorted-frame family; fields
# with chosen modal content per cell (a + alpha psi_top + beta psi_1, my own basis), pure constants clamped to
# log10(r_min); the same for a batch
# catches: top-wrong-end
@pytest.mark.parametrize("D, p, frame", SENSOR_CASES)
def test_sensor_modal_energies(D, p, frame):
    mesh = L.mesh(mesh_of(D))
    V = space(mesh, p, frame)
    E = mesh.entities.n_cell
    a = spread(E, 0.4, 1.6, 10 * p + D)
    s_target = spread(E, -9.0, -0.05, 11 * p + D)
    s_target[::5] = -math.inf
    alpha = alpha_for(s_target, a)
    beta = 0.4 * spread(E, -1.0, 1.0, 12 * p + D)
    beta[::5] = 0.0
    U = reference_dofs(V, top_field(D, p, a, alpha, beta), frame)
    law = advection(V, av=AV())
    s = law.sensor(U)
    ref = reference_sensor(V, U, frame)
    close(s, ref, rtol=0, atol=1e-9, what="the sensor")
    clamped = (alpha == 0) & (beta == 0)
    assert bool(((s[clamped] + 16.0).abs() < 1e-12).all()), s[clamped]
    batch = torch.stack([U, 2.0 * U, -U])
    close(law.sensor(batch), torch.stack([ref, ref, ref]), atol=1e-9, what="a batch (the ratio is scale invariant)")


# pins (1 constraint 3, 3.1, 6.3, 6.10 test 1): a physical polynomial of degree < p (straight cells) gives s =
# log10(r_min) and eps = 0 exactly; a polynomial with a degree-p part gives the ratio of its modal energies; a step
# across cells (nodal interpolation at a position with top-degree content) gives eps at full strength c h lambda / p
# (explicit threshold), and with the default parameters eps > 0 in the cell with the largest s
# catches: top-wrong-end, strength-no-p, ramp errors
@pytest.mark.parametrize("D, p", [(2, 1), (2, 2), (2, 3), (3, 1), (3, 2)])
def test_sensor_low_degree_polynomials_and_steps(D, p):
    mesh = L.mesh(mesh_of(D))
    V = L.space(mesh_of(D), p)
    law = advection(V, av=AV())
    low = R.Polynomial(D, p - 1, seed=20 + p)
    U = physical_dofs(V, lambda y: low(y)[..., None])
    s = law.sensor(U)
    assert bool(((s + 16.0).abs() < 1e-12).all()), s
    assert bool((law.viscosity(U) == 0).all())
    full = R.Polynomial(D, p, seed=30 + p)
    U = physical_dofs(V, lambda y: full(y)[..., None])
    close(law.sensor(U), reference_sensor(V, U), atol=1e-9, what="a physical polynomial of degree p")
    k = torch.tensor([0.83, 0.41, -0.29][:D], dtype=DT)

    def step(y):
        return (y @ k > 0.137).to(DT)[..., None] + 0.25
    U = physical_dofs(V, step)
    ref = reference_sensor(V, U)
    cut = ref > -3.4                    # (the cut cells measured -2.35 for tetrahedra at p = 2, -1.3 to -0.3 else)
    assert int(cut.sum()) >= 2, ref
    sharp = advection(V, av=AV(threshold=-4.0, width=0.5, strength=0.8, sweeps=0))
    eps = sharp.viscosity(U)
    h = cell_sizes(sharp)
    close(eps[cut], 0.8 * h[cut] * adv_speed(D) / p, rtol=1e-12, atol=0, what="full strength")
    assert bool((eps[ref <= -4.5] == 0).all())
    assert float(law.viscosity(U)[torch.argmax(ref)]) > 0


# pins (3.1, 6.3): the sensor does not depend on the local vertex order of a cell (the same physical field on the same
# cells numbered differently): exactly for indicators in P_p, on the symmetric default rules for the Euler pressure
@pytest.mark.parametrize("D, p", [(2, 1), (2, 2), (2, 3), (3, 1), (3, 2)])
def test_sensor_invariant_under_vertex_order(D, p):
    from tensormesh.space import FunctionSpace
    mesh = L.fresh_mesh(mesh_of(D))
    et = mesh.default_element_type
    pts = mesh.points.detach().cpu().numpy()
    cells = mesh.cells[et].cpu().numpy()
    rng = np.random.default_rng(5)
    other = Mesh(meshio.Mesh(points=pts, cells=[(et, np.array([c[rng.permutation(D + 1)] for c in cells]))]))
    poly = R.Polynomial(D, p, seed=40 + p)
    k = torch.tensor([0.71, -0.38, 0.52][:D], dtype=DT)

    def field(y):
        return (0.3 * poly(y) + 2.0 * (y @ k > 0.05).to(DT) + 1.0)[..., None]
    sensors, pressures = [], []
    for m in (mesh, other):
        V = FunctionSpace(m, "DG", p)
        sensors.append(advection(V, av=AV()).sensor(physical_dofs(V, field)))
        if p <= 2:
            def state(y):
                rho = field(y)[..., 0]
                pr = 1.0 + 0.4 * (y @ k < 0.05).to(DT) + 0.1 * poly(y)
                return G.euler_conservative(rho, torch.tensor([0.3, -0.2, 0.1][:D], dtype=DT).expand(y.shape), pr)
            pressures.append(euler(V, av=AV(sensor="pressure")).sensor(physical_dofs(V, state)))
    close(sensors[1], sensors[0], atol=1e-9, what="the sensor of a polynomial indicator, vertex order permuted")
    if pressures:
        close(pressures[1], pressures[0], atol=1e-9, what="the pressure sensor, vertex order permuted")


# pins (6.3): on curved cells the sensor works in the reference coordinates (with the reference weights D! w_q): a
# polynomial of degree < p in the reference coordinates of each cell gives log10(r_min), a field with a top-degree part
# my modal energies
@pytest.mark.parametrize("D, p", [(2, 2), (2, 3), (3, 2)])
def test_sensor_on_curved_cells(D, p):
    V = L.space("tri6c" if D == 2 else "tet10c", p)
    E = V.mesh.entities.n_cell
    law = advection(V, av=AV())
    low = R.Polynomial(D, p - 1, seed=50 + p)
    U = reference_dofs(V, lambda cells, xi: low(xi.reshape(-1, D)).reshape(xi.shape[0], xi.shape[1], 1))
    assert bool(((law.sensor(U) + 16.0).abs() < 1e-12).all())
    a = spread(E, 0.5, 1.5, 51)
    U = reference_dofs(V, top_field(D, p, a, alpha_for(spread(E, -6.0, -0.3, 52), a), 0.3 * a))
    close(law.sensor(U), reference_sensor(V, U), atol=1e-9, what="the sensor on curved cells")


# pins (6.3, 7.5): the constants of the ratio, delta = 1e-30 (float64) and 1e-8 (float32), r_min = 1e-16 and 1e-12: a
# field whose modal energy is of the size of delta (amplitude sqrt(delta)) has s = log10(E_top / (E_all + delta)), which
# differs from the ratio without delta by up to log10(2) and more
# catches: delta-f32-old (delta = 1e-10 in float32, the value of 6.3 that 7.5 replaced), delta-missing
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_sensor_constants(dtype):
    V = L.space("tri", 2)
    E = V.mesh.entities.n_cell
    delta, r_min = S.CONSTANTS[dtype]
    a = spread(E, 0.3, 3.0, 1050)
    U = math.sqrt(delta) * reference_dofs(V, top_field(2, 2, a, alpha_for(spread(E, -3.0, -0.5, 1051), a)))
    law = advection(V, av=AV())
    if dtype == torch.float32:
        law = law.float()
    s = law.sensor(U.to(dtype)).to(DT)
    ref = reference_sensor(V, U, dtype=dtype)
    close(s, ref, rtol=0, atol=1e-9 if dtype == torch.float64 else 2e-4, what="s with delta of %s" % dtype)
    xi, w = R.own_rule_for(2, 4)
    et, ea = S.modal_energies(S.mesh_frame_values(V.mesh, 2, V.cell_dofs, U, xi)[..., 0], xi, w, 2, 2)
    bare = torch.log10(torch.clamp(et / ea, min=r_min))
    assert float((bare - ref).abs().max()) > 0.3, "the case does not depend on delta"
    zero = law.sensor(torch.zeros_like(U, dtype=dtype))
    assert float((zero.to(DT) - math.log10(r_min)).abs().max()) < 1e-5


# pins (2.1, 6.7): the named sensors of CompressibleEuler and its subclasses (with gamma = 1.67); default "density";
# an int is a component; my values with the residual's cell rule (nonlinear indicators). (The sensor is invariant under
# a scaling of its indicator and p = (gamma - 1)(E - |m|^2 / (2 rho)) is linear in gamma - 1, so the named sensors do
# not depend on gamma at all: a law that used 1.4 instead of its own gamma could not be told apart, and is harmless.)
@pytest.mark.parametrize("D, p", [(2, 1), (2, 2), (3, 1)])
def test_named_sensors_use_the_law_gamma(D, p):
    V = L.space(mesh_of(D), p)
    gamma = 1.67
    U = L.euler_state(V, seed=60 + p, speed=0.6, rho=(0.4, 1.6), pressure=(0.3, 2.0))
    xi, w = G.library_rule(D, orders(V)[0])
    vals = S.mesh_frame_values(V.mesh, p, V.cell_dofs, U, xi)
    rho, _, pr = G.euler_primitive(vals, gamma)
    cases = [(None, rho), ("density", rho), ("pressure", pr), ("density_pressure", rho * pr), (D + 1, vals[..., -1]),
             (1, vals[..., 1])]
    for sensor, g in cases:
        et, ea = S.modal_energies(g, xi, w, D, p)
        ref = S.sensor_value(et, ea)
        close(euler(V, av=AV(sensor=sensor), gamma=gamma).sensor(U), ref, atol=1e-9, what="sensor %r" % (sensor,))
        if sensor in ("pressure", "density_pressure"):
            close(navier_stokes(V, av=AV(sensor=sensor), gamma=gamma).sensor(U), ref, atol=1e-9,
                  what="Navier-Stokes sensor %r" % (sensor,))


# ======================================================================================
# 3.1, 6.3, 6.4, 6.5, 7.3, 7.6: ramp, scale, threshold, sweep
# ======================================================================================
# pins (3.1, 6.3, 7.3): eps = c theta h lambda / p with the sin^2 ramp between s0 - kappa and s0 + kappa (exactly zero
# below), h of unit 5, lambda = max over the cell points of sqrt(|a|^2 + tau^2) (also a callable velocity and t)
# catches: ramp-linear, width-full, strength-no-p, lambda-mean, ramp errors
@pytest.mark.parametrize("D, p", [(2, 1), (2, 2), (2, 3), (3, 2)])
def test_ramp_and_scale(D, p):
    V = L.space(mesh_of(D), p)
    E = V.mesh.entities.n_cell
    s0, kappa, c = -2.3, 0.6, 0.7
    a = spread(E, 0.6, 1.4, 70 + p)
    U = reference_dofs(V, top_field(D, p, a, alpha_for(spread(E, s0 - 1.6 * kappa, s0 + 1.6 * kappa, 71 + p), a)))
    law = advection(V, av=AV(strength=c, threshold=s0, width=kappa, sweeps=0))
    s = reference_sensor(V, U)
    theta = S.ramp(s, s0, kappa)
    assert bool((theta == 0).any()) and bool((theta == 1).any()) and bool(((theta > 0.05) & (theta < 0.95)).any())
    h = cell_sizes(law)
    eps = law.viscosity(U)
    close(eps, S.scale(theta, h, adv_speed(D), c, p), rtol=1e-9, atol=1e-14, what="eps")
    assert bool((eps[s < s0 - kappa - 1e-6] == 0).all()), "eps is not exactly zero below the ramp"

    def velocity(x, t):
        return (1 + t) * torch.stack([1 + 0.3 * x[..., 0], 0.5 - 0.2 * x[..., 1]] + [0.1 * x[..., 0]] * (D - 2), -1)
    moving = advection(V, av=AV(strength=c, threshold=s0, width=kappa, sweeps=0), velocity=velocity)
    xi, _ = G.library_rule(D, orders(V)[0])
    lam = S.advection_av_speed(velocity(S.physical_points(V.mesh, xi), torch.tensor(0.4, dtype=DT))).amax(-1)
    close(moving.viscosity(U, t=0.4), S.scale(theta, h, lam, c, p), rtol=1e-9, atol=1e-14,
          what="eps with lambda the largest speed at the cell points, at t = 0.4")
    assert bool((advection(V, av=AV(strength=0.0)).viscosity(U) == 0).all())


# pins (6.4, 3.1): for Euler, lambda_K = max over the cell points of sqrt(|v|^2 + 1e-12 c^2) + c (the density varies in
# the cell, so does c), also at rest, where it is (1 + 1e-6) c
# catches: lambda-mean, euler-vector-norm
@pytest.mark.parametrize("p", [1, 2])
def test_viscosity_of_euler(p):
    V = L.space("tri", p)
    E = V.mesh.entities.n_cell
    a = spread(E, 0.8, 1.2, 80 + p)
    rho = reference_dofs(V, top_field(2, p, a, alpha_for(spread(E, -3.5, -1.6, 81 + p), a)))[:, 0]
    U = euler_dofs(V, rho, [0.3, -0.2], 1.0)
    law = euler(V, av=AV(threshold=-2.4, width=0.5, sweeps=0, strength=1.3))
    s = reference_sensor(V, U)
    xi, _ = G.library_rule(2, orders(V)[0])
    lam = S.euler_av_speed(S.mesh_frame_values(V.mesh, p, V.cell_dofs, U, xi)).amax(-1)
    assert float(S.mesh_frame_values(V.mesh, p, V.cell_dofs, U, xi)[..., 0].min()) > 0.1
    theta = S.ramp(s, -2.4, 0.5)
    assert bool((theta == 0).any()) and bool((theta == 1).any()) and bool(((theta > 0) & (theta < 1)).any())
    close(law.viscosity(U), S.scale(theta, cell_sizes(law), lam, 1.3, p), rtol=1e-9, atol=1e-14,
          what="eps of Euler")
    rest = euler_dofs(V, rho, [0.0, 0.0], 1.0)                 # at rest lambda = (1 + 1e-6) c exactly (6.4)
    lam = S.euler_av_speed(S.mesh_frame_values(V.mesh, p, V.cell_dofs, rest, xi)).amax(-1)
    close(law.viscosity(rest), S.scale(theta, cell_sizes(law), lam, 1.3, p), rtol=1e-11, atol=0,
          what="eps of a gas at rest, lambda = sqrt(1e-12 c^2) + c")


# pins (3.1, 7.6): s_0 = -threshold_offset - 4 log10(p) for every p with an explicit offset; an explicit threshold
# overrides both; threshold_offset=None reads ArtificialViscosity.default_threshold_offset, one number for every p
# (8.2)
# catches: threshold-p, threshold-no-override
@pytest.mark.parametrize("p", [1, 2, 3])
def test_threshold_scaling_with_degree(p):
    V = L.space("tri", p)
    E = V.mesh.entities.n_cell
    c, kappa = 1.3, 0.5
    s0 = S.threshold_from_offset(p, c)
    a = spread(E, 0.7, 1.3, 90 + p)
    U = reference_dofs(V, top_field(2, p, a, alpha_for(spread(E, s0 - 0.45, s0 + 0.45, 91 + p), a)))
    s = reference_sensor(V, U)
    law = advection(V, av=AV(threshold_offset=c, width=kappa, sweeps=0, strength=1.0))
    h = cell_sizes(law)
    close(law.viscosity(U), S.scale(S.ramp(s, s0, kappa), h, adv_speed(2), 1.0, p), rtol=1e-9, atol=1e-14,
          what="s0 = -c - 4 log10 p")
    both = advection(V, av=AV(threshold=s0 + 0.2, threshold_offset=c + 5.0, width=kappa, sweeps=0,
                              strength=1.0))
    close(both.viscosity(U), S.scale(S.ramp(s, s0 + 0.2, kappa), h, adv_speed(2), 1.0, p), rtol=1e-9, atol=1e-14,
          what="an explicit threshold overrides threshold_offset")
    default = S.av_class().default_threshold_offset
    if isinstance(default, numbers.Real) and not isinstance(default, bool):              # one value for every p (8.2)
        close(advection(V, av=AV(width=kappa, sweeps=0)).viscosity(U),
              advection(V, av=AV(threshold_offset=float(default), width=kappa, sweeps=0)).viscosity(U), rtol=1e-12,
              what="threshold_offset=None is the class default")


def _sweep_case(V, centre, seed, s_hot=-0.5):
    """A frozen sensor with one hot cell (theta = 1), one cell inside the ramp far from it, the others cold."""
    E = V.mesh.entities.n_cell
    s = torch.full((E,), -math.inf, dtype=DT)
    s[centre] = s_hot
    far = (centre + E // 2) % E
    s[far] = -2.1
    return frozen_sensor(V, s)


# pins (3.1, 6.5): sweeps times eps <- max(eps, 1/2 max over the facet neighbours of eps) (Jacobi, the boundary slots
# holding the cell itself), exactly zero beyond `sweeps` facet steps from the hot cell
# catches: sweep-all, sweep-factor-one, sweep-none
@pytest.mark.parametrize("D, sweeps", [(2, 0), (2, 1), (2, 2), (2, 3), (3, 1), (3, 2)])
def test_neighbour_sweep(D, sweeps):
    V = L.space(mesh_of(D), 1)
    E = V.mesh.entities.n_cell
    g, s = _sweep_case(V, 3, 100 + sweeps)
    law = advection(V, av=AV(sensor=g, strength=0.9, threshold=-2.0, width=0.5, sweeps=sweeps))
    eps0 = frozen_eps(law, s, 0.9, -2.0, 0.5, adv_speed(D))
    nbrs = S.neighbour_lists(V.mesh)
    ref = S.sweep(eps0, nbrs, sweeps)
    U = L.random_state(V, 1, seed=3)
    eps = law.viscosity(U)
    close(eps, ref, rtol=1e-12, atol=0, what="eps after %d sweeps" % sweeps)
    assert bool((eps[ref == 0] == 0).all()) and int((ref == 0).sum()) > 0


# pins (3.1, 6.5): the neighbour sweep counts periodic facets as interior (guarded until periodic meshes exist)
@S.needs_periodic
def test_periodic_neighbour_sweep():
    from tensormesh.space import FunctionSpace
    mesh = R.grid_mesh(2, 1, seed=17, n=(4, 3), affine=(np.eye(2), np.zeros(2)))
    mesh.make_periodic([4.0, 0.0], [0.0, 3.0])
    assert mesh.entities.boundary_facets.numel() == 0
    V = FunctionSpace(mesh, "DG", 1)
    pts = mesh.points.detach().cpu().to(DT)
    corners = mesh.cells[mesh.default_element_type].cpu().long()[:, :3]
    centroid = pts[corners].mean(1)
    hot = int(torch.argmin(centroid[:, 0] + 0.01 * centroid[:, 1]))          # a cell on the side x = 0
    g, s = _sweep_case(V, hot, 7)
    h = S.cell_sizes_local(mesh)                             # (not G.cell_sizes: periodic facets, see there)
    for sweeps in (1, 2):
        law = advection(V, av=AV(sensor=g, strength=1.0, threshold=-2.0, width=0.5, sweeps=sweeps))
        eps0 = S.scale(S.ramp(s, -2.0, 0.5), h, adv_speed(2), 1.0, 1)
        ref = S.sweep(eps0, S.neighbour_lists(mesh), sweeps)
        eps = law.viscosity(L.random_state(V, 1, seed=4))
        close(eps, ref, rtol=1e-12, atol=0, what="periodic sweep")
        across = [K for K in S.neighbour_lists(mesh)[hot] if float(centroid[K, 0]) > 2.0]
        assert across and all(float(eps[K]) > 0 for K in across), "the neighbour across the periodic side"


# ======================================================================================
# 6.1, 7.4: the artificial residual
# ======================================================================================
DENSE_CASES = [("hand2", 1, None), ("hand2", 2, None), ("hand2", 2, 1.7), ("hand2c", 2, None), ("hand3", 1, None),
               ("hand3", 2, 2.5), ("hand3c", 1, None)]


# pins (6.1, 7.4, 7.7): the artificial residual with a frozen eps that jumps between the cells (full, inside the ramp,
# zero; the zero moves around) against my dense reference: volume - sum eps_K int (grad_h u + L_int) . grad phi,
# interior facets 1/2 (eps- (grad u- + eta r-) + eps+ (grad u+ + eta r+)) . n, nothing on boundary facets, on straight
# and curved cells of both orientations, 2-D and 3-D, default and other penalties; viscous_volume_residual and
# viscous_facet_residual are the two parts; R(law) - R(law without shock capturing) is their sum
# catches: eps-minus-both, eps-plus-both, boundary-lifting, av-boundary-flux, fused-only
@pytest.mark.parametrize("name, p, penalty", DENSE_CASES)
def test_artificial_residual_against_dense_reference(name, p, penalty):
    mesh = L.mesh(name)
    D = mesh.entities.dim
    V = L.space(name, p)
    for case, s_target in enumerate(([-1.0, -2.25, -math.inf], [-math.inf, -1.2, -1.85], [-1.9, -math.inf, -0.7])):
        g, s = frozen_sensor(V, torch.tensor(s_target, dtype=DT))
        law = advection(V, av=AV(sensor=g, strength=1.3, threshold=-2.0, width=0.5, sweeps=0),
                        viscous_penalty=penalty)
        plain = advection(V, viscous_penalty=penalty)
        U = L.random_state(V, 1, seed=200 + case)
        eps = frozen_eps(law, s, 1.3, -2.0, 0.5, adv_speed(D))
        close(law.viscosity(U), eps, rtol=1e-12, atol=0, what="the frozen eps")
        eta = D + 2 if penalty is None else penalty
        vol, fac = S.dense_av_residual(mesh, p, V.cell_dofs, U, eps, eta, (law.quadrature_order,
                                                                            law.facet_quadrature_order))
        scale = float((vol + fac).abs().max())
        assert scale > 1e-3
        close(law.residual(U) - plain.residual(U), vol + fac, rtol=0, atol=1e-11, what="R - R0 (case %d)" % case)
        close(law.viscous_volume_residual(U), vol, rtol=0, atol=1e-11, what="viscous_volume_residual")
        close(law.viscous_facet_residual(U), fac, rtol=0, atol=1e-11, what="viscous_facet_residual")
        close(law.rhs(U) - plain.rhs(U), law.mass_inverse(vol + fac), rtol=0, atol=1e-10, what="rhs")


# pins (1, 3.1, 6.1, 6.4): for a system the artificial flux eps_K grad u acts on every component with the eps of the
# cell (Euler, the frozen sensor; lambda the smooth wave speed of the state at the cell points), against my dense
# reference with C = 4, on straight and curved cells
@pytest.mark.parametrize("name, p", [("hand2", 1), ("hand2", 2), ("hand2c", 1), ("hand3", 1)])
def test_artificial_residual_of_a_system(name, p):
    V = L.space(name, p)
    D = V.dim
    g, s = frozen_sensor(V, torch.tensor([-0.9, -2.15, -1.7], dtype=DT))
    law = euler(V, av=AV(sensor=g, strength=0.8, threshold=-2.0, width=0.5, sweeps=0), riemann="hllc")
    plain = euler(V, riemann="hllc")
    U = L.euler_state(V, seed=250 + p, speed=0.5, rho=(0.6, 1.4), pressure=(0.6, 1.4))
    xi, _ = G.library_rule(D, law.quadrature_order)
    lam = S.euler_av_speed(S.mesh_frame_values(V.mesh, p, V.cell_dofs, U, xi)).amax(-1)
    eps = frozen_eps(law, s, 0.8, -2.0, 0.5, lam)
    close(law.viscosity(U), eps, rtol=1e-12, atol=0, what="eps of the system")
    vol, fac = S.dense_av_residual(V.mesh, p, V.cell_dofs, U, eps, D + 2, (law.quadrature_order,
                                                                         law.facet_quadrature_order))
    assert float((vol + fac).abs().max()) > 1e-3
    close(law.residual(U) - plain.residual(U), vol + fac, rtol=0, atol=1e-11, what="the artificial part of Euler")


# pins (8.5, the developer contract of the private hooks): the context of a law with shock capturing is eps itself or
# an object with an .epsilon attribute, and the artificial term uses it (my dense reference with that eps); anything
# else raises TypeError; without shock capturing a two-argument _viscous_context of 7b keeps working
# catches: context-any
def test_viscous_context_contract():
    import types
    V = L.space("hand2", 1)
    fixed = torch.tensor([0.02, 0.0, 0.05], dtype=DT)
    U = L.random_state(V, 1, seed=260)
    plain = advection(V)

    class FixedEps(LA()):
        def _viscous_context(self, u, t, uq=None):
            return fixed.to(u.dtype).expand(tuple(u.shape[:-2]) + (3,))

    class WrappedEps(LA()):
        def _viscous_context(self, u, t, uq=None):
            return types.SimpleNamespace(epsilon=fixed.to(u.dtype).expand(tuple(u.shape[:-2]) + (3,)))

    class Wrong(LA()):
        def _viscous_context(self, u, t, uq=None):
            return "eps"

    class TwoArguments(LA()):
        def _viscous_context(self, u, t):
            return super()._viscous_context(u, t)
    vol, fac = S.dense_av_residual(V.mesh, 1, V.cell_dofs, U, fixed, 4, orders(V)[:2])
    for cls in (FixedEps, WrappedEps):
        law = cls.from_space(V, VEL[:2], inflow=0.0, shock_capturing=AV())
        close(law.residual(U) - plain.residual(U), vol + fac, rtol=0, atol=1e-11, what=cls.__name__)
    with pytest.raises(TypeError):
        Wrong.from_space(V, VEL[:2], inflow=0.0, shock_capturing=AV()).residual(U)
    two = TwoArguments.from_space(V, VEL[:2], inflow=0.0, diffusion=0.05)
    close(two.residual(U), advection(V, diffusion=0.05).residual(U), rtol=1e-13, atol=1e-13,
          what="a two-argument _viscous_context without shock capturing")


# pins (3.2.3, 6.1, 7.7): the frozen artificial operator (eps jumping between cells, boundary data inflow = 0 that
# differ from the state) is symmetric and negative semi-definite on straight meshes with boundaries
# catches: eps-minus-both, eps-plus-both, boundary-lifting, av-boundary-flux
@pytest.mark.parametrize("name, p", [("small-tri", 1), ("small-tri", 2), ("hand2", 2), ("small-tet", 1),
                                     ("hand3", 2), ("tri", 1)])
def test_frozen_operator_symmetric_negative(name, p):
    V = L.space(name, p)
    D, E = V.dim, V.mesh.entities.n_cell
    s_target = spread(E, -2.6, -0.8, 300 + p)
    s_target[::3] = -math.inf
    g, _ = frozen_sensor(V, s_target)
    law = advection(V, av=AV(sensor=g, threshold=-2.0, width=0.5, sweeps=0), inflow=0.0)
    plain = advection(V, inflow=0.0)
    A = residual_matrix(law, plain, V.n_dofs)
    scale = float(A.abs().max())
    assert scale > 1e-3
    asym = float((A - A.T).abs().max())
    assert asym < 1e-11 * scale, "the artificial operator is not symmetric: %.3e (scale %.3e)" % (asym, scale)
    top = float(torch.linalg.eigvalsh(0.5 * (A + A.T)).max())
    assert top < 1e-11 * scale, "positive eigenvalue %.3e (scale %.3e)" % (top, scale)


# pins (3.2.1, 6.9 item 9): Euler with shock capturing in a closed box of slip walls: the mass and energy integrals of
# rhs vanish to round-off, and integral(rhs) equals the one without shock capturing in every component (the artificial
# term is in divergence form and passes nothing through the boundary); also for a scalar law with inflow
# catches: av-boundary-flux
@pytest.mark.parametrize("D, p, riemann", [(2, 1, "rusanov"), (2, 2, "hllc"), (3, 1, "hllc")])
def test_conservation(D, p, riemann):
    V = L.space(mesh_of(D), p)
    U = L.euler_state(V, seed=400 + p, speed=0.5, rho=(0.4, 1.6), pressure=(0.4, 1.6))
    law, plain = euler(V, av=AV(), riemann=riemann), euler(V, riemann=riemann)
    eps = law.viscosity(U)
    assert int((eps > 0).sum()) >= V.mesh.entities.n_cell // 4
    r = law.rhs(U)
    scale = law.integral(r.abs())
    I, I0 = law.integral(r), plain.integral(plain.rhs(U))
    close(I, I0, rtol=0, atol=1e-12 * float(scale.max()), what="integral of rhs with and without shock capturing")
    assert abs(float(I[0])) < 1e-12 * float(scale[0]) and abs(float(I[-1])) < 1e-12 * float(scale[-1])
    Vs = L.space(mesh_of(D), p)
    Us = L.random_state(Vs, 1, seed=401)
    law, plain = advection(Vs, av=AV(threshold=-4.0), inflow=0.3), advection(Vs, inflow=0.3)
    assert float(law.viscosity(Us).max()) > 0
    close(law.integral(law.rhs(Us)), plain.integral(plain.rhs(Us)), rtol=0,
          atol=1e-12 * float(law.integral(law.rhs(Us).abs())), what="scalar integral with inflow")


# pins (6.1, 6.10, 7.4): physical and artificial terms together: the artificial part of CompressibleNavierStokes
# (no-slip walls, adiabatic and isothermal) equals that of CompressibleEuler (slip walls) for the same state (it uses
# grad_h u + L_int only and nothing on the boundary, whatever the boundary conditions); a closed box of adiabatic walls
# at rest keeps mass and energy; LinearAdvection(diffusion) likewise
# catches: boundary-lifting, av-boundary-flux
@pytest.mark.parametrize("D, p", [(2, 1), (2, 2), (3, 1)])
def test_with_physical_viscous_terms(D, p):
    V = L.space(mesh_of(D), p)
    U = L.euler_state(V, seed=500 + p, speed=0.5, rho=(0.5, 1.5), pressure=(0.5, 1.5))
    e_sc, e0 = euler(V, av=AV(threshold=-3.0)), euler(V)
    art = e_sc.residual(U) - e0.residual(U)
    assert float(art.abs().max()) > 1e-6
    for wall in (NS().wall(), NS().wall(temperature=1.3)):
        n_sc, n0 = navier_stokes(V, av=AV(threshold=-3.0), wall=wall), navier_stokes(V, wall=wall)
        close(n_sc.viscosity(U), e_sc.viscosity(U), rtol=1e-12, what="eps of Navier-Stokes and Euler")
        close(n_sc.residual(U) - n0.residual(U), art, rtol=0, atol=1e-11 * float(art.abs().max()),
              what="the artificial part with no-slip walls")
    n_sc = navier_stokes(V, av=AV(threshold=-3.0))
    I = n_sc.integral(n_sc.rhs(U))
    scale = n_sc.integral(n_sc.rhs(U).abs())
    assert abs(float(I[0])) < 1e-12 * float(scale[0]) and abs(float(I[-1])) < 1e-12 * float(scale[-1]), I
    Us = L.random_state(V, 1, seed=501)
    a_sc, a0 = advection(V, av=AV(threshold=-3.0), diffusion=0.05), advection(V, diffusion=0.05)
    b_sc, b0 = advection(V, av=AV(threshold=-3.0)), advection(V)
    ref = b_sc.residual(Us) - b0.residual(Us)
    close(a_sc.residual(Us) - a0.residual(Us), ref, rtol=0, atol=1e-11 * float(ref.abs().max()),
          what="the artificial part of an advection-diffusion law")


# pins (7.4, 1 constraint 2): Navier-Stokes with shock capturing (both terms active, L_bnd added out of place):
# the derivative of a function of rhs along a direction against central differences, and a finite second derivative
@pytest.mark.parametrize("p", [1, 2])
def test_navier_stokes_with_shock_capturing_gradients(p):
    V = L.space("small-tri", p)
    law = navier_stokes(V, av=AV(threshold=-2.5, width=1.5))
    U = L.euler_state(V, seed=550 + p, speed=0.4, rho=(0.7, 1.3), pressure=(0.7, 1.3))
    gen = torch.Generator().manual_seed(551)
    W = torch.randn(U.shape, generator=gen, dtype=DT)
    d = torch.randn(U.shape, generator=gen, dtype=DT)
    assert float(law.viscosity(U).max()) > 0
    Ug = U.clone().requires_grad_(True)
    (g,) = torch.autograd.grad((law.rhs(Ug) * W).sum(), Ug, create_graph=True)
    h = 1e-6
    with torch.no_grad():
        fd = (float((law.rhs(U + h * d) * W).sum()) - float((law.rhs(U - h * d) * W).sum())) / (2 * h)
    assert abs(float((g * d).sum()) - fd) < 1e-5 * max(1.0, abs(fd)), (float((g * d).sum()), fd)   # (HLLC kinks)
    (hv,) = torch.autograd.grad((g * d).sum(), Ug)
    assert bool(torch.isfinite(hv).all())


def _law_kinds(V):
    return {
        "euler": (lambda: euler(V, av=AV(threshold=-3.0)), lambda: L.euler_state(V, seed=600)),
        "navier_stokes": (lambda: navier_stokes(V, av=AV(threshold=-3.0)), lambda: L.euler_state(V, seed=601)),
        "advection_diffusion": (lambda: advection(V, av=AV(threshold=-3.0), diffusion=0.05),
                                lambda: L.random_state(V, 1, seed=602)),
        "advection": (lambda: advection(V, av=AV(threshold=-3.0)), lambda: L.random_state(V, 1, seed=603)),
    }


# pins (7.4, 7b 6.5 / 7.4): with shock capturing the fused residual equals the sum of the split methods, and a class
# that overrides volume_residual (no fused path) gets the same residual
# catches: fused-only
@pytest.mark.parametrize("kind", ["euler", "navier_stokes", "advection_diffusion", "advection"])
def test_fused_residual_equals_split_methods(kind):
    V = L.space("tri", 2)
    build, state = _law_kinds(V)[kind]
    law = build()
    U = state()
    r = law.residual(U)
    scale = float(r.abs().max())
    close(law.volume_residual(U) + law.facet_residual(U), r, rtol=0, atol=1e-12 * scale, what="split sum")
    base = type(law)

    def volume_residual(self, u, t=0.0):
        return base.volume_residual(self, u, t)
    law.__class__ = type("Split" + base.__name__, (base,), {"volume_residual": volume_residual})
    try:
        close(law.residual(U), r, rtol=0, atol=1e-12 * scale, what="a class without the fused path")
    finally:
        law.__class__ = base


def _only_boundary_flux_class():
    Base = G.dg("ConservationLaw")

    class OnlyBoundaryFlux(Base):
        """Linear advection with a boundary flux of its own and no boundary state."""
        components = 1

        def __post_init__(self, b):
            self.register_buffer("b", torch.as_tensor(b, dtype=self.dtype, device=self.device))

        def flux(self, u, x, t):
            return u[..., None] * self.b

        def max_speed(self, u, n, x, t):
            return (self.b * n).sum(-1).abs()

        def boundary_flux(self, name, u, n, x, t):
            return (self.b * n).sum(-1)[..., None] * u + 0.3 * (u - 0.2)
    return OnlyBoundaryFlux


# pins (6.1, 7.4): a law that overrides only boundary_flux (no boundary state) works with shock capturing; the default
# wave speed of the scaling is cell_speed (here the default sqrt(D) max_d max_speed(u, e_d)); the artificial part is
# the dense reference
@pytest.mark.parametrize("name, p", [("hand2", 1), ("hand3", 2)])
def test_law_with_only_a_boundary_flux(name, p):
    Law = _only_boundary_flux_class()
    V = L.space(name, p)
    D = V.dim
    b = [1.0, -0.7, 0.4][:D]
    g, s = frozen_sensor(V, torch.tensor([-1.0, -2.2, -1.6], dtype=DT))
    law = Law.from_space(V, b, shock_capturing=AV(sensor=g, threshold=-2.0, width=0.5, sweeps=0, strength=1.0))
    plain = Law.from_space(V, b)
    U = L.random_state(V, 1, seed=700)
    lam = math.sqrt(D) * max(abs(v) for v in b)
    eps = frozen_eps(law, s, 1.0, -2.0, 0.5, lam)
    close(law.viscosity(U), eps, rtol=1e-12, atol=0, what="eps with the default cell_speed")
    vol, fac = S.dense_av_residual(V.mesh, p, V.cell_dofs, U, eps, D + 2, (law.quadrature_order,
                                                                         law.facet_quadrature_order))
    close(law.residual(U) - plain.residual(U), vol + fac, rtol=0, atol=1e-11, what="the artificial part")
    dt = float(law.time_step(U))
    assert math.isfinite(dt) and 0 < dt < float(plain.time_step(U))
    close(law.integral(law.rhs(U)), plain.integral(plain.rhs(U)), rtol=0, atol=1e-12)


# ======================================================================================
# 7.2, 7b: the time step
# ======================================================================================
def _time_step_case(kind, p, penalty):
    """(law, U, lambda_K [E], nu_K [E], eps_K [E] before eps~) on the hand mesh of three cells: the large cell 2 hot,
    the small cells 0 and 1 cold (their eps~ is the neighbour's)."""
    mesh = L.mesh("hand2")
    V = L.space("hand2", p)
    D = 2
    g, s = frozen_sensor(V, torch.tensor([-math.inf, -math.inf, -0.8], dtype=DT))
    av = AV(sensor=g, strength=0.6, threshold=-2.0, width=0.5, sweeps=0)
    qo, fqo, _ = orders(V)
    gen = torch.Generator().manual_seed(800 + p)
    if kind in ("advection", "advection_diffusion"):
        nu = 0.02 if kind == "advection_diffusion" else None
        law = advection(V, av=av, diffusion=nu, viscous_penalty=penalty)
        U = L.random_state(V, 1, seed=801)
        a = torch.tensor(VEL[:D], dtype=DT)
        lam = S.cell_speeds(mesh, p, V.cell_dofs, U, 0.0, (qo, fqo),
                            max_speed=lambda u, n, x, t: (a * n).sum(-1).abs(),
                            cell_speed=lambda u, x, t: torch.linalg.vector_norm(a),
                            groups=[(mesh.entities.boundary_facets, lambda u, n, x, t: torch.zeros_like(u))])
        nu_k = torch.full((3,), nu or 0.0, dtype=DT)
        lam_av = adv_speed(D)
    else:
        rho = torch.ones(V.n_dofs, dtype=DT)
        v = 0.4 * (2 * torch.rand(V.n_dofs, D, generator=gen, dtype=DT) - 1)
        pr = 0.8 + 0.4 * torch.rand(V.n_dofs, generator=gen, dtype=DT)
        U = G.euler_conservative(rho, v, pr)
        if kind == "euler":
            law = euler(V, av=av, viscous_penalty=penalty)
            nu_k = torch.zeros(3, dtype=DT)

            def exterior(u, n, x, t):
                return G.euler_wall_state(u, n)
        else:
            mu = 0.01
            law = navier_stokes(V, av=av, mu=mu, viscous_penalty=penalty)
            nu_k = torch.full((3,), max(4.0 / 3.0, 1.4 / 0.72) * mu, dtype=DT)

            def exterior(u, n, x, t):
                return torch.cat([u[..., :1], -u[..., 1:-1], u[..., -1:]], -1)
        lam = S.cell_speeds(mesh, p, V.cell_dofs, U, 0.0, (qo, fqo),
                            max_speed=lambda u, n, x, t: G.euler_max_speed(u, n),
                            cell_speed=lambda u, x, t: G.euler_cell_speed(u),
                            groups=[(mesh.entities.boundary_facets, exterior)])
        xi, _ = G.library_rule(D, qo)
        lam_av = S.euler_av_speed(S.mesh_frame_values(mesh, p, V.cell_dofs, U, xi)).amax(-1)
    eps = frozen_eps(law, s, 0.6, -2.0, 0.5, lam_av)
    return law, U, lam, nu_k, eps


# pins (7.2, 7b 6.3 / 7.6): time_step = cfl min_K 1 / (lambda_K s_K + c_v max(1, eta / (D + 1)) (nu_K + eps~_K) s_K^2)
# with eps~_K = max(eps_K, eps of the facet neighbours); for inviscid laws too (nu = 0), with the scaling by the penalty
# catches: dt-no-eps, dt-eps-no-tilde
@pytest.mark.parametrize("kind, p, penalty", [("advection", 1, None), ("advection", 2, 9.0),
                                              ("advection_diffusion", 1, None), ("euler", 1, None),
                                              ("euler", 2, 1.5), ("euler", 1, 9.0), ("navier_stokes", 1, None)])
def test_time_step_formula(kind, p, penalty):
    law, U, lam, nu, eps = _time_step_case(kind, p, penalty)
    D = 2
    eta = D + 2 if penalty is None else penalty
    c_v = float(type(law).viscous_step_factor)
    close(law.viscosity(U), eps, rtol=1e-12, atol=0, what="eps")
    tilde = S.eps_tilde(eps, S.neighbour_lists(law.mesh))
    h = cell_sizes(law)
    ref = S.viscous_time_step(h, lam, nu, tilde, p, D, eta, c_v, 0.37)
    close(law.time_step(U, cfl=0.37), ref, rtol=1e-11, what="time_step with nu + eps~")
    without = S.viscous_time_step(h, lam, nu, eps, p, D, eta, c_v, 0.37)
    assert abs(float(without) / float(ref) - 1) > 1e-3, "the case cannot tell eps from eps~"
    assert float(S.viscous_time_step(h, lam, nu, 0 * eps, p, D, eta, c_v, 0.37)) > 1.05 * float(ref)


# pins (7.2): strength = 0 gives the time step of the law without shock capturing
def test_time_step_with_zero_strength():
    V = L.space("tri", 2)
    U = L.euler_state(V, seed=900)
    close(euler(V, av=AV(strength=0.0)).time_step(U), euler(V).time_step(U), rtol=1e-12)
    Us = L.random_state(V, 1, seed=901)
    close(advection(V, av=AV(strength=0.0)).time_step(Us), advection(V).time_step(Us), rtol=1e-12)


# ======================================================================================
# 1 constraint 2, 6.3, 6.4, 7.3, 7.5: finite values and derivatives
# ======================================================================================
def _degenerate_states(V, dtype):
    D, p = V.dim, V.degree
    states = [("zero", torch.zeros(V.n_dofs, 1, dtype=DT)), ("constant", torch.full((V.n_dofs, 1), 0.8, dtype=DT))]
    if p >= 2:
        low = R.Polynomial(D, p - 1, seed=17)
        states.append(("low degree", physical_dofs(V, lambda y: (0.3 * low(y) + 1.0)[..., None])))
    states.append(("random", L.random_state(V, 1, seed=18)))
    return [(name, U.to(dtype)) for name, U in states]


# pins (1 constraint 2, 6.3, 7.5): values and first and second derivatives of sensor, viscosity and rhs are finite for
# zero, constant, low-degree and random states, in float64 and float32; zero states give s = log10(r_min) (-16, -12)
# and eps = 0, constant and low-degree states s far below any threshold and eps = 0
# catches: delta-missing, delta-numerator, ramp-where
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("D, p", [(2, 1), (2, 2), (2, 3), (3, 2)])
def test_degenerate_states_are_finite(D, p, dtype):
    V = L.space(mesh_of(D), p)
    law = advection(V, av=AV())
    if dtype == torch.float32:
        law = law.float()
    _, r_min = S.CONSTANTS[dtype]
    for name, U in _degenerate_states(V, dtype):
        s = finite_derivatives(law.sensor, U, "sensor at the %s state" % name)
        e = finite_derivatives(law.viscosity, U, "viscosity at the %s state" % name)
        finite_derivatives(law.rhs, U, "rhs at the %s state" % name)
        if name == "zero":
            assert float((s - math.log10(r_min)).abs().max()) < 1e-5, s
        if name != "random":
            assert float(s.max()) < (math.log10(r_min) + 1e-9 if dtype == torch.float64 else -10.0), (name, s.max())
            assert bool((e == 0).all()), name


# pins (6.4, 6.10, 1 constraint 2): Euler at a gas at rest and at the Sod initial state: values, first and second
# derivatives of sensor, viscosity and rhs are finite (the wave speed of the scaling is smooth at v = 0); eps > 0 at
# the Sod state
# catches: euler-vector-norm (vector_norm at v = 0: first derivative 0, second NaN)
@pytest.mark.parametrize("D, p", [(2, 1), (2, 2), (3, 1)])
def test_euler_derivatives_at_rest_and_sod(D, p):
    V = L.space(mesh_of(D), p)
    law = euler(V, av=AV(), riemann="hllc")
    rest = euler_dofs(V, torch.ones(V.n_dofs, dtype=DT), torch.zeros(D), 1.0)
    k = torch.tensor([0.8, 0.5, -0.3][:D], dtype=DT)

    def sod(y):
        left = (y @ k < 0.11).to(DT)
        return G.euler_conservative(0.125 + 0.875 * left, torch.zeros(y.shape, dtype=DT), 0.1 + 0.9 * left)
    states = [("rest", rest), ("sod", physical_dofs(V, sod))]
    for name, U in states:
        for call in ("sensor", "viscosity", "rhs"):
            finite_derivatives(getattr(law, call), U, "%s at %s" % (call, name))
    assert float(law.viscosity(states[1][1]).max()) > 0


# pins (7.3): LinearAdvection(velocity=nn.Parameter(zeros)) with shock capturing: lambda = sqrt(|a|^2 + tau^2) with tau
# = 1e-12 (float64) / 1e-6 (float32), so eps = c theta h tau / p; first and second derivatives (state, velocity) finite
# catches: advection-vector-norm
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_zero_velocity_parameter(dtype):
    V = L.space("small-tri", 2)
    E = V.mesh.entities.n_cell
    a = nn.Parameter(torch.zeros(2, dtype=DT))
    law = advection(V, av=AV(threshold=-3.0, sweeps=0, strength=1.0), velocity=a)
    if dtype == torch.float32:
        law = law.float()
    vel = law.velocity
    assert isinstance(vel, nn.Parameter)
    a0 = spread(E, 0.7, 1.3, 1000)
    U = reference_dofs(V, top_field(2, 2, a0, alpha_for(spread(E, -1.5, -0.5, 1001), a0)))
    tau = 1e-6 if dtype == torch.float32 else 1e-12
    theta = S.ramp(reference_sensor(V, U), -3.0, 0.5)
    eps = law.viscosity(U.to(dtype))
    close(eps.to(DT), S.scale(theta, cell_sizes(law), tau, 1.0, 2), rtol=1e-4 if dtype == torch.float32 else 1e-10,
          atol=0, what="eps = c theta h tau / p")
    gen = torch.Generator().manual_seed(1002)
    W = torch.randn(V.n_dofs, 1, generator=gen, dtype=DT).to(dtype)
    w = torch.randn(E, generator=gen, dtype=DT).to(dtype)
    Ug = U.to(dtype).requires_grad_(True)
    J = (law.rhs(Ug) * W).sum() + (law.viscosity(Ug) * w).sum()
    ga, gu = torch.autograd.grad(J, (vel, Ug), create_graph=True)
    assert bool(torch.isfinite(ga).all()) and bool(torch.isfinite(gu).all())
    for g in (ga, gu):
        if not g.requires_grad:
            continue
        second = torch.autograd.grad((g * torch.ones_like(g)).sum(), (vel, Ug), allow_unused=True,
                                     retain_graph=True)
        for h in second:
            assert h is None or bool(torch.isfinite(h).all()), "a non-finite second derivative at zero velocity"


def _in_ramp_state(V, s0, kappa, seed):
    return ramp_state(V, s0 - 0.9 * kappa, s0 + 0.9 * kappa, seed)


def _objective(law, U, seed):
    gen = torch.Generator().manual_seed(seed)
    W = torch.randn(U.shape, generator=gen, dtype=DT)
    w = torch.randn(law.mesh.entities.n_cell, generator=gen, dtype=DT)
    return lambda: (law.viscosity(U) * w).sum() + (law.rhs(U) * W).sum()


# pins (2.1, 6.6, 6.10, 7.7, 8.3): gradients of a function of viscosity and rhs with respect to strength (also at 0
# with one sweep: the sweep acts on theta h lambda / p and the strength multiplies last, so eps and rhs are affine in
# the strength and the derivative at 0 is J(1) - J(0)), threshold, width and threshold_offset, as nn.Parameters,
# against central finite differences (fields inside the ramp)
# catches: eps-detached, strength-before-sweep, early-exit
@pytest.mark.parametrize("name", ["strength", "threshold", "width", "threshold_offset", "strength_at_zero"])
def test_parameter_gradients(name):
    V = L.space("tri", 2)
    s0, kappa = -2.0, 0.8
    U = _in_ramp_state(V, s0, kappa, 1100)
    values = {"strength": 0.7, "threshold": s0, "width": kappa}
    kwargs = dict(values)
    sweeps = 1
    if name == "threshold_offset":
        del kwargs["threshold"]
        kwargs["threshold_offset"] = -s0 - 4 * math.log10(2)
    if name == "strength_at_zero":
        kwargs["strength"] = 0.0                               # with the sweep: strength last (8.3)
    key = "strength" if name == "strength_at_zero" else name
    param = nn.Parameter(torch.tensor(float(kwargs[key]), dtype=DT))
    kwargs[key] = param
    law = advection(V, av=AV(sweeps=sweeps, **kwargs))
    J = _objective(law, U, 1101)
    (g,) = torch.autograd.grad(J(), param)
    if name == "strength_at_zero":
        with torch.no_grad():                               # eps is linear in the strength, rhs affine in eps
            param.fill_(1.0)
            j1 = J()
            param.fill_(0.0)
            j0 = J()
        close(g, j1 - j0, rtol=1e-9, what="d/d strength at strength = 0")
        assert abs(float(g)) > 1e-6
        return
    h = 1e-6
    with torch.no_grad():
        base = float(param)
        param.fill_(base + h)
        jp = float(J())
        param.fill_(base - h)
        jm = float(J())
        param.fill_(base)
    fd = (jp - jm) / (2 * h)
    assert abs(fd) > 1e-6, "the case has no sensitivity"
    assert abs(float(g) - fd) < 1e-6 * max(1.0, abs(fd)), (float(g), fd)


# pins (2.1, 6.10): gradients with respect to the points (h_K, the residual) against finite differences
# catches: eps-detached
def test_points_gradient():
    V = L.space("tri", 1)
    law = advection(V, av=AV(threshold=-2.0, width=0.8))
    U = _in_ramp_state(V, -2.0, 0.8, 1200)
    J = _objective(law, U, 1201)
    pts = law.evaluator.points.detach().clone()
    d = torch.randn(pts.shape, generator=torch.Generator().manual_seed(1202), dtype=DT)
    P = pts.clone().requires_grad_(True)
    law.update_points(P)
    (g,) = torch.autograd.grad(J(), P)
    h = 1e-6
    with torch.no_grad():
        law.update_points(pts + h * d)
        jp = float(J())
        law.update_points(pts - h * d)
        jm = float(J())
    law.update_points(pts)
    fd = (jp - jm) / (2 * h)
    assert abs(float((g * d).sum()) - fd) < 1e-6 * max(1.0, abs(fd)), (float((g * d).sum()), fd)
    eps_part = advection(V, av=AV(threshold=-2.0, width=0.8))
    P = pts.clone().requires_grad_(True)
    eps_part.update_points(P)
    (ge,) = torch.autograd.grad(eps_part.viscosity(U).sum(), P)
    assert float(ge.abs().max()) > 0, "eps does not depend on the points"


# pins (4 test 8, 6.10): the gradient of a function of the state after three SSPRK3 steps of a smooth flow with the
# shock capturing on (every cell inside the ramp) against central finite differences: initial state and strength
# catches: eps-detached
def test_gradient_through_time_steps():
    V = L.space("tri", 2)
    strength = nn.Parameter(torch.tensor(0.8, dtype=DT))
    law = advection(V, av=AV(strength=strength, threshold=-2.0, width=3.0))
    U0 = ramp_state(V, -3.5, -0.5, 1300)
    s = law.sensor(U0)
    assert bool(((s > -5.0) & (s < 1.0)).all())
    dt = 0.5 * float(law.time_step(U0))
    gen = torch.Generator().manual_seed(1301)
    W = torch.randn(U0.shape, generator=gen, dtype=DT)
    d = torch.randn(U0.shape, generator=gen, dtype=DT)

    def J(u):
        for k in range(3):
            u = G.ssprk3_shu_osher(lambda t, v: law.rhs(v, t), k * dt, u, dt)
        return (u * W).sum()
    U = U0.clone().requires_grad_(True)
    gu, gs = torch.autograd.grad(J(U), (U, strength))
    h = 1e-6
    with torch.no_grad():
        fd = (float(J(U0 + h * d)) - float(J(U0 - h * d))) / (2 * h)
        base = float(strength)
        strength.fill_(base + h)
        jp = float(J(U0))
        strength.fill_(base - h)
        jm = float(J(U0))
        strength.fill_(base)
    assert abs(float((gu * d).sum()) - fd) < 1e-6 * max(1.0, abs(fd)), (float((gu * d).sum()), fd)
    fds = (jp - jm) / (2 * h)
    assert abs(fds) > 1e-8 and abs(float(gs) - fds) < 1e-6 * max(1.0, abs(fds)), (float(gs), fds)


# ======================================================================================
# 6.6, 7.6: module state
# ======================================================================================
# pins (2.1, 6.6, 7.6): one instance serving two laws of different degrees (tables on the laws), sharing (assigning
# the strength changes both), state_dict keys (present, unchanged by calls), deepcopy and pickling (an independent
# copy), casts (casting one law casts the shared buffers; the other law converts out of place), load_state_dict with
# and without assign=True keeps the kind of each value (buffer, parameter)
# catches: load-kind
def test_module_state():
    V1, V2 = L.space("tri", 1), L.space("tri", 2)
    av = AV(strength=0.7, threshold=-2.5, width=0.8)
    law1, law2 = advection(V1, av=av), advection(V2, av=av)
    assert law1.shock_capturing is av and law2.shock_capturing is av
    U1, U2 = _in_ramp_state(V1, -2.5, 0.8, 1400), _in_ramp_state(V2, -2.5, 0.8, 1401)
    e1, e2 = law1.viscosity(U1), law2.viscosity(U2)
    assert float(e1.max()) > 0 and float(e2.max()) > 0
    keys = list(law1.state_dict().keys())
    key = [k for k, t in law1.state_dict().items() if t.data_ptr() == av.strength.data_ptr()]
    assert len(key) == 1 and key[0].startswith("shock_capturing."), keys
    law1.rhs(U1), law1.sensor(U1), law1.time_step(U1), law1.residual(U1)
    assert list(law1.state_dict().keys()) == keys
    av.strength = 0.35
    close(law1.viscosity(U1), 0.5 * e1, rtol=1e-12, what="sharing")
    close(law2.viscosity(U2), 0.5 * e2, rtol=1e-12, what="sharing")
    for clone in (copy.deepcopy(law1), pickle.loads(pickle.dumps(law1))):
        assert clone.shock_capturing is not av
        close(clone.viscosity(U1), 0.5 * e1, rtol=1e-12, what="a copy")
        clone.shock_capturing.strength = 0.1
        close(law1.viscosity(U1), 0.5 * e1, rtol=1e-12, what="the original after changing the copy")
    law1.float()
    assert av.strength.dtype == torch.float32 and any(b is av.strength for b in av.buffers())
    close(law1.viscosity(U1.float()), 0.5 * e1, rtol=1e-5, what="float32")
    close(law2.viscosity(U2), 0.5 * e2, rtol=1e-6, what="the float64 law sharing a cast instance")
    law1.double()
    av.width, av.threshold = 0.8, -2.5                       # the float32 round trip rounded them
    sd = law2.state_dict()
    key = [k for k, t in sd.items() if t.data_ptr() == av.strength.data_ptr()][0]
    sd[key] = torch.tensor(0.2, dtype=DT)
    law2.load_state_dict(sd)
    assert float(av.strength) == pytest.approx(0.2) and any(b is av.strength for b in av.buffers())
    sd[key] = torch.tensor(0.7, dtype=DT)
    law2.load_state_dict(sd, assign=True)
    assert float(av.strength) == pytest.approx(0.7) and any(b is av.strength for b in av.buffers()), \
        "load_state_dict(assign=True) changed the kind of the strength"
    close(law2.viscosity(U2), e2, rtol=1e-12)
    par = nn.Parameter(torch.tensor(0.7, dtype=DT))
    pav = AV(strength=par, threshold=-2.5, width=0.8)
    law3 = advection(V2, av=pav)
    law3.load_state_dict(law3.state_dict(), assign=True)
    assert isinstance(pav.strength, nn.Parameter) and any(q is pav.strength for q in pav.parameters())
    close(law3.viscosity(U2), e2, rtol=1e-12)
    plain = torch.tensor(-2.5, dtype=torch.float32)
    bad = advection(V2, av=AV(threshold=plain))
    with pytest.raises(ValueError):                         # a plain tensor must be in the law's precision
        bad.viscosity(U2)


# pins (7.6): buffers are created outside inference mode: an instance made (or assigned) under inference_mode serves
# autograd later; a call under inference_mode followed by autograd works
# catches: inference-buffers
def test_inference_mode():
    V = L.space("tri", 1)
    with torch.inference_mode():
        av = AV(strength=0.6, threshold=-2.5)
        av.width = 0.7
    assert not av.strength.is_inference() and not av.width.is_inference()
    law = advection(V, av=av)
    U = _in_ramp_state(V, -2.5, 0.7, 1500)
    with torch.inference_mode():
        r0 = law.rhs(U)
        e0 = law.viscosity(U)
    Ug = U.clone().requires_grad_(True)
    (g,) = torch.autograd.grad((law.rhs(Ug) ** 2).sum() + law.viscosity(Ug).sum(), Ug)
    assert bool(torch.isfinite(g).all())
    close(law.rhs(U), r0, rtol=1e-12)
    close(law.viscosity(U), e0, rtol=1e-12)


# pins (4 test 8): batched states equal a loop (sensor, viscosity, rhs; time_step the minimum over the batch)
@pytest.mark.parametrize("kind", ["euler", "advection"])
def test_batched_states_equal_a_loop(kind):
    V = L.space("tri", 2)
    if kind == "euler":
        law = euler(V, av=AV(threshold=-3.0))
        U = torch.stack([L.euler_state(V, seed=1600 + i, speed=0.5, rho=(0.5, 1.5)) for i in range(3)])
    else:
        law = advection(V, av=AV(threshold=-3.0))
        U = torch.stack([L.random_state(V, 1, seed=1610 + i) for i in range(3)])
    for call in ("sensor", "viscosity", "rhs"):
        batch = getattr(law, call)(U)
        loop = torch.stack([getattr(law, call)(U[i]) for i in range(3)])
        close(batch, loop, rtol=1e-12, atol=1e-13, what=call)
    close(law.time_step(U), torch.stack([law.time_step(U[i]) for i in range(3)]).min(), rtol=1e-12)
    close(law.viscosity(U[:2].reshape(1, 2, *U.shape[1:])), law.viscosity(U[:2])[None], rtol=1e-12)


# pins (4 test 8, 6.10): empty meshes (no cell): sensor and viscosity [..., 0], rhs zeros, time_step inf, for a scalar
# law and Euler, 2-D and 3-D
@pytest.mark.parametrize("D", [2, 3])
def test_empty_mesh(D):
    from tensormesh.space import FunctionSpace
    V = FunctionSpace(R.empty_mesh(D), "DG", 1)
    for law in (advection(V, av=AV()), euler(V, av=AV())):
        U = torch.zeros(0, law.components, dtype=DT)
        assert tuple(law.sensor(U).shape) == (0,) and tuple(law.viscosity(U).shape) == (0,)
        assert tuple(law.sensor(torch.zeros(2, 0, law.components, dtype=DT)).shape) == (2, 0)
        assert tuple(law.rhs(U).shape) == (0, law.components)
        assert math.isinf(float(law.time_step(U)))


# pins (4 test 8): CUDA equals the CPU (sensor, viscosity, rhs, time_step and a gradient); with deterministic
# algorithms requested, viscosity and its backward use no operation without a deterministic implementation (6.5)
# (scatter_reduce(amax) is not flagged on CUDA by torch 2.12, so the planted scatter_reduce sweep stays unseen)
@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("kind", ["euler", "advection"])
def test_cuda_matches_cpu(kind):
    V = L.space("tri", 2)
    if kind == "euler":
        law = euler(V, av=AV(threshold=-3.0))
        U = L.euler_state(V, seed=1700, speed=0.5, rho=(0.5, 1.5))
    else:
        law = advection(V, av=AV(threshold=-3.0))
        U = L.random_state(V, 1, seed=1701)
    ref = {call: getattr(law, call)(U) for call in ("sensor", "viscosity", "rhs", "time_step")}
    Ug = U.clone().requires_grad_(True)
    (gref,) = torch.autograd.grad(law.viscosity(Ug).sum() + law.rhs(Ug).pow(2).sum(), Ug)
    law = law.to("cuda")
    Uc = U.cuda()
    for call, value in ref.items():
        close(getattr(law, call)(Uc).cpu(), value, rtol=1e-9, atol=1e-11, what="CUDA %s" % call)
    Ug = Uc.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(law.viscosity(Ug).sum() + law.rhs(Ug).pow(2).sum(), Ug)
    close(g.cpu(), gref, rtol=1e-8, atol=1e-10, what="CUDA gradient")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        torch.use_deterministic_algorithms(True, warn_only=True)
        try:
            Ug = Uc.clone().requires_grad_(True)
            torch.autograd.grad(law.viscosity(Ug).sum(), Ug)
        finally:
            torch.use_deterministic_algorithms(False)
    flagged = [str(w.message) for w in caught if "scatter" in str(w.message)]
    assert not flagged, flagged
