r"""Discontinuous Galerkin residuals of conservation laws (experimental).

:class:`ConservationLaw` turns a system ``∂_t u + ∇·F(u) = ∇·G(u, ∇u) +
S(u)``, written as plain batched tensor functions, into its DG spatial
residual on a ``"DG"`` :class:`~tensormesh.space.FunctionSpace` over
triangles or tetrahedra, straight or curved, with interior numerical fluxes,
viscous fluxes by the second scheme of Bassi and Rebay (BR2), boundary
groups with exterior states or boundary fluxes, the block-diagonal mass
matrix and its inverse, ``L2`` projection, integrals, errors and a time-step
estimate. Everything is batched over leading dimensions of the state and
differentiable in the state, in the parameters of the fluxes and in the mesh
points, so the residual can serve as the loss of a physics-informed model
without any matrix. Ready-made: :class:`LinearAdvection` (with optional
diffusion), :class:`CompressibleEuler` (Rusanov and HLLC fluxes, walls and
exterior states) and :class:`CompressibleNavierStokes` (no-slip adiabatic
and isothermal walls, exterior states). Shock capturing without limiters:
:class:`ArtificialViscosity`, a cell-wise artificial viscosity switched on by
a modal smoothness sensor, for any law of degree ``p >= 1``
(``shock_capturing=`` of :meth:`ConservationLaw.from_space`). Admissible
states: :meth:`ConservationLaw.check_admissible` checks the quantities a law
declares positive (:meth:`ConservationLaw.admissibility`; the density and
the pressure of the compressible laws) at every point the residual
evaluates, and raises :class:`InadmissibleStateError` with an
:class:`AdmissibilityReport` of the worst point; :meth:`ConservationLaw.time_step`
of such a law checks its state first, and :class:`AdmissibilityCheck` checks
every stage value of a time step as the stage hook of an integrator.
:class:`PositivityLimiter` (the scaling limiter of Zhang, Xia and Shu, on
triangles) keeps the density and the pressure of the Euler equations
positive at these points as a stage hook, and rejects a stage value whose
cell mean is not admissible. Time stepping: :class:`tensormesh.ode.SSPRK3`
or :class:`tensormesh.ode.RK4`, or an implicit-explicit scheme
(:class:`tensormesh.ode.ARS232`, :class:`tensormesh.ode.ARK324L2SA`,
:class:`tensormesh.ode.ARS222`) with the convective terms explicit
(:meth:`ConservationLaw.convective_rhs`, step
:meth:`ConservationLaw.convective_time_step`) and the diffusive terms of a
linear law implicit (:class:`ImplicitDiffusion`).

.. code-block:: python

    import torch
    import tensormesh.dg
    from tensormesh.space import FunctionSpace
    from tensormesh.ode import SSPRK3

    V = FunctionSpace(mesh, "DG", 2)
    law = tensormesh.dg.LinearAdvection.from_space(V, velocity=[1.0, 0.0], diffusion=1e-3)
    u = law.project(lambda x: torch.exp(-20 * ((x - 0.5) ** 2).sum(-1)))   # [n_dofs, 1]
    stepper = SSPRK3(lambda t, u: law.rhs(u, t))
    t = 0.0
    for _ in range(100):
        dt = law.time_step(u, t)
        u, t = stepper.step(t, u, dt), t + float(dt)

    # a compressible law: check every stage value (InadmissibleStateError where one fails)
    gas = tensormesh.dg.CompressibleEuler.from_space(V, riemann="hllc", conditions={"boundary": "wall"})
    stepper = SSPRK3(lambda t, u: gas.rhs(u, t), stage_hook=tensormesh.dg.AdmissibilityCheck(gas))

The subpackage is imported explicitly (``import tensormesh.dg``); it is not
part of the top-level namespace.

**Experimental:** the interface may still change.
"""
from .shock import ArtificialViscosity
from .admissibility import AdmissibilityCheck, AdmissibilityReport, InadmissibleStateError
from .law import ConservationLaw
from .advection import LinearAdvection
from .euler import CompressibleEuler
from .navier_stokes import CompressibleNavierStokes
from .positivity import PositivityLimiter
from .imex import ImplicitDiffusion

__all__ = ["ConservationLaw", "LinearAdvection", "CompressibleEuler", "CompressibleNavierStokes",
           "ArtificialViscosity", "AdmissibilityCheck", "AdmissibilityReport", "InadmissibleStateError",
           "PositivityLimiter", "ImplicitDiffusion"]
