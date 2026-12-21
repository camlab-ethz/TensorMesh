tensormesh.dg
=============

.. py:module:: tensormesh.dg

Discontinuous Galerkin (DG) residuals of systems of conservation laws

.. math::

    \partial_t u + \nabla\cdot F(u) = \nabla\cdot G(u, \nabla u) + S(u)

on ``"DG"`` spaces (:class:`~tensormesh.space.FunctionSpace`) over straight
or curved triangles and tetrahedra. A :class:`ConservationLaw` subclass
writes the flux, the wave speeds and the other functions of the system as
batched tensor functions; the law turns them into the semi-discrete system
``M du/dt = R(u, t)``, with numerical fluxes on the facets, viscous terms by
the second scheme of Bassi and Rebay (BR2), named boundary groups, the
block-diagonal mass matrix and its inverse, the ``L2`` projection, integrals,
errors and an estimate of a stable time step. The operations on a state are
batched over its leading dimensions. The residuals, ``rhs``, the mass matrix,
the projection, the integrals and the errors are differentiable in the
state, in the parameters of the law and in mesh points given to
:meth:`~ConservationLaw.update_points`; the time step is computed without
gradients. No global matrix is assembled: the mass matrix is applied cell by
cell, from one reference matrix scaled per cell on a mesh of order 1 and
from one matrix per cell on a curved mesh. The ready-made laws are
:class:`LinearAdvection`, :class:`CompressibleEuler` and
:class:`CompressibleNavierStokes`, and :class:`ArtificialViscosity` adds
shock capturing without limiters. The explicit Runge–Kutta schemes of
:mod:`tensormesh.ode`, such as :class:`~tensormesh.ode.SSPRK3` and
:class:`~tensormesh.ode.RK4`, advance the state in time.

.. warning::

    ``tensormesh.dg`` is **experimental**: its interface may still change
    from one release to the next. It is imported explicitly, ``import
    tensormesh.dg``, and is not part of the top-level ``tensormesh``
    namespace.


Quick start
-----------

A density wave carried by a uniform flow through a periodic square, an
exact solution of the compressible Euler equations: project the initial
state, evaluate the right-hand side, take time steps and check that mass,
momentum and energy are conserved.

.. code-block:: python

    import math

    import torch

    import tensormesh.dg
    from tensormesh.mesh import structured_box
    from tensormesh.ode import SSPRK3
    from tensormesh.space import FunctionSpace

    Euler = tensormesh.dg.CompressibleEuler

    # the unit square, periodic in x and y: every facet is an interior facet, so no boundary conditions
    mesh = structured_box((0.0, 0.0), (1.0, 1.0), cells=(16, 16))
    mesh.make_periodic([1.0, 0.0], [0.0, 1.0])
    law = Euler.from_space(FunctionSpace(mesh, "DG", 2), riemann="hllc")


    def density_wave(x, t=0.0):
        """Density wave in a uniform flow v = (1, 0.5) at constant pressure: an exact solution."""
        rho = 1.0 + 0.2 * torch.sin(2 * math.pi * (x[..., 0] + x[..., 1] - 1.5 * t))
        v = torch.tensor([1.0, 0.5], dtype=x.dtype).expand(x.shape)
        return Euler.conservative(rho, v, torch.ones_like(rho))      # (ρ, ρ v_1, ρ v_2, E), [..., 4]


    u = law.project(density_wave)                    # L2 projection, [n_dofs, 4]
    dudt = law.rhs(u, 0.0)                           # M⁻¹ R(u, t), the right-hand side of du/dt
    print(law.integral(dudt))                        # d/dt of the totals of ρ, ρv, E: zero to round-off

    stepper = SSPRK3(lambda t, u: law.rhs(u, t))
    totals = law.integral(u)
    t = 0.0
    while t < 0.2:
        dt = law.time_step(u, t, cfl=0.5)            # a 0-d tensor, without gradient
        u, t = stepper.step(t, u, dt), t + float(dt)
    print((law.integral(u) - totals).abs().max())    # about 2e-15: conserved to round-off
    print(law.error(u, lambda x: density_wave(x, t)))  # L2 error per component, about 2e-4

:meth:`~ConservationLaw.project` takes ``fn(x [E, Q, D]) → [E, Q, C]`` at
the quadrature points; the state is ``[..., n_dofs, C]``, component last,
with any leading batch dimensions. :meth:`~ConservationLaw.rhs` is
``M⁻¹ R(u, t)`` and :meth:`~ConservationLaw.residual` is ``R(u, t)``.
:meth:`~ConservationLaw.integral` integrates the DG function exactly, so
``law.integral(law.rhs(u, t))`` is the rate of change of the totals. The
numerical fluxes through the interior facets, the glued facets of a
periodic mesh included, cancel in it: it is the net numerical flux into the
domain through the boundary facets plus the integral of the source
``S(u)``. It vanishes to round-off in the example above, which is periodic
and has no source, but not in general: a source changes the totals on a
periodic mesh too. With
boundaries, give the groups and their conditions at construction, for
instance ``Euler.from_space(V, boundary={"wall": "obstacle", "far":
"outer"}, conditions={"wall": "wall", "far": far_state})`` (see `Boundary
conditions`_).


Devices, checkpoints and gradients
----------------------------------

A law is a :class:`torch.nn.Module`. How an input is given decides whether
it moves with the law, whether the ``state_dict`` saves it and whether it
receives gradients. The constants of the ready-made laws are ``velocity``,
``inflow`` and ``diffusion`` of :class:`LinearAdvection`, ``gamma`` of
:class:`CompressibleEuler`, ``gamma``, ``mu``, ``prandtl`` and
``gas_constant`` of :class:`CompressibleNavierStokes`, the constant exterior
states of the boundary groups and the wall velocity and temperature of
:meth:`CompressibleNavierStokes.wall`; how each is stored depends on how it
is given (the third to the fifth row):

.. list-table::
    :header-rows: 1
    :widths: 31 23 23 23

    * - Input
      - Moves with ``law.to(...)`` and casts
      - Saved by ``law.state_dict()``
      - Carries gradients
    * - The state ``u``
      - No: an argument of every call, on the law's device in its precision
        (:class:`ValueError` otherwise)
      - No
      - Yes: the residuals, ``rhs``, ``mass``, ``integral`` and ``error``
        are differentiable in it; :meth:`~ConservationLaw.time_step` returns
        a step without gradient
    * - The mesh points
      - Yes: all evaluators of the law hold one points tensor. At
        construction it is ``mesh.points`` itself (a copy if that is not
        contiguous), after a move or cast that changes them a converted
        copy, after :meth:`~ConservationLaw.update_points` the tensor given.
        The law never writes into it: a load copies into a clone, so
        ``mesh.points`` keeps its values, but an in-place change of
        ``mesh.points`` reaches a law that still shares it
      - Yes, under ``evaluator.points`` and the points of the traces
      - Yes, for points that require grad given to
        :meth:`~ConservationLaw.update_points`
    * - A constant given as a number, a sequence or a NumPy array; the
        numbers ``strength`` and ``width`` of :class:`ArtificialViscosity`,
        and ``threshold`` and ``threshold_offset`` when given
      - Yes: a buffer in the law's precision on its device, cast with the
        law (the numbers of :class:`ArtificialViscosity` start as ``float64``
        CPU buffers and are converted when the law reads them)
      - Yes
      - No
    * - A constant given as a :class:`torch.nn.Parameter`
      - Yes
      - Yes, as a parameter
      - Yes, when it requires grad and enters the computation
    * - A constant given as any other tensor
      - No: kept as it is. A ready-made law checks it when it is set
        (:class:`ValueError` for another precision or device), not after a
        later move or cast, so move or cast it yourself;
        :class:`ArtificialViscosity` checks its tensors whenever a law reads
        them (:class:`ValueError`)
      - No
      - Yes, when it requires grad
    * - A callable: a velocity field, an inflow or exterior state ``(x, t)``,
        a wall velocity or temperature
      - No
      - No
      - Through the tensors it uses, ``x`` and ``t``
    * - The sensor of :class:`ArtificialViscosity`, an
        :class:`~torch.nn.Module`
      - Yes, a submodule of the :class:`ArtificialViscosity`
      - Yes, its parameters and buffers (under ``shock_capturing._sensor``)
      - Yes, its parameters, and through the state ``g(u)``
    * - The sensor of :class:`ArtificialViscosity`, another callable, a
        component index or a name; ``sweeps``
      - No: configuration
      - No
      - A callable ``g(u)``: through the state and the tensors it uses
    * - The time ``t``
      - No: converted to a 0-d tensor in the law's precision on its device
        at every call
      - No
      - Yes, for a tensor that requires grad, wherever the law's functions
        use it
    * - The boundary groups
      - Their traces move with the law
      - Described in the entry ``_extra_state``: for every group its name,
        the kind of its condition, the number of its facets, a SHA-256
        digest of their corner point ids and the keys of its constants
      - No

Index tensors (the DOF maps and facet tables) move with the law but are not
saved; cached geometry (the mass factors and :attr:`~ConservationLaw.h`) is
dropped by a move, a cast, new points and a load, and recomputed when
needed. :meth:`~ConservationLaw.type` casts like ``law.to(dtype)``: index
tensors stay integers and the geometry stays real.

A checkpoint does not rebuild a law. Build the law that loads it with the
same space and boundary groups (names, kinds of condition and facets; in
any order for the ready-made laws, in the same order for a subclass that
adds state of its own), the same callables and plain tensors, and shock
capturing with the same sensor and ``sweeps``; ``load_state_dict`` then
restores the buffers and parameters, the constants of a boundary group by
the name of the group (:class:`RuntimeError` for groups that do not
match), and keeps the kind of every constant: a buffer stays a buffer, a
parameter a parameter.


Conservation laws
-----------------

.. autoclass:: tensormesh.dg.ConservationLaw
    :members:
    :special-members: __post_init__
    :exclude-members: numerical_flux, boundary_state, boundary_flux, viscous_boundary_state, boundary_viscous_flux,
        time_step, extra_repr, components, viscous_penalty, has_viscous, n_dofs, degree, mesh, boundary, h,
        convective_time_step, convective_residual, diffusive_residual, convective_rhs, diffusive_rhs

.. autoclass:: tensormesh.dg.LinearAdvection
    :show-inheritance:
    :exclude-members: __init__, components, flux, max_speed, cell_speed, boundary_state, viscous_flux, diffusivity


Euler and Navier–Stokes equations
---------------------------------

.. autoclass:: tensormesh.dg.CompressibleEuler
    :show-inheritance:
    :exclude-members: __init__, flux, max_speed, cell_speed, boundary_state, numerical_flux

.. autoclass:: tensormesh.dg.CompressibleNavierStokes
    :show-inheritance:
    :exclude-members: __init__, boundary_state, viscous_boundary_state, viscous_flux, diffusivity


Numerical fluxes
----------------

The flux through a facet is :meth:`ConservationLaw.numerical_flux`, by
default Rusanov (local Lax–Friedrichs) from ``flux`` and ``max_speed``;
override it for another approximate Riemann solver.
:class:`CompressibleEuler` and :class:`CompressibleNavierStokes` choose
between Rusanov and HLLC with ``riemann=``. The viscous fluxes are
discretised by BR2 with the penalty :attr:`ConservationLaw.viscous_penalty`
(default ``D + 2``).

.. automethod:: tensormesh.dg.ConservationLaw.numerical_flux


Boundary conditions
-------------------

The boundary facets are split into named groups, ``boundary=`` of
:meth:`ConservationLaw.from_space`: a mapping of names to facet selectors
(a side-set name, a boolean facet mask, facet ids, or ``None`` for every
boundary facet). Every boundary facet must be in exactly one group
(:class:`ValueError` otherwise), so ``None`` serves a group that takes the
whole boundary alone; an empty selection gives a group without facets, also
on a mesh without boundary. The default, ``boundary=None``, is one group
``"boundary"`` with every boundary facet, and no group on a mesh without
boundary facets, such as a fully periodic one
(:meth:`tensormesh.Mesh.make_periodic`).

:class:`CompressibleEuler` and :class:`CompressibleNavierStokes` take one
condition per group in ``conditions=``: for :class:`CompressibleEuler`
``"wall"`` (a slip wall), a constant exterior state ``[C]`` or a callable
``(x, t) → [..., C]``; for :class:`CompressibleNavierStokes` a no-slip wall
:meth:`CompressibleNavierStokes.wall`, adiabatic or isothermal and possibly
moving, or an exterior state. :class:`LinearAdvection` has no
``conditions=``: its one exterior state ``inflow=`` (zero by default) serves
every group. It enters the upwind flux where the flow comes in
(``a · n < 0``) and, with a ``diffusion``, is the Dirichlet value on the
whole boundary; ``LinearAdvection.from_space(V, [1.0, 0.0], inflow=0.0)``.
A subclass of :class:`ConservationLaw` writes the conditions itself, by the
name of the group:

.. automethod:: tensormesh.dg.ConservationLaw.boundary_state

.. automethod:: tensormesh.dg.ConservationLaw.boundary_flux

.. automethod:: tensormesh.dg.ConservationLaw.viscous_boundary_state

.. automethod:: tensormesh.dg.ConservationLaw.boundary_viscous_flux


Artificial viscosity
--------------------

.. autoclass:: tensormesh.dg.ArtificialViscosity
    :members:
    :exclude-members: extra_repr, sensor, default_threshold_offset


Time step
---------

:meth:`ConservationLaw.time_step` estimates a stable explicit step by a CFL
condition: from the wave speeds and, for a law with viscous terms, from the
diffusivities, artificial viscosity included. It is computed without
gradients, and it does not see the source: a stiff source (a fast reaction)
needs a smaller step than it gives, and a law without wave speed and
diffusion gets ``inf``. Choose ``cfl`` for the integrator and limit the step
yourself for a source and to end at a final time. Use it with an explicit
scheme of :mod:`tensormesh.ode`, as in the quick start:
``SSPRK3(lambda t, u: law.rhs(u, t)).step(t, u, law.time_step(u, t))``.
For an implicit treatment of the viscous terms,
:meth:`ConservationLaw.convective_time_step` is the convective bound alone
(see `Implicit-explicit time stepping`_); :meth:`ConservationLaw.time_step`
does not change with it.

.. automethod:: tensormesh.dg.ConservationLaw.time_step

.. automethod:: tensormesh.dg.ConservationLaw.convective_time_step


Implicit-explicit time stepping
-------------------------------

With BR2 diffusion the explicit step shrinks like ``h²`` and faster with
the degree. An implicit-explicit scheme of :mod:`tensormesh.ode`
(:class:`~tensormesh.ode.ARS232`, :class:`~tensormesh.ode.ARK324L2SA`,
:class:`~tensormesh.ode.ARS222`) treats the diffusive terms implicitly and
steps at the convective bound :meth:`ConservationLaw.convective_time_step`.
The residual splits into :meth:`ConservationLaw.convective_residual` (the
convective terms and the source) and
:meth:`ConservationLaw.diffusive_residual` (the BR2 terms, the artificial
viscosity of shock capturing included), which sum to
:meth:`ConservationLaw.residual` to round-off;
:meth:`ConservationLaw.convective_rhs` and
:meth:`ConservationLaw.diffusive_rhs` apply the inverse mass matrix.
:class:`ImplicitDiffusion` is the implicit part with its stage solve for a
law whose diffusive terms are affine in the state (:class:`LinearAdvection`
with a ``diffusion``): it assembles the operator once and factorises it
once per step size, and its solves conserve the integral of the solution
on periodic meshes to round-off. Nonlinear diffusion (the viscous terms of
:class:`CompressibleNavierStokes`, the artificial viscosity) is not
implemented: it needs a Newton iteration per stage (see the notes of
:class:`ImplicitDiffusion`).

.. code-block:: python

    diffusion = tensormesh.dg.ImplicitDiffusion(law)    # M and the BR2 operator, once
    stepper = ARS232(lambda t, u: law.convective_rhs(u, t), diffusion)
    dt = law.convective_time_step(u, t, cfl=0.5)         # not the diffusive bound of law.time_step
    u = stepper.step(t, u, float(dt))                    # one factorisation for every step of this size

The step must stay within the stability limit of the explicit part, given
in the notes of each scheme: ``cfl = 0.5`` is within those of
:class:`~tensormesh.ode.ARS232` and :class:`~tensormesh.ode.ARK324L2SA`;
:class:`~tensormesh.ode.ARS222` needs less than 0.6 at ``p = 3`` and 0.14
at ``p = 4`` where the convection dominates, and
:class:`~tensormesh.ode.ARS232` about 1.5 at most also where the diffusion
dominates. For steps above about ``cfl = 1.5`` where the diffusion
dominates, use :class:`~tensormesh.ode.ARK324L2SA`, or
:class:`~tensormesh.ode.ARS222` when second order with two solves suffices
and the convection is weak.

:class:`AdmissibilityCheck` and :class:`PositivityLimiter` work as stage
hooks of these schemes: they see every stage value after its solve, before
any right-hand side is evaluated at it, and the new state. The positivity
argument of the limiter does not carry over. It holds for
:class:`~tensormesh.ode.SSPRK3`, a convex combination of forward Euler
steps that each keep the cell means admissible under
:meth:`PositivityLimiter.time_step`; none of the explicit parts here is a
convex combination of forward Euler steps (each has a negative
coefficient), and the solve of an implicit stage is not shown to keep cell
means admissible. The limiter still makes every stage value whose cell
means are admissible positive at the points the residual evaluates, and
raises :class:`InadmissibleStateError` for one whose cell mean is not; no
step size is known under which that cannot happen.

.. automethod:: tensormesh.dg.ConservationLaw.convective_residual

.. automethod:: tensormesh.dg.ConservationLaw.diffusive_residual

.. automethod:: tensormesh.dg.ConservationLaw.convective_rhs

.. automethod:: tensormesh.dg.ConservationLaw.diffusive_rhs

.. autoclass:: tensormesh.dg.ImplicitDiffusion
    :members: solve, matrix, jacobian, mass_matrix
    :special-members: __call__


Distorted curved cells
----------------------

On curved cells the BR2 viscous terms lose the symmetry and the
definiteness they have on straight cells, and the step of
:meth:`ConservationLaw.time_step` can be unstable on strongly distorted
cells. :attr:`ConservationLaw.scaled_jacobian` measures the distortion of
every cell, ``min det J / max det J`` (1 on a straight cell, not positive
on a folded or collapsed one), and a law with viscous terms on a curved
mesh warns once when a cell is below
:attr:`ConservationLaw.distortion_warning` (0.3) or its value is not
finite, when it is built and after :meth:`ConservationLaw.update_points`.
No penalty independent of the geometry is known to keep the viscous terms
stable there; a larger ``viscous_penalty`` can, with a much shorter stable
step (measured in the notes on the liftings of :class:`ConservationLaw`).
An implicit treatment (:class:`ImplicitDiffusion`) is no cure where the
operator itself has an eigenvalue with a positive real part: small steps
follow the growth of the semi-discrete system, steps near the inverse of
that eigenvalue amplify it further, and large steps damp it, which hides
the instability rather than removing it.


Admissibility
-------------

A law declares the quantities that must stay positive,
:meth:`ConservationLaw.admissibility` (the density and the pressure of
:class:`CompressibleEuler` and :class:`CompressibleNavierStokes`).
:meth:`ConservationLaw.check_admissible` evaluates them at every point the
residual evaluates (the cell quadrature points, both sides of every facet
and the exterior states) and raises :class:`InadmissibleStateError` with an
:class:`AdmissibilityReport` of the worst point.
:meth:`ConservationLaw.time_step` of such a law checks its state first
(``check=False`` turns this off), and :class:`AdmissibilityCheck` checks
every stage value of a time step as the stage hook of an integrator of
:mod:`tensormesh.ode` (``stage_hook=``, :class:`tensormesh.ode.Stage`).

.. autoclass:: tensormesh.dg.AdmissibilityCheck
    :members: reset
    :special-members: __call__

.. autoclass:: tensormesh.dg.AdmissibilityReport
    :members:
    :exclude-members: quantity, value, where, index, cell, side, group, point, x, batch, time, stage, minima

.. autoexception:: tensormesh.dg.InadmissibleStateError
    :members:


Positivity limiter
------------------

:class:`PositivityLimiter` is the limiter of Zhang, Xia and Shu
(*Maximum-principle-satisfying and positivity-preserving high order
discontinuous Galerkin schemes for conservation laws on triangular meshes*,
J. Sci. Comput. 50 (2012) 29–62) for :class:`CompressibleEuler` on
triangles, as the stage hook of an integrator of :mod:`tensormesh.ode`. On
every cell it scales the polynomial towards its mean, which it keeps, until
the density and the pressure are positive at every point the residual
evaluates. :meth:`PositivityLimiter.time_step` is the time step under which
:class:`~tensormesh.ode.SSPRK3` with the Rusanov flux keeps every cell mean
admissible on straight triangles; a stage value whose cell mean is not
admissible raises :class:`InadmissibleStateError`, and the caller repeats
the step with a smaller one.

.. code-block:: python

    limiter = tensormesh.dg.PositivityLimiter(law)
    stepper = SSPRK3(lambda t, u: law.rhs(u, t), stage_hook=limiter)
    u = limiter(0.0, law.project(initial_state))         # a limited initial state
    dt = min(law.time_step(u, t), limiter.time_step(u, t))
    u = stepper.step(t, u, dt)                            # every stage value limited

.. autoclass:: tensormesh.dg.PositivityLimiter
    :members:
    :special-members: __call__
    :exclude-members: limited_cells
