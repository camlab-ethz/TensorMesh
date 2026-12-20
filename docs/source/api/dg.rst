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
errors and a stable time step. Everything is batched over leading dimensions
of the state and differentiable in the state, in the parameters of the law
and in the mesh points; no matrix is assembled. The ready-made laws are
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
``law.integral(law.rhs(u, t))`` is the rate of change of the totals: it
vanishes on a periodic mesh and otherwise equals the net flux into the
domain through the boundary plus the integral of the source. With
boundaries, give the
groups and their conditions at construction, for instance
``Euler.from_space(V, boundary={"wall": "obstacle", "far": "outer"},
conditions={"wall": "wall", "far": far_state})`` (see
`Boundary conditions`_).


Devices, checkpoints and gradients
----------------------------------

A law is a :class:`torch.nn.Module`. How an input is given decides whether
it moves with the law, whether the ``state_dict`` saves it and whether it
receives gradients; the constants of the ready-made laws follow the rule of
the third to the fifth row:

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
      - The law's own copy, shared by all its evaluators; ``mesh.points`` is
        never modified
      - Yes, under ``evaluator.points`` and the points of the traces
      - Yes, for points that require grad given to
        :meth:`~ConservationLaw.update_points`
    * - A constant given as a number, a sequence or a NumPy array:
        ``gamma``, ``mu``, ``velocity``, ``diffusion``, the constant
        exterior states and wall data of the boundary groups, the numbers
        of :class:`ArtificialViscosity`
      - Yes: a buffer, cast with the law
      - Yes
      - No
    * - A constant given as a :class:`torch.nn.Parameter`
      - Yes
      - Yes, as a parameter
      - Yes
    * - A constant given as any other tensor
      - No: used as it is, so it must be in the law's precision on its
        device (:class:`ValueError` otherwise)
      - No
      - Yes, when it requires grad
    * - A callable: a velocity field, an inflow or exterior state ``(x, t)``,
        a wall velocity, a sensor
      - No
      - No
      - Through the tensors it uses, ``x`` and ``t``
    * - The time ``t``
      - No: converted to a 0-d tensor in the law's precision on its device
        at every call
      - No
      - Yes, for a tensor that requires grad, wherever the law's functions
        use it
    * - The boundary groups
      - Their traces move with the law
      - Described (names, kinds of condition, facets) in the entry
        ``_extra_state``; ``load_state_dict`` restores the constants of a
        group by its name
      - No

Index tensors (the DOF maps and facet tables) move with the law but are not
saved; cached geometry (the mass factors and :attr:`~ConservationLaw.h`) is
dropped by a move, a cast, new points and a load, and recomputed when
needed. ``load_state_dict`` keeps the kind of every constant: a buffer stays
a buffer, a parameter a parameter.


Conservation laws
-----------------

.. autoclass:: tensormesh.dg.ConservationLaw
    :members:
    :special-members: __post_init__
    :exclude-members: numerical_flux, boundary_state, boundary_flux, viscous_boundary_state, boundary_viscous_flux,
        time_step, type, extra_repr, components, viscous_penalty, has_viscous, n_dofs, degree, mesh, boundary, h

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
(a side-set name, a boolean facet mask, facet ids, or ``None`` for the
facets no other group takes). The default is one group ``"boundary"`` with
every boundary facet, and a mesh without boundary facets, such as a fully
periodic one (:meth:`tensormesh.Mesh.make_periodic`), has no group.

The ready-made laws take one condition per group in ``conditions=``:
``"wall"`` (a slip wall), a constant exterior state ``[C]`` or a callable
``(x, t) → [..., C]`` for :class:`CompressibleEuler`; a no-slip wall
:meth:`CompressibleNavierStokes.wall`, adiabatic or isothermal and possibly
moving, or an exterior state for :class:`CompressibleNavierStokes`; and the
exterior state ``inflow`` for :class:`LinearAdvection`. A subclass of
:class:`ConservationLaw` writes the conditions itself, by the name of the
group:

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

:meth:`ConservationLaw.time_step` gives a stable explicit step from the wave
speeds and, for a law with viscous terms, from the diffusivities. Use it
with an explicit scheme of :mod:`tensormesh.ode`, as in the quick start:
``SSPRK3(lambda t, u: law.rhs(u, t)).step(t, u, law.time_step(u, t))``.

.. automethod:: tensormesh.dg.ConservationLaw.time_step
