r"""Discontinuous Galerkin residuals of conservation laws (experimental).

:class:`ConservationLaw` turns a system ``∂_t u + ∇·F(u) = S(u)``, written as
plain batched tensor functions, into its DG spatial residual on a ``"DG"``
:class:`~tensormesh.space.FunctionSpace` over triangles or tetrahedra,
straight or curved, with interior numerical fluxes, boundary groups with
exterior states or boundary fluxes, the block-diagonal mass matrix and its
inverse, ``L2`` projection, integrals, errors and a time-step estimate.
Everything is batched over leading dimensions of the state and
differentiable in the state, in the parameters of the fluxes and in the mesh
points, so the residual can serve as the loss of a physics-informed model
without any matrix. Ready-made: :class:`LinearAdvection` and
:class:`CompressibleEuler` (Rusanov and HLLC fluxes, walls and exterior
states). Time stepping: :class:`tensormesh.ode.SSPRK3` or
:class:`tensormesh.ode.RK4`.

.. code-block:: python

    import torch
    import tensormesh.dg
    from tensormesh.space import FunctionSpace
    from tensormesh.ode import SSPRK3

    V = FunctionSpace(mesh, "DG", 2)
    law = tensormesh.dg.LinearAdvection.from_space(V, velocity=[1.0, 0.0])
    u = law.project(lambda x: torch.exp(-20 * ((x - 0.5) ** 2).sum(-1)))   # [n_dofs, 1]
    stepper = SSPRK3(lambda t, u: law.rhs(u, t))
    t = 0.0
    for _ in range(100):
        dt = law.time_step(u, t, cfl=0.3)
        u, t = stepper.step(t, u, dt), t + float(dt)

The subpackage is imported explicitly (``import tensormesh.dg``); it is not
part of the top-level namespace.

**Experimental:** not part of the API reference yet; the interface may still
change.
"""
from .law import ConservationLaw
from .advection import LinearAdvection
from .euler import CompressibleEuler

__all__ = ["ConservationLaw", "LinearAdvection", "CompressibleEuler"]
