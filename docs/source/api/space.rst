tensormesh.space
================

.. py:module:: tensormesh.space

Function spaces beyond nodal Lagrange on triangle and tetrahedron meshes:
discontinuous Galerkin (``"DG"``), Nédélec elements of the first kind
(``"N1curl"``) and Raviart–Thomas elements (``"RT"``), besides
``"Lagrange"``. A :class:`FunctionSpace` numbers the degrees of freedom of a
family from :attr:`tensormesh.Mesh.entities`, the evaluators turn DOF vectors
into values and derivatives at quadrature points, :class:`SpaceAssembler`
and :class:`SpaceFacetAssembler` assemble bilinear forms into a
:class:`~tensormesh.sparse.SparseMatrix` and linear forms into a vector over
any combination of spaces on one mesh, and ready-made forms and wave ports
cover time-harmonic electromagnetics. The subpackage is experimental: its
interface may still change.


Function spaces and evaluation
------------------------------

.. autoclass:: tensormesh.space.FunctionSpace
    :members:

.. autoclass:: tensormesh.space.SpaceEvaluator
    :members:
    :inherited-members: Module
    :exclude-members: x, JxW, extra_repr

.. autoclass:: tensormesh.space.TraceEvaluator
    :members:
    :inherited-members: Module
    :exclude-members: x, FxW, normal, orientation, n_quadrature, extra_repr


Element families
----------------

The shipped families are ``"Lagrange"``, ``"DG"``, ``"N1curl"`` and
``"RT"``; other families plug in through the protocol of
:class:`ElementFamily` and :func:`register_family`.

.. autoclass:: tensormesh.space.ElementFamily
    :members:
    :exclude-members: name, frame, mapping, value_shape, derivative, supports, dofs_per_entity, tabulate, dual

.. autofunction:: tensormesh.space.register_family

.. autofunction:: tensormesh.space.get_family


Assembly
--------

.. autoclass:: tensormesh.space.SpaceAssembler
    :members:
    :inherited-members: Module
    :special-members: __init__, __call__, __post_init__
    :exclude-members: fields, complex_basis, always_probe, n_quadrature, x, JxW, dtype, device, layout, mesh, type,
        extra_repr

.. autoclass:: tensormesh.space.SpaceFacetAssembler
    :members:
    :inherited-members: Module
    :special-members: __init__, __call__, __post_init__
    :exclude-members: fields, complex_basis, always_probe, facets, x, FxW, normal, n_quadrature, dtype, device, layout,
        mesh, type, extra_repr

.. autoclass:: tensormesh.space.SpaceField
    :members:

.. autoclass:: tensormesh.space.SpaceLayout
    :members:


Discrete derivatives
--------------------

The sparse matrices of the derivatives of the discrete de Rham complex:
``"Lagrange"`` ``k`` → (grad) ``"N1curl"`` ``k`` → (curl) ``"RT"`` ``k`` →
(div) ``"DG"`` ``k - 1`` in 3-D; in 2-D ``"Lagrange"`` → (grad)
``"N1curl"`` → (scalar curl) ``"DG"`` and ``"Lagrange"`` → (rot) ``"RT"`` →
(div) ``"DG"``. Column ``j`` holds the DOFs, in the target space, of the
derivative of basis function ``j`` of the source space, so the matrices
reproduce the derivatives of discrete functions exactly, their products
vanish to round-off and, with ``essential``, their restrictions to the DOFs
off a boundary form the complex with essential conditions. The gradient,
the 3-D curl and the rot do not depend on the geometry; the scalar curl and
the divergence need affine cells.

.. automodule:: tensormesh.space.derham
    :no-members:

.. currentmodule:: tensormesh.space

.. autofunction:: tensormesh.space.discrete_derivative

.. autofunction:: tensormesh.space.discrete_gradient

.. autofunction:: tensormesh.space.discrete_curl

.. autofunction:: tensormesh.space.discrete_rot

.. autofunction:: tensormesh.space.discrete_divergence

.. autofunction:: tensormesh.space.nodal_interpolation


Auxiliary-space preconditioners
-------------------------------

Preconditioners for conjugate gradients on the matrices of
``(α curl u, curl v) + (β u, v)`` on ``"N1curl"`` (:class:`~tensormesh.space.AMS`)
and ``(α div u, div v) + (β u, v)`` on ``"RT"`` (:class:`~tensormesh.space.ADS`),
built from the discrete gradient or curl and the interpolation of vector
``"Lagrange"`` fields (Hiptmair and Xu, 2007; Kolev and Vassilevski, 2009,
2012). The auxiliary problems are solved by algebraic multigrid, a sparse
factorization or a callable.

.. automodule:: tensormesh.space.auxiliary
    :no-members:

.. currentmodule:: tensormesh.space

.. autoclass:: tensormesh.space.AMS
    :members: solve, free, freed
    :inherited-members:

.. autoclass:: tensormesh.space.ADS
    :members: solve, free, freed
    :inherited-members:

.. autofunction:: tensormesh.space.auxiliary.amg_solver

.. autofunction:: tensormesh.space.auxiliary.amgx_solver

.. autodata:: tensormesh.space.auxiliary.AMGX_CONFIG
   :no-value:

.. autofunction:: tensormesh.space.auxiliary.direct_solver


Electromagnetic forms
---------------------

Volume and boundary forms of time-harmonic electromagnetics on ``"N1curl"``
spaces, with the time convention ``e^{+iωt}``. Each declares the field
``SpaceField(trial="E", test="F")``, and its static integrand also serves as
``func=`` of any assembler that declares a field with these names.

.. autoclass:: tensormesh.space.CurlCurl
    :members:
    :show-inheritance:

.. autoclass:: tensormesh.space.VectorMass
    :members:
    :show-inheritance:

.. autoclass:: tensormesh.space.TimeHarmonicMaxwell
    :members:
    :show-inheritance:

.. autoclass:: tensormesh.space.TangentialMass
    :members:
    :show-inheritance:

.. autoclass:: tensormesh.space.FacetLoad
    :members:
    :show-inheritance:

.. autofunction:: tensormesh.space.tangential


Wave ports
----------

:class:`WavePort` drives a port with one mode, absorbs that mode and reads
out its amplitude; :class:`MultiModeWavePort` terminates several modes, each
with its own admittance, and :class:`PortSystem` solves the bordered system
of such ports for the S-parameters of all their modes.
:func:`rectangular_te` and :func:`rectangular_modes` give the modes of a
rectangular cross-section; :func:`port_modes` computes the modes of any
cross-section (dielectric loads, losses, interior conductors) in the port's
own discrete trace space, as :class:`PortModes` for
:class:`MultiModeWavePort`.

.. autoclass:: tensormesh.space.WavePort
    :members:
    :inherited-members:
    :exclude-members: vector, norm, profile_norm, dirichlet, field, n_dofs

.. autofunction:: tensormesh.space.rectangular_te

.. autoclass:: tensormesh.space.MultiModeWavePort
    :members:
    :inherited-members:
    :exclude-members: columns, gram, profile_norms, modes, n_modes

.. autoclass:: tensormesh.space.PortMode
    :members:
    :exclude-members: kind, index, kc, profile, norm_hint

.. autofunction:: tensormesh.space.rectangular_modes

.. autofunction:: tensormesh.space.port_modes

.. autoclass:: tensormesh.space.PortModes
    :members:
    :exclude-members: k0, n_modes, n_requested, degree, quadrature_order, facets, dirichlet, beta, gamma, propagating,
        kinds, clusters, norms, aligned, biorthogonality, vectors, functionals, free_dofs, mesh2d, space_t, space_z,
        e_t, e_z, frame, dtype, device, n_dofs

.. autoclass:: tensormesh.space.PortSystem
    :members:
    :exclude-members: ports, n_dofs, n_border, border, shape, mode_slices, volume_indices
