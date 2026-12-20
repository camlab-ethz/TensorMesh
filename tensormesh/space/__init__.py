r"""Function spaces beyond nodal Lagrange: DG, Nédélec, Raviart–Thomas (experimental).

The layer below these families: :class:`FunctionSpace` (DOF numbering from
:attr:`tensormesh.Mesh.entities`, orientation through sorted reference
frames, float64 reference tables, interpolation), :class:`SpaceEvaluator`
(DOF vector → values and derivatives at the cell quadrature points, batched,
real or complex, differentiable), :class:`TraceEvaluator` (the same on both
sides of a set of facets, at matching points, with the facet weights and
normals) and the family protocol (:class:`ElementFamily`,
:func:`register_family`, :func:`get_family`). On top of it,
:class:`SpaceAssembler` assembles bilinear forms into a
:class:`~tensormesh.sparse.SparseMatrix` and linear forms into a vector over
any combination of spaces on one mesh, with the fields declared by
:class:`SpaceField` and numbered by :class:`SpaceLayout`, and
:class:`SpaceFacetAssembler` does the same over boundary facets (absorbing,
impedance and port conditions, pressure data, Robin and Nitsche terms), with
the traces of the fields from the cell behind each facet and the outward
normal, on its own pattern or on that of a volume matrix (``like=K``) so that
the two add. :func:`discrete_derivative` (with :func:`discrete_gradient`,
:func:`discrete_curl`, :func:`discrete_rot` and :func:`discrete_divergence`)
returns the sparse matrices of the derivatives of the discrete de Rham
complex, ``"Lagrange"`` → ``"N1curl"`` → ``"RT"`` → ``"DG"`` in 3-D and its
two 2-D variants, also restricted to the DOFs off a boundary with essential
conditions (:mod:`tensormesh.space.derham`), and :func:`nodal_interpolation`
the interpolation of vector ``"Lagrange"`` fields into ``"N1curl"`` and
``"RT"``. With these maps :class:`AMS` and :class:`ADS` precondition
conjugate gradients on the matrices of ``(α curl u, curl v) + (β u, v)`` and
``(α div u, div v) + (β u, v)`` (:mod:`tensormesh.space.auxiliary`).

The shipped families are ``"Lagrange"``, ``"DG"``, ``"N1curl"`` (Nédélec
elements of the first kind) and ``"RT"`` (Raviart–Thomas elements); the
last two exist for degrees 1 to 4 on triangles and tetrahedra, degree 1
being the lowest order. The default quadrature orders follow the degree
``k``: ``max(2, 2 k)`` for :meth:`FunctionSpace.evaluator` and
:meth:`FunctionSpace.trace`, ``max(1, 2 · max degree)`` for the assemblers
and :class:`WavePort`, exact for constant-coefficient mass and stiffness
products on straight cells, and raised to the next rule with only positive
weights where the rule of that order has a negative one (on tetrahedra at
``k = 2``: order 5, not 4); give a higher order for curved cells or strongly
varying coefficients. Assembly memory grows with ``Q · nb²`` per cell
(``nb = 20, 45, 84`` for ``"N1curl"`` on a tetrahedron at ``k = 2, 3, 4``,
about 48 kB, 390 kB and 7 MB per tetrahedron in double precision), so pass
``batch_size`` on tetrahedra at ``k >= 2`` beyond small meshes.

For time-harmonic electromagnetics on ``"N1curl"`` spaces (convention
``e^{+iωt}``) there are ready-made forms, :class:`CurlCurl`,
:class:`VectorMass`, :class:`TimeHarmonicMaxwell`, :class:`TangentialMass`
and :class:`FacetLoad`, with static integrands that also serve as
``func=``, the tangential trace :func:`tangential`, and wave ports:
:class:`WavePort` drives a port with a mode, absorbs that mode and reads
out its amplitude (S-parameters), and :func:`rectangular_te` gives the
``TE_mn`` profiles of a rectangular cross-section. :class:`MultiModeWavePort`
terminates several modes (``TE`` and ``TM`` of a rectangle, from
:func:`rectangular_modes`), each with its own admittance, and
:class:`PortSystem` solves the bordered system of such ports and returns the
S-parameters of all their modes. :func:`port_modes` computes the modes of
any cross-section (dielectric loads, losses, interior conductors) in the
port's own discrete trace space, as :class:`PortModes` for
:class:`MultiModeWavePort`.

.. code-block:: python

    import math
    from tensormesh import Condenser
    from tensormesh.space import (CurlCurl, FunctionSpace, TimeHarmonicMaxwell, VectorMass, WavePort,
                                  rectangular_te)

    V = FunctionSpace(mesh, "RT", degree=1)
    ev = V.evaluator(quadrature_order=2)
    q = V.interpolate(lambda x: x)            # the field x, in RT
    div_q = ev.div(q)                         # = D at every quadrature point
    tr = V.trace(mesh.entities.interior_facets)
    jump = ((tr.value(q, "minus") - tr.value(q, "plus")) * tr.normal).sum(-1)   # = 0

    # a rectangular waveguide [0, a] x [0, b] x [0, L] with side sets "port1", "port2", "pec"
    vol = TimeHarmonicMaxwell.from_spaces({"E": FunctionSpace(guide, "N1curl", 1)})
    S = vol(func=CurlCurl.forward, scalar_data={"nu": 1.0})              # frequency independent
    M = vol(func=VectorMass.forward, element_data={"c": eps_r})          # on the tensors of S
    mode, kc = rectangular_te(1, 0, corner=(0, 0, 0), u=(a, 0, 0), v=(0, b, 0))
    p1, p2 = WavePort(vol, "port1", mode), WavePort(vol, "port2", mode)
    T = p1.operator(like=S) + p2.operator(like=S)
    cond = Condenser(vol.layout.boundary_mask("E", selector="pec"))
    gamma = 1j * math.sqrt(k0 ** 2 - kc ** 2)
    A_, b_ = cond(S - k0 ** 2 * M + gamma * T, p1.source(gamma))
    E = cond.recover(A_.solve(b_, method="lu"))
    S11, S21 = p1.amplitude(E) - 1, p2.amplitude(E)

**Experimental:** the interface may still change.
"""
from .families import ElementFamily, get_family, register_family
from .evaluate import SpaceEvaluator
from .trace import TraceEvaluator
from .space import FunctionSpace
from .assembler import SpaceAssembler, SpaceField, SpaceLayout
from .facet_assembler import SpaceFacetAssembler
from .forms import CurlCurl, FacetLoad, TangentialMass, TimeHarmonicMaxwell, VectorMass, tangential
from .ports import MultiModeWavePort, PortMode, PortSystem, WavePort, rectangular_modes, rectangular_te
from .port_modes import PortModes, port_modes
from .derham import (discrete_curl, discrete_derivative, discrete_divergence, discrete_gradient, discrete_rot,
                     nodal_interpolation)
from .auxiliary import ADS, AMS

__all__ = ["FunctionSpace", "SpaceEvaluator", "TraceEvaluator", "ElementFamily",
           "register_family", "get_family", "SpaceField", "SpaceAssembler", "SpaceLayout",
           "SpaceFacetAssembler", "tangential", "CurlCurl", "VectorMass", "TimeHarmonicMaxwell",
           "TangentialMass", "FacetLoad", "WavePort", "rectangular_te", "MultiModeWavePort", "PortSystem",
           "PortMode", "rectangular_modes", "port_modes", "PortModes", "discrete_derivative", "discrete_gradient",
           "discrete_curl", "discrete_rot", "discrete_divergence", "nodal_interpolation", "AMS", "ADS"]
