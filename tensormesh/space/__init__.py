r"""Function spaces beyond nodal Lagrange: DG, Nédélec, Raviart–Thomas (experimental).

The layer below these families: :class:`FunctionSpace` (DOF numbering from
:attr:`tensormesh.Mesh.entities`, orientation through sorted reference
frames, float64 reference tables, interpolation), :class:`SpaceEvaluator`
(DOF vector → values and derivatives at the cell quadrature points, batched,
real or complex, differentiable), :class:`TraceEvaluator` (the same on both
sides of a set of facets, at matching points, with the facet weights and
normals) and the family protocol (:class:`ElementFamily`,
:func:`register_family`, :func:`get_family`).

.. code-block:: python

    from tensormesh.space import FunctionSpace

    V = FunctionSpace(mesh, "RT", degree=1)
    ev = V.evaluator(quadrature_order=2)
    q = V.interpolate(lambda x: x)            # the field x, in RT
    div_q = ev.div(q)                         # = D at every quadrature point
    tr = V.trace(mesh.entities.interior_facets)
    jump = ((tr.value(q, "minus") - tr.value(q, "plus")) * tr.normal).sum(-1)   # = 0

**Experimental:** nothing here is in the API reference yet, and the
interface may still change.
"""
from .families import ElementFamily, get_family, register_family
from .evaluate import SpaceEvaluator
from .trace import TraceEvaluator
from .space import FunctionSpace

__all__ = ["FunctionSpace", "SpaceEvaluator", "TraceEvaluator", "ElementFamily",
           "register_family", "get_family"]
