r"""Function spaces beyond nodal Lagrange: DG, Nédélec, Raviart–Thomas (experimental).

The layer below these families: :class:`FunctionSpace` (DOF numbering from
:attr:`tensormesh.Mesh.entities`, orientation through sorted reference
frames, float64 reference tables, interpolation), :class:`SpaceEvaluator`
(DOF vector → values and derivatives at the cell quadrature points, batched,
real or complex, differentiable) and the family protocol
(:class:`ElementFamily`, :func:`register_family`, :func:`get_family`).

.. code-block:: python

    from tensormesh.space import FunctionSpace

    V = FunctionSpace(mesh, "RT", degree=1)
    ev = V.evaluator(quadrature_order=2)
    q = V.interpolate(lambda x: x)            # the field x, in RT
    div_q = ev.div(q)                         # = D at every quadrature point

**Experimental:** nothing here is in the API reference yet, and the
interface may still change. :class:`TraceEvaluator` (values on both sides of
facets) is a placeholder until the trace evaluator lands.
"""
import torch.nn as nn

from .families import ElementFamily, get_family, register_family
from .evaluate import SpaceEvaluator
from .space import FunctionSpace

__all__ = ["FunctionSpace", "SpaceEvaluator", "TraceEvaluator", "ElementFamily",
           "register_family", "get_family"]


class TraceEvaluator(nn.Module):
    """Placeholder for the trace evaluator of :mod:`tensormesh.space` (not implemented yet)."""

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "TraceEvaluator comes with the trace evaluator, the next part of tensormesh.space"
        )
