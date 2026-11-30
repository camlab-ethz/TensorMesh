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
the two add.

.. code-block:: python

    from tensormesh.space import FunctionSpace, SpaceAssembler, SpaceField

    V = FunctionSpace(mesh, "RT", degree=1)
    ev = V.evaluator(quadrature_order=2)
    q = V.interpolate(lambda x: x)            # the field x, in RT
    div_q = ev.div(q)                         # = D at every quadrature point
    tr = V.trace(mesh.entities.interior_facets)
    jump = ((tr.value(q, "minus") - tr.value(q, "plus")) * tr.normal).sum(-1)   # = 0

    class CurlCurl(SpaceAssembler):
        fields = [SpaceField(trial="E", test="F")]          # trial -> columns, test -> rows

        def forward(self, curlE, curlF, E, F, k2):
            return curlE @ curlF - k2 * (E @ F)

    K = CurlCurl.from_spaces({"E": FunctionSpace(mesh, "N1curl", 1)})(scalar_data={"k2": 1.0})

**Experimental:** nothing here is in the API reference yet, and the
interface may still change.
"""
from .families import ElementFamily, get_family, register_family
from .evaluate import SpaceEvaluator
from .trace import TraceEvaluator
from .space import FunctionSpace
from .assembler import SpaceAssembler, SpaceField, SpaceLayout
from .facet_assembler import SpaceFacetAssembler

__all__ = ["FunctionSpace", "SpaceEvaluator", "TraceEvaluator", "ElementFamily",
           "register_family", "get_family", "SpaceField", "SpaceAssembler", "SpaceLayout",
           "SpaceFacetAssembler"]
