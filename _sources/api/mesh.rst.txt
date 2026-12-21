tensormesh.mesh
===============

.. py:module:: tensormesh.mesh

Mesh
----

.. autoclass:: tensormesh.Mesh
    :members:
    :show-inheritance:
    :exclude-members: cells, cell_data, cell_sets, default_element_type, default_eletyp, dim, dim2eletyp, field_data, point_data, points, point_sets, side_sets

.. autofunction:: tensormesh.mesh.mesh.local_facets


Exodus II I/O
-------------

:meth:`tensormesh.Mesh.read` and :meth:`tensormesh.Mesh.save` dispatch
here for ``.e`` / ``.exo`` files; see :ref:`mesh-exodus`.

.. autofunction:: tensormesh.mesh.exodus.read_exodus

.. autofunction:: tensormesh.mesh.exodus.write_exodus


VTKHDF I/O
----------

:meth:`tensormesh.Mesh.read` and :meth:`tensormesh.Mesh.save` dispatch
here for ``.vtkhdf`` files; see :ref:`mesh-vtkhdf`.

.. automodule:: tensormesh.mesh.vtkhdf
    :no-members:

.. autofunction:: tensormesh.mesh.vtkhdf.read_vtkhdf

.. autofunction:: tensormesh.mesh.vtkhdf.write_vtkhdf

.. autoclass:: tensormesh.mesh.vtkhdf.VTKHDFWriter
    :members:

.. autoclass:: tensormesh.mesh.vtkhdf.VTKHDFReader
    :members:


Graph algorithms
----------------

Helpers used internally by :class:`~tensormesh.distributed.DistributedMesh`
for race-free parallel assembly and domain decomposition.

.. autofunction:: tensormesh.mesh.graph_coloring

.. autofunction:: tensormesh.mesh.graph_partition
