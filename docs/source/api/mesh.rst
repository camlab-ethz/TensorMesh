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


Periodic meshes
---------------

:meth:`tensormesh.Mesh.make_periodic` identifies the points of opposite
sides of a mesh that given translations map onto each other, checks that the
glued facets are translates of each other and builds the entities of the
quotient, in which every glued facet is an interior facet.
:meth:`tensormesh.Mesh.identify_points` stores an identification given as a
map of point ids, without reading coordinates, and
:attr:`tensormesh.Mesh.periodic_image` returns it. The experimental function
spaces and discontinuous Galerkin laws, which are numbered through the
entities, work on such meshes unchanged; ``"Lagrange"`` spaces are not
supported on them, and the classical assemblers and the mesh files ignore
the identification.


Exodus II I/O
-------------

:meth:`tensormesh.Mesh.read` and :meth:`tensormesh.Mesh.save` dispatch
here for ``.e`` / ``.exo`` files; see :ref:`mesh-exodus`.

.. autofunction:: tensormesh.mesh.exodus.read_exodus

.. autofunction:: tensormesh.mesh.exodus.write_exodus


Graph algorithms
----------------

Helpers used internally by :class:`~tensormesh.distributed.DistributedMesh`
for race-free parallel assembly and domain decomposition.

.. autofunction:: tensormesh.mesh.graph_coloring

.. autofunction:: tensormesh.mesh.graph_partition
