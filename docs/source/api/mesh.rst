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


Mesh entities
-------------

:attr:`tensormesh.Mesh.entities`, a cached :class:`MeshEntities`, numbers
the vertices, edges, faces and facets of a triangle or tetrahedron mesh of
any order from the corner vertices of the connectivity alone. It records
the edges and faces of every cell and the orientation of the cell from the
ids of its vertices, one incident cell of every edge (the one with the
lowest index), and the cells on the two sides of every facet with the
facet's local position in each (``-1`` on the missing side of a boundary
facet); it is not a full table of the cells around every entity. The
function spaces of :mod:`tensormesh.space` and the laws of
:mod:`tensormesh.dg` are numbered through it; on a periodic mesh the
entities are those of the quotient. The class is experimental: its
interface may still change.

.. autoclass:: tensormesh.mesh.MeshEntities
    :members:
    :exclude-members: extra_repr, vertices, vertex_g2l, edges, faces, cell_edges, cell_faces, face_edges, cell_perm,
        edge_cell, edge_local, facets, cell_facets, facet_cells, facet_local, facet_embed, facet_sorted_local,
        interior_facets, boundary_facets, periodic_facets, dim, n_vertex, n_edge, n_face, n_facet, n_cell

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


Structured meshes
-----------------

:func:`tensormesh.mesh.structured_box` builds triangle and tetrahedron
meshes of boxes from connectivity alone, without a mesh generator, so they
are identical on every platform: Kuhn simplices on a rectilinear grid (cell
counts or a cell size per axis), with extra grid planes for material
interfaces, box-shaped cutouts for steps, irises and posts, and side sets on
the faces of the box and of every cutout.
:func:`tensormesh.mesh.box_cells` selects the cells inside a box (a material
region) and :func:`tensormesh.mesh.plane_facets` the facets on a coordinate
plane, boundary or interior.

.. autofunction:: tensormesh.mesh.structured_box

.. autofunction:: tensormesh.mesh.box_cells

.. autofunction:: tensormesh.mesh.plane_facets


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
