r"""VTKHDF I/O — meshes, time series, partitions and quadrature-point data.

VTKHDF (``.vtkhdf``) is the HDF5-based file format of VTK and ParaView, the
successor of the XML formats (``.vtu``, ``.pvtu``, ``.pvd``). One file holds
a whole time series on a mesh that is written once, optionally split into
partitions, and any step or array of it can be read without the rest:

* :func:`write_vtkhdf` / :func:`read_vtkhdf` — a mesh and its data, also
  reached through :meth:`tensormesh.Mesh.save` / :meth:`tensormesh.Mesh.read`
  on ``.vtkhdf`` files;
* :class:`VTKHDFWriter` — a time series, appended step by step;
* :class:`VTKHDFReader` — steps and arrays of a file, one at a time.

**Layout of the files.** The ``/VTKHDF`` group follows the VTKHDF specification (an
``UnstructuredGrid``), so the files open in ParaView as they are:

* the cells of all element types form one cell list, element type after
  element type in the order of :attr:`tensormesh.Mesh.cells`;
* connectivity is converted to **VTK node ordering** (found geometrically,
  by matching the reference nodes, as for Exodus); 2-D coordinates, vectors
  and :math:`2\times 2` tensors are padded to 3-D;
* boolean arrays are stored as ``uint8``, a complex array ``u`` as ``u_real``
  and ``u_imag``;
* the mesh is written once and every time step points at it, so a step costs
  the size of its fields only.

**Quadrature-point data** (stresses, history variables, … of shape
``[n_element, n_quadrature, ...]``) has no counterpart in VTK. It is written
on a second dataset, the cloud of the quadrature points, so it shows up in
ParaView at the points it lives at, unprojected; the file is then a
``PartitionedDataSetCollection`` with the blocks ``Mesh`` and
``QuadraturePoints``. The cloud also carries the cell (``cell_id``) of
every point.

What VTK cannot express is kept in a ``/TensorMesh`` group next to
``/VTKHDF`` (the specification leaves that place to applications): the
original shape and kind of every array, the ``point_sets``, ``side_sets`` and
``cell_sets`` of the mesh, and the quadrature rule. With it a file reads back
as it was written — same numbering, shapes and array types — which makes it
a checkpoint.

VTK's reader does not show the field data (``field_data``) of a file that
holds quadrature-point data; :class:`VTKHDFReader` reads it all the same.

Elements of order 1 and 2 are supported (``pyramid14`` excepted, VTK has no
such cell); higher orders raise :class:`NotImplementedError`.

Both directions need the ``h5py`` package
(``pip install "tensormesh-fem[vtkhdf]"``).
"""
from ._layout import VTKHDF_EXTENSIONS, is_vtkhdf
from .writer import VTKHDFWriter, write_vtkhdf
from .reader import VTKHDFReader, read_vtkhdf

__all__ = [
    "read_vtkhdf", "write_vtkhdf", "VTKHDFReader", "VTKHDFWriter",
    "is_vtkhdf", "VTKHDF_EXTENSIONS",
]
