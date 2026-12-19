Meshes
======

A :class:`~tensormesh.Mesh` is the geometric and topological foundation
of every problem in TensorMesh. It holds the points, the connectivity
of one or more element types, and any per-node or per-element data
attached to them. Because :class:`~tensormesh.Mesh` extends
:class:`torch.nn.Module`, you move it to a device with ``mesh.to("cuda")``,
serialize it with ``state_dict``, and let autograd track gradients
through anything that touches its tensors.


The Mesh data structure
-----------------------

Every mesh exposes the same six attributes:

.. list-table::
   :header-rows: 1
   :widths: 20 30 50

   * - Attribute
     - Type
     - Shape / contents
   * - ``points``
     - ``torch.Tensor``
     - ``[n_points, dim]`` — coordinates of every **DOF / interpolation node**
       (= every degree of freedom of a scalar field). For ``order=1``
       this is the same as the element vertices; for ``order ≥ 2`` it
       also includes mid-edge, mid-face, and interior nodes.
   * - ``cells``
     - ``BufferDict[str, torch.Tensor]``
     - keyed by element type (e.g. ``"triangle"``, ``"hexahedron27"``);
       each value is ``[n_elements, n_basis]`` long-integer connectivity.
   * - ``point_data``
     - ``BufferDict[str, torch.Tensor]``
     - per-node fields. Keys starting with ``is_`` or ending in ``_mask``
       are auto-cast to ``bool`` on load (e.g. ``is_boundary``).
   * - ``cell_data``
     - ``ModuleDict[str, BufferDict[str, torch.Tensor]]``
     - per-element fields, nested by element type then field name.
   * - ``field_data``
     - ``BufferDict[str, torch.Tensor]``
     - mesh-global metadata (rare).
   * - ``cell_sets``
     - ``dict``
     - meshio-style named subsets, kept opaque on round-trip.

Because ``cells`` is a dict, mixed-element meshes (triangles + quads,
tets + hexes, …) are first-class. Iterating ``mesh.cells.items()``
gives you each element block in turn.

Useful properties: ``mesh.n_points``, ``mesh.n_elements``, ``mesh.dim``
(``= mesh.points.shape[1]``), ``mesh.dtype``, ``mesh.device``, and
``mesh.default_element_type`` (the highest-dimensional type, falling
back to a list for mixed meshes).

.. note::

   Throughout this guide and the API, **"point" means DOF / interpolation
   node**, not "corner vertex of an element". The two coincide for
   linear elements but diverge for higher orders: a
   ``Mesh.gen_rectangle(chara_length=0.3, order=2)`` carries 101
   ``points`` against only 30 corner vertices — the 71 extras are the
   mid-edge nodes of the ``triangle6`` cells. The shape of
   :attr:`~tensormesh.Mesh.points` therefore also matches the length
   of any 1-D field you put into :attr:`~tensormesh.Mesh.point_data`.


Built-in generators
-------------------

For domains with simple shapes, TensorMesh ships a Gmsh-backed
generator family. All return a :class:`~tensormesh.Mesh` ready to use
and accept ``chara_length`` (target element size) and ``order``
(polynomial order) as the two universal knobs:

.. list-table::
   :header-rows: 1
   :widths: 32 22 46

   * - Generator
     - Default element
     - Domain
   * - :meth:`~tensormesh.Mesh.gen_rectangle`
     - ``"tri"``
     - axis-aligned rectangle on ``[left, right] × [bottom, top]``
   * - :meth:`~tensormesh.Mesh.gen_hollow_rectangle`
     - ``"quad"``
     - rectangle with rectangular hole
   * - :meth:`~tensormesh.Mesh.gen_circle`
     - ``"tri"``
     - disk of radius ``r`` centered at ``(cx, cy)``
   * - :meth:`~tensormesh.Mesh.gen_hollow_circle`
     - ``"quad"``
     - annulus
   * - :meth:`~tensormesh.Mesh.gen_L`
     - ``"quad"``
     - L-shaped 2D domain
   * - :meth:`~tensormesh.Mesh.gen_cube`
     - ``"tet"``
     - axis-aligned 3D box
   * - :meth:`~tensormesh.Mesh.gen_hollow_cube`
     - ``"tet"``
     - cube with cubic hole
   * - :meth:`~tensormesh.Mesh.gen_sphere`
     - ``"tet"``
     - solid ball of radius ``r``
   * - :meth:`~tensormesh.Mesh.gen_hollow_sphere`
     - ``"tet"``
     - spherical shell

A typical call and the resulting mesh:

.. code-block:: python

   from tensormesh import Mesh

   mesh = Mesh.gen_rectangle(chara_length=0.1)
   print(mesh)

.. code-block:: text

   Mesh(
       points: torch.Size([144, 2])
       cells: line:torch.Size([40, 2]),triangle:torch.Size([246, 3])
       point_data: is_boundary(torch.bool):144,is_left_boundary(torch.bool):144,is_right_boundary(torch.bool):144,is_bottom_boundary(torch.bool):144,is_top_boundary(torch.bool):144,gmsh:dim_tags(torch.int64):2
       cell_data: gmsh:physical(torch.int64):40,gmsh:geometrical(torch.int64):40
       field_data: boundary(torch.int64):2,domain(torch.int64):2
   )

Notice three things in the real output that the table above does not
hint at:

* ``cells`` contains a ``line`` block alongside ``triangle`` — the
  generators retain the 1-D boundary facets so that
  :class:`~tensormesh.FacetAssembler` can integrate over them
  directly.
* ``point_data`` already carries per-side boundary masks
  (``is_left_boundary``, ``is_right_boundary``, …) in addition to the
  union ``is_boundary``. You get region-aware Dirichlet BCs for free.
* The ``gmsh:*`` keys and ``field_data`` are the underlying Gmsh
  physical-group metadata, preserved on round-trip but rarely needed
  in user code.

.. figure:: /_static/plot_mesh/rectangle_mesh.png
   :alt: Triangle and quadrilateral discretizations of the unit square
   :width: 95%
   :align: center

   :meth:`~tensormesh.Mesh.gen_rectangle` produces a tri (left) or
   quad (right) mesh of the rectangle. Mid-edge nodes (orange) are
   visible because this figure uses ``order=2``; with ``order=1`` only
   the corner vertices remain.

Smaller ``chara_length`` → finer mesh (and finer means quadratically
more points in 2D, cubically in 3D). Use ``order=2`` to get
``triangle6`` / ``quad9`` / ``tetra10`` / ``hexahedron27`` instead of
the linear default.

Composing custom geometries with ``MeshGen``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When the shape you need is not one of the built-ins but is still
expressible as a Boolean combination of primitives — a plate with
holes, a domain with mixed element types, a 3-D part with cavities —
reach for :class:`~tensormesh.MeshGen` instead of writing a ``.geo``
file by hand. It is a thin, scriptable wrapper around the Gmsh OCC
kernel that returns a TensorMesh :class:`~tensormesh.Mesh` directly:

.. code-block:: python

   import tensormesh as tm

   gen = tm.MeshGen(element_type=None, chara_length=0.1, order=2)
   gen.add_rectangle(0,   0, 0.5, 1, element="tri")    # left half: triangles
   gen.add_rectangle(0.5, 0, 0.5, 1, element="quad")   # right half: quads
   gen.remove_circle(0.5, 0.5, 0.1)                    # punch a hole
   mesh = gen.gen()

.. figure:: /_static/plot_mesh/hybrid_mesh2d.png
   :alt: Hybrid 2D mesh with triangles, quadrilaterals, and a circular hole
   :width: 55%
   :align: center

   The mesh produced by the snippet above — order-2 triangles on the
   left, order-2 quadrilaterals on the right, fused along a shared
   interface, with a circular hole punched out. Orange dots are the
   interpolation nodes (mid-edge nodes are present because ``order=2``).

The same API extends to 3-D (``dimension=3`` plus ``add_cube`` /
``remove_sphere``), and ``element_type=None`` enables hybrid meshes
where different regions use different element types — fully supported
downstream because :attr:`~tensormesh.Mesh.cells` is a dict keyed by
element type.

A picture catalogue of what :class:`~tensormesh.MeshGen` and the
built-in generators can produce — primitives, hybrid meshes,
adjacency overlays, field visualizations — lives in the
:ref:`mesh-generation-gallery` of the example gallery.

For geometries that go beyond CSG (CAD imports, named physical
boundaries, anisotropic sizing fields), drive Gmsh directly and load
the result via meshio (see :ref:`mesh-io` below).


Per-node and per-element data
-----------------------------

Attach a field to every node:

.. code-block:: python

   import torch
   u = torch.zeros(mesh.n_points)
   mesh.register_point_data("u", u)            # appears in mesh.point_data
   print(mesh.point_data["u"].shape)            # torch.Size([144])

The chained form ``mesh.register_point_data(...)`` returns the mesh,
which is convenient when building up a result before saving.

Per-element fields work the same way, keyed by element type:

.. code-block:: python

   energy = torch.zeros(mesh.n_elements)
   mesh.register_element_data("strain_energy", energy)
   # Equivalent to mesh.cell_data["triangle"]["strain_energy"] = energy

The lower-level :attr:`~tensormesh.Mesh.cells`, :attr:`~tensormesh.Mesh.point_data`,
:attr:`~tensormesh.Mesh.cell_data` are full :class:`~tensormesh.nn.BufferDict`
objects — you can read them with ``[...]``, iterate them, or move
them with ``.to(device)``.


Boundary identification
-----------------------

The generators all populate ``point_data["is_boundary"]`` (a bool
tensor over points), which the convenience property exposes as:

.. code-block:: python

   mesh.boundary_mask        # bool tensor, shape [n_points]
   mesh.boundary_mask.sum()  # number of boundary nodes

The mask is detected **topologically**: a facet (edge in 2D, face in
3D) is on the boundary iff exactly one cell references it, and every
node on such a facet — including the edge nodes of ``triangle6`` /
``quad9`` / ``tetra10`` cells — is a boundary node. This is exact for any
geometry and any order, whereas a coordinate test like ``r == R`` misses
the nodes gmsh places one ulp off a curved boundary (and silently drops
their Dirichlet condition). The same detection is available on any
mesh, generated or imported:

.. code-block:: python

   mesh = Mesh.read("plate_with_hole.msh", reorder=True)
   mask = mesh.topological_boundary_mask()   # outer frame + hole, nothing else
   mesh.boundary_mask                        # same thing, computed on first
                                             # access and cached as is_boundary

Hand-rolled meshes can also store their own mask under either
``is_boundary`` or ``boundary_mask`` — the property accepts both and
only falls back to the topological detection when neither exists.

**Per-side masks come for free.** The 2-D / 3-D rectangular and
cuboidal generators (:meth:`~tensormesh.Mesh.gen_rectangle`,
:meth:`~tensormesh.Mesh.gen_hollow_rectangle`,
:meth:`~tensormesh.Mesh.gen_L`, :meth:`~tensormesh.Mesh.gen_cube`, …)
also register one ``is_<side>_boundary`` mask per face so you can pin
Dirichlet values on a single edge or face without recomputing the
geometry:

.. code-block:: python

   mesh = tm.Mesh.gen_rectangle(chara_length=0.1)
   list(k for k in mesh.point_data.keys() if k.endswith("_boundary"))
   # ['is_boundary', 'is_left_boundary', 'is_right_boundary',
   #  'is_bottom_boundary', 'is_top_boundary']

   int(mesh.point_data["is_left_boundary"].sum())   # 11

.. figure:: /_static/user_guide/meshes/boundary_per_side.png
   :alt: Boundary masks on a rectangle mesh — union and per-side
   :width: 100%
   :align: center

   Boundary points on ``Mesh.gen_rectangle(chara_length=0.08)``. Left:
   the union mask ``mesh.boundary_mask``. Right: the four per-side
   masks set automatically by the generator, ready to feed into a
   region-aware :class:`~tensormesh.Condenser`.

The per-side masks are coordinate predicates *restricted to the
boundary nodes*, evaluated with a tolerance proportional to
``chara_length`` rather than an exact comparison. The hollow generators
(:meth:`~tensormesh.Mesh.gen_hollow_rectangle`,
:meth:`~tensormesh.Mesh.gen_hollow_circle`, and the 3-D counterparts)
additionally register ``is_inner_boundary`` / ``is_outer_boundary`` —
the obstacle and the outer frame — which is what a "flow past a body"
setup needs.

For curved domains (:meth:`~tensormesh.Mesh.gen_circle`,
:meth:`~tensormesh.Mesh.gen_sphere`, …) or hand-rolled meshes, derive
your own masks from coordinates, intersected with the boundary mask so
that a tolerance can be used safely, and store them as additional
``point_data`` entries:

.. code-block:: python

   x, y = mesh.points[:, 0], mesh.points[:, 1]
   on_boundary = mesh.boundary_mask
   left  = on_boundary & ((x - 0).abs() < 1e-8)
   right = on_boundary & ((x - 1).abs() < 1e-8)
   mesh.register_point_data("left_mask",  left)
   mesh.register_point_data("right_mask", right)

These plug straight into a :class:`~tensormesh.Condenser` for
non-homogeneous Dirichlet BCs (see :doc:`boundary_conditions`).


.. _mesh-io:

I/O — loading and saving
------------------------

TensorMesh round-trips through `meshio
<https://github.com/nschloe/meshio>`_, so any format meshio understands
(``.msh``, ``.vtk``, ``.vtu``, ``.xdmf``, ``.obj``, …) is fair game.

**Loading.** From a path:

.. code-block:: python

   mesh = Mesh.read("plate_with_hole.msh", reorder=True)

Or from an in-memory meshio object:

.. code-block:: python

   import meshio
   raw = meshio.read("plate_with_hole.msh")
   mesh = Mesh.from_meshio(raw, reorder=True)

The ``reorder=True`` flag is **required when ingesting Gmsh or VTK**
data: those formats use a different node-ordering convention for
quads, hexes, and high-order elements than TensorMesh's internal
lexicographic layout. Skipping it produces a valid-looking mesh whose
geometry map is wrong — every result downstream is silently wrong. For
cells of order 2 and above the constructor now catches this
(:meth:`~tensormesh.Mesh.check_node_ordering`: every edge node must sit
nearest to its own edge) and raises ``ValueError`` telling you to pass
``reorder=True``; *linear* quads and hexes carry no edge nodes, so a
mis-ordered linear quad/hex mesh still goes undetected — pass the flag.
The built-in generators already handle this, so you only need
``reorder=True`` on external files.

.. note::

   **MSH files from gmsh 5.** gmsh 5 writes revision 4.2 of the MSH
   format by default. meshio (5.3.5) reads revisions 2.2, 4.0 and 4.1
   only, so ``Mesh.read`` fails on such a file with a ``ValueError``
   ("string or file could not be read to its end due to unmatched
   data") or an ``IndexError`` raised inside meshio; see `meshio issue
   1615 <https://github.com/nschloe/meshio/issues/1615>`_. Until meshio
   reads revision 4.2, write the file in revision 4.1 by setting one
   option before ``gmsh.write``:

   .. code-block:: python

      gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
      gmsh.write("plate_with_hole.msh")

   An existing revision 4.2 file can be converted with gmsh itself:

   .. code-block:: python

      import gmsh
      gmsh.initialize()
      gmsh.open("plate_with_hole.msh")
      gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
      gmsh.write("plate_with_hole_41.msh")
      gmsh.finalize()

   The built-in generators and :class:`~tensormesh.MeshGen` set this
   option themselves and work with gmsh 4 and gmsh 5.

For a side-by-side visual of the two conventions — TensorMesh's
internal numbering on top, Gmsh / VTK on the bottom, for triangles,
quads, tets, and hexes at orders 2–4 — see
:ref:`node-ordering-gallery`. That gallery is the easiest way to
verify which convention a hand-rolled connectivity array is using.

**Saving.** Whatever format meshio writes:

.. code-block:: python

   mesh.register_point_data("u", u_solution)
   mesh.save("solution.vtu")

For ``.vtk`` and ``.vtu`` outputs, ``save`` automatically reorders
back to VTK convention and pads 2D coordinates to 3D — no flag
needed. Such a file is therefore a regular VTK file: read it back with
``reorder=True`` like any other external mesh. The lower-level
:meth:`~tensormesh.Mesh.to_meshio` returns the meshio object directly
if you need custom write logic.

.. _mesh-exodus:

Exodus II meshes, node sets and side sets
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Exodus II (``.e``, ``.exo``) is the mesh format of MOOSE, Cubit and the
SEACAS tools. Its boundaries are named regions: **node sets** (lists of
nodes) and **side sets** (lists of element sides). ``Mesh.read`` keeps
both, together with the element-block ids. It needs the ``netCDF4``
package (``pip install "tensormesh-fem[exodus]"``):

.. code-block:: python

   mesh = Mesh.read("bracket.e")         # no reorder flag: always converted
   mesh.point_sets.keys()                # node sets: point indices
   mesh.side_sets.keys()                 # side sets: (cell, local facet) pairs
   mesh.cell_data["block_id"]            # element-block id of every cell

A side set selects facets, not nodes. Pass its name as the
``boundary_mask`` of a :class:`~tensormesh.FacetAssembler` to integrate
over exactly those facets. It is the only way to integrate over an
interior side set: a node mask selects boundary facets, and an interface
between two cells is not one. For Dirichlet conditions, turn either kind
of set into a node mask:

.. code-block:: python

   # FluxAssembler: any FacetAssembler subclass, see boundary_conditions
   flux = FluxAssembler.from_mesh(mesh, boundary_mask="outlet")()   # side set
   fixed = mesh.side_set_mask("inlet") | mesh.point_set_mask("pins")
   condenser = Condenser(fixed, values[fixed])

Supported Exodus elements are ``TRI3/6``, ``QUAD4/9``, ``TETRA4/10``,
``HEX8/27``, ``WEDGE6/18``, ``PYRAMID5/14`` and ``EDGE2/3``. Serendipity
(``QUAD8``, ``HEX20``, …) and bubble (``TRI7``, ``TET14``) elements raise
``NotImplementedError``. Nodal and element variables are not read.

``mesh.save("out.e")`` writes an Exodus II file with the point sets as
node sets and the side sets as side sets, one element block per element
type and ``block_id``. Point and cell data are not written. Sets can also
be added by hand with :meth:`~tensormesh.Mesh.register_point_set` and
:meth:`~tensormesh.Mesh.register_side_set`.

.. _mesh-vtkhdf:

VTKHDF: time series, partitions and quadrature-point data
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

VTKHDF (``.vtkhdf``) is the HDF5-based format of VTK and ParaView, the
successor of ``.vtu`` / ``.pvtu`` / ``.pvd``. One file holds a whole time
series on a mesh that is written once, and any step or array of it can be
read without the rest. It needs the ``h5py`` package
(``pip install "tensormesh-fem[vtkhdf]"``).

A single mesh goes through ``save`` and ``read`` like any other format.
Unlike a ``.vtu`` file it comes back as it was written: TensorMesh node
ordering (no ``reorder`` flag), boolean and complex arrays, 2-D
coordinates, and the point sets, side sets and cell sets of the mesh.

.. code-block:: python

   mesh.register_point_data("u", u_solution)
   mesh.save("solution.vtkhdf")
   mesh = Mesh.read("solution.vtkhdf")

**Time series.** :class:`~tensormesh.mesh.vtkhdf.VTKHDFWriter` appends one
step at a time; ParaView opens the file as an animation:

.. code-block:: python

   from tensormesh.mesh.vtkhdf import VTKHDFWriter, VTKHDFReader

   with VTKHDFWriter("run.vtkhdf", mesh) as writer:
       for t in times:
           ...
           writer.write_step(t, point_data={"u": u},
                             cell_data={"rho": rho},
                             field_data={"energy": energy})

The data registered on the mesh (masks, material ids, …) is stored once;
every step holds the same arrays as the first one. A step is on disk when
``write_step`` returns, so a run that is killed leaves a file that is valid
up to its last complete step, and ``VTKHDFWriter("run.vtkhdf", mesh, "a")``
continues it. HDF5 locks the file while the writer is open; pass
``locking=False`` to look at a run in ParaView while it goes on.
``dtype=torch.float32`` and
``compression="gzip"`` make the file smaller.

:class:`~tensormesh.mesh.vtkhdf.VTKHDFReader` reads steps and arrays one at
a time, which is what a checkpoint or a ``torch.utils.data.Dataset`` needs:

.. code-block:: python

   with VTKHDFReader("run.vtkhdf") as reader:
       reader.times                          # tensor of the step times
       u = reader.point_data("u", step=-1)   # one array of the last step
       mesh = reader.read_step(10)           # the mesh with all data of a step

``Mesh.read("run.vtkhdf")`` gives the last step.

**Quadrature-point data.** Stresses, plastic strains and other history
variables live at the quadrature points, as tensors of shape
``[n_element, n_quadrature, ...]`` (the ``quadrature_data`` of the
assemblers). Pass the assembler they belong to, which fixes the quadrature
rule:

.. code-block:: python

   with VTKHDFWriter("run.vtkhdf", mesh, quadrature=assembler) as writer:
       for t in times:
           ...
           writer.write_step(t, point_data={"u": u},
                             quadrature_data={"sigma": sigma, "alpha": alpha})

   with VTKHDFReader("run.vtkhdf") as reader:
       reader.check_quadrature(assembler)            # same rule as in the file?
       state = reader.quadrature_data(step=-1)       # {name: {element_type: tensor}}

VTK has no quadrature-point fields, so the file gets a second dataset next
to the mesh: the cloud of the quadrature points, with the fields on its
points — unprojected, at the places they belong to — and with the cell
(``cell_id``) of every point. In ParaView the file shows
the two blocks ``Mesh`` and ``QuadraturePoints``; render the second one as
*Point Gaussian* to look at it. ``cell_average=True`` also writes the
average over each cell as cell data ``<name>_avg`` on the mesh. ParaView
does not show the ``field_data`` of such a two-block file (the reader of
VTK skips it); ``VTKHDFReader.field_data`` returns it as usual.

:meth:`~tensormesh.mesh.vtkhdf.VTKHDFReader.check_quadrature` raises if an
assembler uses another rule than the file — restart from history variables
only after it passed.

**Partitions.** ``partition=`` writes the mesh in several pieces (VTK
partitions), given as one label per cell or as the submeshes of
``partition_mesh`` or a
:class:`~tensormesh.distributed.DistributedMesh`. Fields are still passed
for the whole mesh, and one process writes the file: in a multi-process
run, gather the fields on one rank and write there. The reader merges the pieces back into the original
mesh and numbering; ``reader.read_pieces()`` returns them one by one.

.. code-block:: python

   dmesh = mesh.partition(num_parts=4)
   with VTKHDFWriter("run.vtkhdf", mesh, partition=dmesh) as writer:
       writer.write_step(0.0, point_data={"u": u})

Elements of order 1 and 2 are supported, except ``pyramid14``, for which
VTK has no cell type; other elements raise ``NotImplementedError``. Array
names must not contain ``/`` or ``.``. ``UnstructuredGrid`` files written
by VTK or ParaView can be read as well; of a composite file, one block
(``VTKHDFReader(path, block=...)``).


Inspecting and visualizing
--------------------------

A quick visual check of a 2D mesh and its solution is a one-liner:

.. code-block:: python

   mesh.plot({"u": u_solution}, save_path="u.png")

Pass a dict of ``{label: 1D tensor}`` for static side-by-side panels;
pass ``{label: list_of_tensors}`` to render an MP4/GIF animation
(needs ``pyvista``).

.. code-block:: python

   import torch, numpy as np
   mesh = tm.Mesh.gen_rectangle(chara_length=0.04)
   x, y = mesh.points[:, 0], mesh.points[:, 1]
   u = torch.sin(2 * np.pi * x) * torch.sin(2 * np.pi * y)
   v = torch.cos(3 * np.pi * x) * torch.cos(3 * np.pi * y)
   mesh.plot({"sin(2πx) sin(2πy)": u,
              "cos(3πx) cos(3πy)": v}, save_path="fields.png")

.. figure:: /_static/user_guide/meshes/plot_multi_panel.png
   :alt: Two trigonometric fields rendered side by side on a rectangle mesh
   :width: 90%
   :align: center

   ``mesh.plot({...})`` with a multi-key dict renders one panel per
   field; each panel inherits a colourbar scaled to its own data
   range.

By default :meth:`~tensormesh.Mesh.plot` only colour-fills the
elements. Pass ``show_mesh=True`` to overlay the mesh wireframe
(and, at ``order ≥ 2``, the interpolation nodes) on top of the
field — useful for sanity-checking a freshly solved problem:

.. code-block:: python

   mesh.plot({"u": u}, save_path="u.png", show_mesh=True)

.. figure:: /_static/plot_mesh/point_value_2d.png
   :alt: Scalar nodal field rendered on a triangular mesh with wireframe overlay
   :width: 70%
   :align: center

   ``mesh.plot({"u": u}, show_mesh=True)`` on a tri mesh. Without
   ``show_mesh=True`` the same call would show only the smooth
   colour fill, with no triangle edges or interpolation nodes drawn.

For a deep dive on visualization, including 3D deformation plots and
animations, see the :doc:`../example_gallery/index`.


What's next
-----------

* :doc:`elements_and_quadrature` — the reference shapes, basis
  evaluation, and the ordering convention behind ``reorder=True``.
* :doc:`forms` — turn a mesh into a stiffness matrix or load vector
  via the assembler base classes.
* :doc:`../getting_started/quickstart` — a complete worked Poisson
  problem that uses everything on this page.
