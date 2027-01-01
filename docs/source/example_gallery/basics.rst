Basics & Visualization
======================

.. image:: https://colab.research.google.com/assets/colab-badge.svg
   :target: https://colab.research.google.com/github/camlab-ethz/TensorMesh/blob/main/notebooks/basics.ipynb
   :alt: Open in Colab

Four short scripts in ``examples/basics/`` that visualize the building
blocks of FEM in TensorMesh: where interpolation nodes sit on the
reference element, what the shape functions look like, how internal
node numbering compares to Gmsh / VTK, and what the mesh generators
produce. None of these scripts solve a PDE — they exist to make the
underlying objects tangible and to sanity-check the conventions used
elsewhere in the library.

If you are reading this page after the
:doc:`../user_guide/elements_and_quadrature` user-guide page, treat
these scripts as the picture book that goes with it.


Interpolation nodes
-------------------

``examples/basics/basis.py`` plots the spatial distribution of
interpolation (Lagrange) nodes on the reference element for all seven
element classes — :class:`~tensormesh.Line`,
:class:`~tensormesh.Triangle`, :class:`~tensormesh.Quadrilateral`,
:class:`~tensormesh.Tetrahedron`, :class:`~tensormesh.Hexahedron`,
:class:`~tensormesh.Pyramid`, :class:`~tensormesh.Prism` — at orders
1 through 4. The driver is a one-liner per element class:

.. code-block:: python
   :caption: examples/basics/basis.py (essence)

   from tensormesh.element import (
       Line, Triangle, Quadrilateral,
       Tetrahedron, Hexahedron, Pyramid, Prism,
   )

   for element in [Line, Triangle, Quadrilateral,
                   Tetrahedron, Hexahedron, Pyramid, Prism]:
       for order in range(1, 5):
           basis = element.get_basis(order)   # [n_basis, dim]
           # …scatter basis on the reference element…

The number of basis points grows quickly with order:
:math:`(p+1)^d` for tensor elements,
:math:`\binom{p+d}{d}` for simplex elements.
Knowing where they sit is the first sanity check when something goes
wrong with a higher-order solve.

The seven panels below show the Lagrange-node layout for every
supported element class at orders 1–4. Each panel reads
left-to-right by order; node indices match the internal
``element.get_basis(order)`` ordering.

.. figure:: /_static/basis/basis_points/line_comparison.png
   :alt: Line element interpolation nodes
   :width: 100%

   ``Line`` element — lexicographic ordering on :math:`[0, 1]`.

.. figure:: /_static/basis/basis_points/triangle_comparison.png
   :alt: Triangle element interpolation nodes
   :width: 100%

   ``Triangle`` element — simplex ordering with vertex nodes first,
   then edge nodes, then interior nodes.

.. figure:: /_static/basis/basis_points/quadrilateral_comparison.png
   :alt: Quadrilateral element interpolation nodes
   :width: 100%

   ``Quadrilateral`` element — tensor-product Lagrange nodes.

.. figure:: /_static/basis/basis_points/tetrahedron_comparison.png
   :alt: Tetrahedron element interpolation nodes
   :width: 100%

   ``Tetrahedron`` element — 3D simplex.

.. figure:: /_static/basis/basis_points/hexahedron_comparison.png
   :alt: Hexahedron element interpolation nodes
   :width: 100%

   ``Hexahedron`` element — 3D tensor product.

.. figure:: /_static/basis/basis_points/prism_comparison.png
   :alt: Prism element interpolation nodes
   :width: 100%

   ``Prism`` (wedge) element — triangle :math:`\times` line.

.. figure:: /_static/basis/basis_points/pyramid_comparison.png
   :alt: Pyramid element interpolation nodes
   :width: 100%

   ``Pyramid`` element — square base, apex at the top.


Shape functions
---------------

``examples/basics/basis_fn.py`` plots the polynomial shape functions
themselves. For 1D elements they appear as curves on
:math:`[0,1]`; for 2D elements as 3D surfaces on the reference
triangle or square; for 3D elements one figure per order with a
slice through the volume.

The script uses ``element.get_basis_fns(order, torch.float64)``, the
call :class:`~tensormesh.ElementAssembler` makes when it assembles on a
float64 mesh. If a shape function looks wrong here, it is wrong in
your assembled matrix too.

The figures below show 1D and 2D shape functions at orders 1–4 and 3D
shape functions at order 1; the script also writes the 3D shape
functions of orders 2–4. Orders 1–4 are accurate in float64 for every
element; the orders each element accepts are listed below.


.. _basis-order-limits:

Accurate orders
~~~~~~~~~~~~~~~

``get_basis_fns`` computes the shape functions by inverting the
Vandermonde matrix of the element's monomials at its nodes. The
rounding errors of this inversion grow with the order, so no shape
functions are built above the limit, listed below, of the dtype they
are computed in: ``get_basis_fns`` and ``get_basis_grad_fns`` raise
``ValueError`` instead, and so does every computation that builds the
shape functions through them. :class:`~tensormesh.ElementAssembler`,
:class:`~tensormesh.NodeAssembler` and
:class:`~tensormesh.FacetAssembler` build them at their first call
(``from_mesh`` works), in the dtype of the points they are called
with; the mesh only provides the default points, used when they are
called without points. :class:`~tensormesh.MixedElementAssembler`
builds them in ``from_mesh``, in the dtype of the mesh.

Generating, reading, writing and converting meshes do not evaluate the
shape functions and work as before at every order. The plotting
functions of ``tensormesh.element.plot`` take the shape functions from
the caller and do not check them. ``tensormesh.space`` and
``Mesh.make_periodic`` build their tables of triangles and tetrahedra
in float64, where these elements have no limit, and the pyramid has its
own construction, without a limit.

.. list-table:: Highest order at which the shape functions are accurate
   :header-rows: 1

   * - Element
     - float64
     - float32
   * - ``Line``
     - no limit (accurate up to 10, the highest order surveyed)
     - 6
   * - ``Triangle``
     - no limit (accurate up to 10, the highest order surveyed)
     - 5
   * - ``Quadrilateral``
     - 7
     - 3
   * - ``Tetrahedron``
     - no limit (TensorMesh has orders 1–4, all accurate)
     - no limit (orders 1–4, all accurate)
   * - ``Hexahedron``
     - 5
     - 2
   * - ``Prism``
     - 7
     - 3
   * - ``Pyramid``
     - no limit (its own construction, in float64; the mesh types have
       orders 1 and 2)
     - no limit (as in float64)

Each limit is the highest order whose errors on the reference cell stay
within :math:`10^{-6}` in float64 and :math:`10^{-3}` in float32, in a
survey of the orders of the mesh types (1–4 for tetrahedra) on a CPU
with PyTorch 2.16. For an order :math:`p`, five errors are measured.
The first three are the largest over their points, and the last two
compare a quadrature sum over the cell with its exact value:

- the error of the Kronecker delta property at the nodes: each shape
  function is 1 at its own node and 0 at the others;
- the error of the partition of unity: the shape functions sum to 1;
- the sum of the gradients, which is 0, divided by the largest
  absolute value of a gradient component;
- the relative error of the measure of the cell;
- the relative error of the integral over the cell of the interpolant
  of a monomial of the element's full degree.

All but the first are taken at the points of the quadrature rule of
order :math:`2p+2` (:math:`p+3` for hexahedra and prisms). The measure
and the integral use the Jacobian built from the gradients of the shape
functions, as assembly does, and their sums can be more accurate than
this Jacobian at a point: for prisms of order 7 in float64 the measure
is off by :math:`3.5\times10^{-8}`, while the determinant of the
Jacobian, 1 on the reference cell, is off by up to
:math:`2.0\times10^{-6}` at a quadrature point. The shape functions
are evaluated in the dtype of the limit, and the errors are computed in
float64.

``torch.complex128`` has the float64 limits, and every other
floating-point or complex dtype (``torch.float16``,
``torch.bfloat16``, ``torch.complex64``) has the float32 limits; the
errors were measured in float64 and float32 only. If an order is
refused in float32 but accepted in float64, compute in float64: call
``mesh.double()`` before building the assembler, building it again if
it was built before, and call it with float64 points or without
points. The ``from_mesh`` methods take no ``dtype``:
``dtype=torch.float64`` is an argument of ``get_basis_fns`` and
``get_basis_grad_fns`` when you call them directly. Otherwise use a
lower order.

At the accepted orders of the mesh types the shape functions are
accurate, not exact. Their errors grow with the order, and at the
highest accepted orders of some elements they come close to the bounds:

- In float64 the errors stay below :math:`10^{-10}` up to order 8 for
  lines, 7 for triangles, 4 for quadrilaterals, tetrahedra and prisms,
  and 3 for hexahedra. At the highest accepted orders of
  quadrilaterals, hexahedra and prisms they are close to
  :math:`10^{-6}`, and solutions show it. For a Poisson problem on the
  unit square, the :math:`L^2` error of quadrilaterals of order 6 stops
  decreasing at about :math:`10^{-8}` (:math:`8.7\times10^{-9}` on 64
  cells), and at order 7 it grows under refinement, from
  :math:`4.0\times10^{-8}` on 4 cells to :math:`1.0\times10^{-7}` on 64.
  Triangles of orders 9 and 10 are 2 to 3 digits short:
  :math:`1.4\times10^{-10}` and :math:`7.7\times10^{-10}` on 42 cells,
  against :math:`5.5\times10^{-13}` and :math:`8.7\times10^{-13}` with
  shape functions in closed form.
- In float32 the errors exceed :math:`10^{-6}` from order 2
  (quadrilaterals, hexahedra, prisms) or 3 (lines, triangles,
  tetrahedra), and reach :math:`6\times10^{-5}` to
  :math:`3\times10^{-4}` at the highest accepted orders
  (hexahedra: :math:`2.6\times10^{-6}` at order 2). For the same
  Poisson problem, triangles of orders 4 and 5 give :math:`L^2` errors
  of :math:`1.3\times10^{-5}` and :math:`1.1\times10^{-4}` on 162
  cells, against :math:`2.0\times10^{-7}` and :math:`4.2\times10^{-9}`
  in float64.
- The errors depend on rounding, which can differ between machines and
  PyTorch versions. Recomputing the shape functions at the highest
  accepted orders with the nodes in other orders, which changes only
  the rounding, sometimes went past the bounds: in float64 for
  quadrilaterals of order 7 (up to :math:`1.9\times10^{-6}`, in about
  7% of 1220 tries), hexahedra of order 5 (:math:`1.2\times10^{-6}`,
  in fewer than 1%) and prisms of order 7 (:math:`4.6\times10^{-6}`,
  in more than a quarter), and in float32 for lines of order 6
  (:math:`1.8\times10^{-3}`, in about 2%). In float32 the other
  elements stayed below :math:`10^{-3}` (at most
  :math:`5.0\times10^{-4}` in 1020 tries each); lines, triangles and
  tetrahedra were not tried in float64. TensorMesh's tests check every
  accepted order up to the highest order of the mesh types against
  :math:`10^{-5}` in float64 and :math:`3\times10^{-3}` in float32.
  These tries and the tests measure two of the five errors: the
  Kronecker delta property and the partition of unity.
- In such tries the construction itself sometimes failed: for
  hexahedra in float64 the SVD inside ``torch.linalg.pinv`` did not
  converge, once in 128 tries at order 4 and twice in about 2100 tries
  at order 5. With TensorMesh's node order it converges, but under
  other rounding ``get_basis_fns`` could raise
  ``torch.linalg.LinAlgError`` at these accepted orders.
- At some accepted orders ``get_basis_fns`` still logs the warning
  ``basis functions are not accurate``: in float64 for quadrilaterals
  of order 7, hexahedra of order 5, prisms of orders 6 and 7 and
  triangles of order 10; in float32 from order 3, for every element
  but the hexahedron and the pyramid.
- The limits are measured on the reference cell. On a cell far from the
  origin compared with its size, the Jacobian and the integrals lose
  more digits: on the reference square moved to :math:`[1000, 1001]^2`,
  the area of a quadrilateral is off by :math:`1.3\times10^{-5}` at
  order 1 and :math:`4.1\times10^{-2}` at order 3 in float32, and by
  :math:`2.6\times10^{-5}` at order 7 in float64.

An assembler that has built its tables in float64 keeps them when it is
cast to float32 (``assembler.float()``), even at an order that float32
refuses. Where it reuses these tables, when it is called without
``points`` after the cast, on cells near the origin, its results stay
accurate: on a unit square of quadrilaterals of order 4 they agree with
float64 up to float32 rounding, and far from the origin they lose digits
as in the item above. Shape functions built in float32 still raise at
such an order, so after the cast a call in float32 that needs shape
functions not built yet raises ``ValueError``. An element, node or facet
assembler needs them where it computes its geometry again: at every call
with float32 points, even the points it holds; at every call without
points while no geometry is cached, as after such a call; and at every
call while the points require grad and grad mode is enabled, since
such calls do not reuse geometry. An assembler that has built only part
of its tables, as a node assembler at its default ``batch_size=1`` or an
element assembler called with ``batch_size=1``, raises even without
points. Called with float64 points after the cast, an assembler works in
float64, with tables of float32 accuracy, and a
``MixedElementAssembler``, which keeps reference tables of its own,
accepts the float32 points it holds.


1D and 2D shape functions
~~~~~~~~~~~~~~~~~~~~~~~~~

.. figure:: /_static/basis/linear.png
   :alt: 1D Lagrange shape functions at orders 1, 2, 3 and 4
   :width: 100%

   ``Line`` shape functions at orders 1 (left) to 4 (right). Stars mark
   the interpolation nodes.

.. figure:: /_static/basis/triangle.png
   :alt: Triangle shape function surfaces at orders 1, 2, 3 and 4
   :width: 100%

   ``Triangle`` shape functions at orders 1 (left) to 4 (right),
   plotted as 3D surfaces over the reference triangle.

.. figure:: /_static/basis/quadrilateral.png
   :alt: Quadrilateral shape function surfaces at orders 1, 2, 3 and 4
   :width: 100%

   ``Quadrilateral`` shape functions at orders 1 (left) to 4 (right) on
   the reference square.


3D shape functions (order 1)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For 3D elements the script renders one volumetric figure per
element / order combination; only the order-1 panels are shown
below. The full set (including orders 2–4) lands in
``examples/basics/output/<element>/<order>.png`` after running the
script.

.. figure:: /_static/basis/hexahedron/1.png
   :alt: Hexahedron order-1 shape functions
   :width: 100%

   ``Hexahedron`` order-1 shape functions — eight trilinear basis
   functions, one per vertex.

.. figure:: /_static/basis/tetrahedron/1.png
   :alt: Tetrahedron order-1 shape functions
   :width: 100%

   ``Tetrahedron`` order-1 shape functions — four barycentric
   coordinates.

.. figure:: /_static/basis/prism/1.png
   :alt: Prism order-1 shape functions
   :width: 100%

   ``Prism`` order-1 shape functions — six basis functions, one per
   vertex of the triangular prism.

.. figure:: /_static/basis/pyramid/1.png
   :alt: Pyramid order-1 shape functions
   :width: 100%

   ``Pyramid`` order-1 shape functions — five basis functions, one
   per vertex.


.. _node-ordering-gallery:

Gmsh / VTK ↔ TensorMesh node ordering
-------------------------------------

``examples/basics/element_gallery.py`` puts TensorMesh's internal
node numbering side-by-side with the Gmsh / VTK convention, for 2D
and 3D elements at orders 2–4. The output is a two-row plot per
element type: top row is the TensorMesh / FEniCS-style ordering;
bottom row is the Gmsh / VTK ordering.

This is the visual companion to the ``reorder=True`` story in
:doc:`../user_guide/meshes`: when you load a Gmsh ``.msh`` or write a
VTU through meshio, TensorMesh applies the inverse permutation
returned by ``element.get_gmsh_permutation(order)`` so internal
connectivity always uses the same convention. If you ever question
which numbering a particular array is in, this script makes it
obvious.

Four representative comparisons are shown below — one per element
family. The remaining element types (line, prism, pyramid) follow
the same two-row layout; the full set lives in
``examples/basics/output/element_gallery/``.

.. figure:: /_static/basis/element_gallery/triangle_p2p3p4_order_compare.png
   :alt: Triangle node ordering, TensorMesh vs Gmsh/VTK, orders 2-4
   :width: 100%

   ``Triangle`` — top row: TensorMesh / FEniCS ordering;
   bottom row: Gmsh / VTK ordering.

.. figure:: /_static/basis/element_gallery/quad_p2p3p4_order_compare.png
   :alt: Quadrilateral node ordering, TensorMesh vs Gmsh/VTK, orders 2-4
   :width: 100%

   ``Quadrilateral`` — note that the TensorMesh layout is
   lexicographic, while Gmsh's order-3 / order-4 quad layouts
   spiral around the boundary.

.. figure:: /_static/basis/element_gallery/tet_p2p3p4_order_compare.png
   :alt: Tetrahedron node ordering, TensorMesh vs Gmsh/VTK, orders 2-4
   :width: 100%

   ``Tetrahedron`` — vertex / edge / face / interior groupings
   are preserved across both orderings, only the indices within
   each group differ. The bottom row numbers the nodes as meshio
   reads them from a Gmsh file: as Gmsh does for p3 and p4, and for
   p2 as VTK does, which swaps Gmsh's nodes 8 and 9 (on the edges
   3–2 and 3–1).

.. figure:: /_static/basis/element_gallery/hex_p2p3p4_order_compare.png
   :alt: Hexahedron node ordering, TensorMesh vs Gmsh/VTK, orders 2-4
   :width: 100%

   ``Hexahedron`` — the largest discrepancy in the gallery, since
   Gmsh's hex ordering walks along edges while TensorMesh's is
   plain lexicographic.


.. _mesh-generation-gallery:

Mesh generation gallery
-----------------------

``examples/basics/plot_mesh.py`` is the picture catalog of what
TensorMesh's mesh tools can produce, plus a few visualization
helpers from :mod:`tensormesh.visualization`:

* **Built-in primitives** — rectangle (triangle and quadrilateral),
  cube (tetrahedral and hexahedral, the latter with quadratic
  basis), and a unit disk via :class:`~tensormesh.MeshGen`.
* **Hybrid meshes** — half the rectangle is meshed with triangles,
  the other half with quadrilaterals, and a circular hole is
  punched in the interface. ``mesh.cells`` is a ``BufferDict``
  keyed by element type, so all assemblers iterate over both
  element types automatically.
* **Adjacency graphs** — node-to-node and element-to-element
  connectivity drawn over the mesh, in 2D and 3D. Useful for
  debugging coloring and partitioning algorithms (see
  :doc:`../user_guide/distributed`).
* **Field visualization** — scalar fields painted as nodal values
  (interpolated to the mesh) or as per-element constants.

A representative snippet for the hybrid mesh:

.. code-block:: python
   :caption: examples/basics/plot_mesh.py (essence)

   import tensormesh as tm

   mesh_gen = tm.MeshGen(element_type=None, chara_length=0.1, order=2)
   mesh_gen.add_rectangle(0,   0, 0.5, 1, element="tri")
   mesh_gen.add_rectangle(0.5, 0, 0.5, 1, element="quad")
   mesh_gen.remove_circle(0.5, 0.5, 0.1)
   mesh = mesh_gen.gen()
   mesh.plot(save_path="output/hybrid_mesh2d.png")

The corresponding 3D scripts use ``dimension=3`` plus
``add_cube`` / ``remove_sphere`` for CSG.

.. figure:: /_static/plot_mesh/hybrid_mesh2d.png
   :alt: Hybrid 2D mesh with triangles, quadrilaterals, and a circular hole
   :width: 75%
   :align: center

   Hybrid 2D mesh produced by the snippet above: order-2 triangles
   on the left, order-2 quadrilaterals on the right, and a
   circular hole at the interface. Orange dots are the interpolation
   nodes (including mid-edge nodes from the order-2 elements).


Running the scripts
-------------------

All four are standalone:

.. code-block:: bash

   cd examples/basics
   python basis.py
   python basis_fn.py
   python element_gallery.py
   python plot_mesh.py

Outputs land under ``examples/basics/output/`` — one PNG per script
or, for the multi-element scripts, one PNG per (element, order)
combination.


What's next
-----------

* :doc:`../user_guide/elements_and_quadrature` — the element zoo and
  the basis / quadrature interface these scripts call into.
* :doc:`../user_guide/meshes` — meshing API, ``reorder=True``, and
  per-node / per-element data.
* :doc:`poisson` — first PDE solve, using the same
  :class:`~tensormesh.Mesh` objects you just learned to build.
