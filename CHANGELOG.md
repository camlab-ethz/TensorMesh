# Changelog

User-visible changes to TensorMesh (PyPI `tensormesh-fem`), newest first.
The layout follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/):
each release groups its lines under Added, Changed, Fixed and Removed.

A line that starts with **Breaking** changes numerical results, quadrature
point counts, a dependency floor or a public name. Read those lines before
upgrading.

## [Unreleased]

## [0.3.1] - 2026-12-31

### Added

- VTKHDF I/O (`tensormesh.mesh.vtkhdf`), the HDF5-based format of VTK and ParaView. `Mesh.save` and `Mesh.read` handle `.vtkhdf` files (or `file_format="vtkhdf"`) through `write_vtkhdf` / `read_vtkhdf`; such a file reads back as it was written, in TensorMesh node ordering, with boolean and complex arrays, 2-D coordinates, point sets, side sets and cell sets. Elements of order 1 and 2 are supported (not `pyramid14`). Needs h5py: `pip install "tensormesh-fem[vtkhdf]"`. Contributed by Jonas Heinzmann. ([#110])
- `VTKHDFWriter` writes a time series to one VTKHDF file: the mesh once, then the point, cell and field data of every `write_step`. A file is valid up to its last complete step, and `mode="a"` continues it; `locking=False` (h5py 3.5 or newer) lets ParaView open a run in progress. `VTKHDFReader` reads steps and arrays one at a time (`point_data`, `cell_data`, `field_data`, `read_step`), also from `UnstructuredGrid` files written by VTK or ParaView. ([#110])
- Quadrature-point data in VTKHDF files: `VTKHDFWriter(..., quadrature=assembler)` and `write_step(..., quadrature_data=...)` store tensors of shape `[n_element, n_quadrature, ...]` on a cloud of the quadrature points, a second dataset of the file that ParaView shows next to the mesh. `VTKHDFReader.quadrature_data` returns them in the form the assemblers take, and `check_quadrature` raises when an assembler uses another quadrature rule than the file. `cell_average=True` also writes cell averages. ([#110])
- Partitioned VTKHDF files: `partition=` (cell labels, the submeshes of `partition_mesh`, or a `DistributedMesh`) writes the mesh as VTK partitions; the reader merges them back into the original mesh, and `read_pieces` returns them one by one. ([#110])
- 3D plasticity example (`examples/solid/plasticity_3d/`): with h5py installed it also writes `plasticity_3d.vtkhdf`, every load step with the displacement and, at the quadrature points, the history variables `alpha` and `eps_p`; `VTKHDFReader("plasticity_3d.vtkhdf").quadrature_data(step=-1)` reads them back as a checkpoint. ([#110])

### Changed

- Compliance topology example (`examples/inverse_design/compliance_topology.py`): the density and displacement of every 5th iteration go to one file, `output/vtk/tensormesh/history.vtkhdf`, which ParaView opens as a time series, instead of one `sol_<iteration>.vtu` file per frame. Without h5py the example writes no such file and prints a warning. ([#110])

### Fixed

- The README and the documentation front page listed VTKHDF among the supported file formats before the library could read or write it. ([#110])
- 3D plasticity example (`examples/solid/plasticity_3d/`): it captures its video frames with `buffer_rgba()`. With Matplotlib 3.10 and newer, which no longer have `tostring_rgb()`, it failed when it captured the first frame. ([#110])

- **Breaking:** `Condenser` keeps the imaginary part of complex Dirichlet values and right-hand sides when the matrix, or in `condense_rhs` the right-hand side, is real: the condensed right-hand side is complex whenever an operand is complex, with the precision of the matrix, and `recover` returns a complex solution when the Dirichlet values are complex. Before, `__call__` and `condense_rhs` cast these values to a real dtype and overwrote the stored `dirichlet_value` with the truncated values, so the condensed right-hand side and the boundary values written by `recover` were wrong, and `recover` of a real solution raised an error. Results for real data are unchanged. A real `K_inner` cannot be solved against the complex `f_inner` directly (torch-sla requires equal dtypes): cast it first, `K_inner.to(dtype=f_inner.dtype).solve(f_inner)`. ([#83])
- **Breaking:** `Condenser` no longer replaces the stored Dirichlet values by a copy cast to the dtype and device of the matrix or of the right-hand side: `__call__`, `condense_rhs` and `recover` each cast a local copy, and `cond.dirichlet_value` keeps the dtype and device it was given. Before, once a call had made that copy, in-place updates of the boundary-length tensor passed to the condenser (an optimiser stepping on boundary values, say) were ignored, a first call under `torch.no_grad()` cut the gradient with respect to the Dirichlet values for all later calls, and double-precision values used once with a single-precision matrix stayed rounded to single precision in later double-precision calls and in `recover`. `condense_rhs` also works with a right-hand side on another device than the matrix, and `recover` with a solution on another device than the stored values. ([#85])
- **Breaking:** `Condenser` keeps the row and column index tensors of the matrix its layout was computed from, and its layout check, which compares `layout_signature` (the addresses and version counters of these tensors), also requires index tensors of the same shapes and strides, so the check no longer accepts a matrix with another sparsity pattern. Before, once that matrix (and its assembler) had been freed, the allocator could give the same addresses to the index tensors of another pattern with as many entries and the same shape, and two views of one tensor starting at the same address with other strides passed as well: the condenser applied its cached masks to the other matrix, a wrong condensed system without any error. Matrices on the same index tensors (the same matrix, `K + B` on the same index tensors, other values) are accepted as before. What stays alive, for the lifetime of the condenser, is the storage behind the two index tensors (all of it when they are views of a larger tensor), on the device they were created on: moving the condenser does not move it. For a matrix from an `ElementAssembler` or a `MixedElementAssembler` this is storage the assembler caches anyway; other sources (`FacetBilinearAssembler`, hand-built matrices) have no such cache. A copy (`copy.copy`, `copy.deepcopy`, pickling) holds no index tensors and no `layout_signature`, and computes its layout from the matrix of its first call; `update_dirichlet`, casts and moves of a shallow copy (`copy.copy`) no longer change the original. A `DSparseMatrix` is condensed with a layout recomputed at every call, so one condenser can condense the same or another distributed matrix repeatedly, where a second call usually failed the layout check before. ([#92])
- `BatchPoissonSolver.assemble_rhs` (`tensormesh.dataset.equation`) returns the rows of the load vector `M f` at the inner nodes, `[n_inner]` for one source and `[batch_size, n_inner]` for a batch (also for a batch of one), in the dtype of `M f`: the right-hand side that `solve` uses. It always raised before: it called a source-term assembler that the solver never creates (`AttributeError`), and it handed the stiffness matrix, already condensed in the constructor, back to the `Condenser`, which rejects it. ([#94])
- Importing `tensormesh` no longer warns about invalid escape sequences (a `SyntaxWarning` from Python 3.12 on, a `DeprecationWarning` before) in the docstrings of `ReduceProjector`, `SparseProjector`, `Element.element_to_facet` and `Polynomials`, and the array shapes in the `ReduceProjector` and `SparseProjector` documentation render as written: `\text` was read as a tab. ([#96])
- Lid-driven cavity example (`examples/fluid/cavity/`, `notebooks/cavity.ipynb`, gallery page): the moving lid no longer includes the two top corner nodes, which belong to the side walls and keep the no-slip value, and in `cavity_3d.py` it no longer includes the four top edges. A lid velocity at the corners carried fluid through the side walls in the corner elements, and the 2D example converged to the reference values at first order only; it now matches the spectral benchmark of Botella and Peyret (1998) at Re = 100. On the default 30 × 30 mesh the minimum of u_x on the vertical centreline was −0.2013 and is now −0.21404 (Botella and Peyret: −0.2140424). This changes the numbers of the example only; no library code changed. `solve_cavity` and `solve_cavity_3d` return `(mesh, layout, sol)` and take a `make_plot` argument (default `True`; with `False` they write no files), and `cavity_3d.py` runs without PyVista, which it needs only for the picture. ([#102])
- The mesh generators (`Mesh.gen_rectangle`, `gen_circle`, `gen_L`, `gen_cube`, `gen_sphere`, their hollow variants and the `tensormesh.dataset` functions behind them) write their cache file atomically: gmsh writes the mesh to a temporary file next to the cache file, which then replaces the cache file in one step, and the temporary file is removed if the write fails. Before, gmsh wrote the cache file in place, so a process that found it while another one was still writing it read a partial mesh, and a write that failed halfway left a truncated cache file that later calls read; two processes creating `.gmsh_cache/` at the same time could also fail with `FileExistsError`. `MeshGen.gen` writes the mesh to a new file in the system temporary directory instead of `./tmp.msh` (`cache_path` now defaults to `None`) and removes it also when the build fails: two builds in one directory overwrote and deleted each other's file, and a failed build left `tmp.msh` behind. The generators and `MeshGen.gen` also end their gmsh session when they fail: the session stayed open, and since gmsh keeps one session per process, its options (mesh sizes, element order, ...) applied to every later mesh in the process. ([#106])
- TensorMesh works with gmsh 5. gmsh 5 writes `.msh` files in revision 4.2 of the MSH format by default, which meshio (5.3.5, the latest release) cannot read, so with gmsh 5 installed every mesh generator (`Mesh.gen_rectangle`, `gen_circle`, `gen_L`, `gen_cube`, `gen_sphere`, their hollow variants) and `MeshGen.gen` failed in `meshio.read` with `ValueError: string or file could not be read to its end due to unmatched data` or `IndexError: index 0 is out of bounds for axis 0 with size 0`. The generators, `MeshGen` and the examples that build their mesh with gmsh now set the gmsh option `Mesh.MshFileVersion` to 4.1, the revision that gmsh 4 writes. The `gmsh<5` requirement, added after 0.3.0 as a stopgap, is removed. A cache file written by gmsh 5 before this change is still in revision 4.2 and still fails: delete `.gmsh_cache/`. `Mesh.read` of a revision 4.2 file from another source fails in the same way until meshio reads that revision ([meshio#1615](https://github.com/nschloe/meshio/issues/1615)); the user guide shows how to write such a file in revision 4.1. ([#113])
- A fresh install of 0.3.0 in which pip resolves gmsh 5 and meshio 5.3.5 is broken: the first mesh that TensorMesh generates fails in `meshio.read`, with `ValueError: string or file could not be read to its end due to unmatched data` (the rectangle of `python -m tensormesh.verify_install`) or, for some meshes, `IndexError: index 0 is out of bounds for axis 0 with size 0`. A fresh install of 0.3.1 works with gmsh 5. ([#113])

## [0.3.0] - 2026-11-21

### Added

- Exodus II mesh I/O. `Mesh.read` and `Mesh.save` handle `.e`, `.exo`, `.ex2`, `.exii`, `.gen` and `.g` files (or `file_format="exodus"`) through `tensormesh.mesh.exodus.read_exodus` / `write_exodus`, and keep the element-block ids (`cell_data["block_id"]`), node sets and side sets. Needs netCDF4: `pip install "tensormesh-fem[exodus]"`. Contributed by Max Nezdyur. ([#61])
- `Mesh.point_sets` and `Mesh.side_sets`, named sets of points and of `(cell, local facet)` pairs, with `register_point_set`, `register_side_set`, `point_set_mask` and `side_set_mask`. The `point_sets` of meshio meshes are kept as well. ([#61])
- `FacetAssembler.from_mesh(boundary_mask=...)` takes the name of a side set or of a point set, or a side-set mapping. A side set selects exactly its facets, interior ones included, which a node mask cannot do. ([#61])
- Quadrature rules of any order. Line rules above 7 points and triangle and tetrahedron rules above degree 7 are generated as Gauss–Jacobi conical products; quadrilateral, hexahedron, prism, pyramid and facet rules build on them. Contributed by Fabian Rohner. ([#72])
- `quadrature_data` argument of `ElementAssembler.__call__`, `ElementAssembler.energy` and `NodeAssembler.__call__`: tensors of shape `[n_element, n_quadrature, ...]` whose value at the current quadrature point reaches `forward` by name (consistent tangents, stresses, history variables). A key that repeats a `point_data`, `element_data` or `scalar_data` key, or a built-in name such as `u` or `x`, raises `ValueError`. ([#70])
- Facet integrands of `FacetAssembler` and `FacetBilinearAssembler` can take `n`, the outward unit normal at the facet quadrature point, also available as `Transformation.facet_normal`. A `point_data` key named `n` takes precedence. ([#69])
- `BlochReducer.reduce_rhs(b, k)` reduces a load vector to the master DOFs, and `BlochReducer.reduce_mask(mask)` maps a full-DOF mask onto the reduced DOFs. ([#65])
- `tensormesh.element.PyramidBasisFns`, the rational basis of the pyramid, with the `map` / `grad` interface of `Polynomials`. ([#64])
- Example and gallery page: Helmholtz scattering with exact Dirichlet-to-Neumann boundary conditions, for circular scatterers and for periodic slabs and walls (`examples/wave/helmholtz_dtn/`). Contributed by Yu Gao. ([#57], [#65])
- Example and gallery page: phase-field fracture of a single-edge-notched specimen with AT1 or AT2 damage, solved with `torch_sla.vi_solve` (`examples/solid/phase_field_fracture/`). ([#66])
- Example and gallery page: J2 plasticity of a thick-walled cylinder, solved by Newton's method with the consistent tangent (`examples/solid/plasticity_cylinder/`). ([#71])

### Changed

- **Breaking:** `quadrature_order`, and `order` in `Element.get_quadrature` / `get_facet_quadrature`, is the polynomial degree the rule integrates exactly on every shape. It used to count Gauss points per direction on lines, quadrilaterals, hexahedra and pyramids and in the height of prisms. On those shapes, and on the edge and quadrilateral facets of any cell, an order of 3 or more now selects `order // 2 + 1` points per direction instead of `order` (3 → 2, 4 → 3, 5 → 3, 6 → 4, 7 → 4), so integrals and the shape of per-quadrature-point data change. A point count `n` of the old convention is order `2 * n - 1` now. Triangle and tetrahedron rules and the default order 2 are unchanged. ([#73], [#78])
- `Mesh.read` on an Exodus file uses the new reader instead of meshio's. It always converts the connectivity to TensorMesh node ordering and ignores `reorder`. ([#61])
- `MixedElementAssembler.from_mesh` no longer rejects a default quadrature degree above 7, so fields of order 4 and higher work without an explicit `quadrature_order`. ([#72])
- An invalid quadrature order raises `ValueError` instead of `AssertionError`, and NumPy integers are accepted. ([#72])
- **Breaking:** torch-sla ≥ 0.4.0 is required (was ≥ 0.3.0), also by the `cudss`, `pyamg` and `gpu` extras and by `requirements.txt`. ([#67])
- An assembly call over all quadrature points (`batch_size=-1`, the `ElementAssembler` default) caches the shape gradients and `JxW` on the `Transformation`, and later calls reuse them instead of inverting every element Jacobian again. The cache stays in memory between calls. Chunked calls (`batch_size > 0`, the `NodeAssembler` default) cache nothing, as before. ([#68])
- Element Jacobians up to 3×3 are inverted in closed form. A degenerate element (zero Jacobian determinant) now raises `ValueError`. ([#68])

### Fixed

- **Breaking:** tetrahedron quadrature at orders 5, 6 and 7 was exact only to degrees 4, 5 and 6. These orders now use 15, 24 and 64 points (14, 15 and 24 before), so results on tetrahedra and the shape of per-quadrature-point data change at these orders. ([#72])
- **Breaking:** pyramid elements (`pyramid`, `pyramid14`) use the conforming rational space of Bergot, Cohen & Duruflé (2010) instead of a non-conforming polynomial space, and the pyramid quadrature weights now include the Jacobian of the collapsed-cube map. Without it every non-constant integrand was wrong (∫z dV came out as 1/6, exact value 1/12). Results on meshes with pyramid cells change. The number of quadrature points does not. `Pyramid.get_basis_fns` returns a `PyramidBasisFns` instead of a `Polynomials`. ([#64])
- **Breaking:** `FacetAssembler` and `FacetBilinearAssembler`, and with them `robin_operator` and `port_source`, integrate a facet only if a single cell references it and all of its nodes are in the boundary mask. An interior facet whose nodes are all flagged, such as the diagonal of a corner cell or a chord of a curved boundary, was integrated once from each side and is now skipped, so boundary integrals on such meshes change (perimeter of a 4×4 triangulated unit square: 5.414 before, 4 now). ([#69])
- **Breaking:** `Element.get_outwards_facet_normal` returns outward reference normals. It returned inward ones. ([#69])
- **Breaking:** facet quadrature is built in the dtype of the points instead of float32, which had limited float64 facet integrals to a relative accuracy of about 1e-7. Float64 boundary integrals change at that level. ([#69])
- **Breaking:** assemblers honour new `points` after the geometry has been cached. Before, `ElementAssembler` after an `energy()` call, `FacetAssembler` from its second call on, and a compiled `NodeAssembler` returned the result for the old coordinates. ([#68])
- With points that require grad, a second `backward` through an assembler no longer fails with "Trying to backward through the graph a second time", and new points are no longer ignored. ([#68])
- `FacetAssembler` runs on prism and pyramid cells. That path raised an error before. ([#69])
- `FacetAssembler.from_elements` no longer overwrites the entries of the caller's connectivity dict. ([#69])
- `ElementAssembler.energy` with `batch_size > 0` and per-quadrature-point `element_data` no longer fails with a shape error. ([#70])
- `plot_3d` evaluates basis functions only inside the reference element. Plots of tetrahedra, prisms and pyramids showed values outside it. ([#64])
- Test suite: the quadrature weight-sum tests compare float64 sums. `tests/quadrature/test_quad.py::test_sum[3]` failed on aarch64. ([#63])
- Test suite: `test_implicit_euler_with_bc_cuda` compares the two CUDA solves at the accuracy of the iterative solver instead of 1e-12. It failed on GPUs without cuDSS. ([#79])

## [0.2.1] - 2026-09-28

### Added

- `Mesh.topological_boundary_mask()` detects boundary nodes by facet incidence. `mesh.boundary_mask` falls back to it on imported meshes. ([#58])
- `is_inner_boundary` / `is_outer_boundary` masks on the hollow generators. ([#58])
- `Mesh.check_node_ordering`, run by the `Mesh` constructor. ([#58])
- `BufferDict` supports `in` and iteration over keys. ([#58])
- Fifteen Colab notebooks that cover the example gallery, linked from the README and the docs. ([#52], [#53], [#54], [#55])

### Changed

- **Breaking:** loading an order ≥ 2 Gmsh/VTK mesh without `reorder=True` raises `ValueError` instead of assembling a wrong geometry map without notice. A `.vtu` written by `mesh.save` is VTK-ordered, so read it back with `reorder=True`. ([#58])
- **Breaking:** the per-side generator masks (`is_left_boundary`, …) are tolerance predicates restricted to the boundary. An interior node that happened to sit on such a coordinate is no longer flagged. ([#58])

### Fixed

- Nodes that gmsh places one ulp off a curved boundary were missing from `is_boundary` (`gen_circle`: 7 of 53 at order 1, 16 of 106 at order 2), and their Dirichlet condition was dropped without notice. ([#58])
- `gen_hollow_rectangle` and `gen_hollow_circle` always raised `Unknown model face`, `gen_hollow_cube` returned a stale cached mesh, and `gen_sphere(order=2)` was never reordered. ([#58])
- `layout_signature` stays stable across vector reassembly, so one `Condenser` can be reused across time steps and Picard iterations. ([#51])

## [0.2.0] - 2026-07-22

### Added

- `MixedElementAssembler`: multi-field block systems written as one scalar integrand over fields declared with `Field(...)`. `assembler.layout` (`BlockLayout`) provides boundary masks, `split` / `cat` and `prolong` / `restrict`, and `assemble_vector` builds load vectors. Field order is independent of mesh order, so Taylor–Hood P2–P1 runs on linear Gmsh meshes. ([#38])
- `BlochReducer`: Bloch–Floquet periodic boundary conditions, with three phononic-crystal examples validated against COMSOL. Contributed by Nicolas Cayuela. ([#36])
- `tensormesh.distributed`: `DistributedMesh` partitioning (RCB, spectral, METIS), the `@distributed` assembler decorator, `DSparseMatrix` and `Condenser` dispatch, for multi-GPU runs under `torchrun`. Contributed by walkerchi.
- Open-domain wave operators: `FacetBilinearAssembler` for boundary bilinear forms, `cartesian_pml` with `AnisotropicLaplaceElementAssembler` / `ScaledMassElementAssembler`, and `robin_operator` / `port_source`, with four examples. Contributed by Nicolas Cayuela. ([#39])
- `DruckerPragerPlasticity` and the `FrictionalMaterial` presets are public API, with geomechanics examples (kilickursat). Allen–Cahn convex–concave splitting example (MariusZeinhofer).
- Complex dtypes are supported from assembly through condensation to the solve, with a Helmholtz example.
- The `[pyamg]` extra. `[gpu]` now installs cuDSS and PyAMG.
- User-guide chapters on mixed assembly and distributed FEM, and gallery chapters on phononic crystals, open-domain waves, modal analysis and Taylor–Hood Stokes, in English and Chinese.

### Changed

- **Breaking:** torch-sla ≥ 0.3.0 is required.
- The fluid examples use Taylor–Hood elements instead of stabilized P1–P1.

### Removed

- **Breaking:** the `[cupy]` extra, because torch-sla dropped its CuPy backend. Use the default CPU stack, `[cudss]`, `[pyamg]` or `[gpu]`.

### Fixed

- `MeshGen.remove_sphere` no longer hangs on spheres smaller than the mesh size. ([#47])

## [0.1.1] - 2026-05-26

### Fixed

- `import tensormesh` no longer leaves a broken gmsh `LazyLoader` stub in `sys.modules`. The stub caused `'_LazyModule' object has no attribute 'initialize'` on Python 3.12 with gmsh 4.15 (for example on Colab), which broke mesh generation and `python -m tensormesh.verify_install`.

## [0.1.0] - 2026-05-23

First public release, as `tensormesh-fem` on PyPI (import name `tensormesh`).

### Added

- Tensorized assembly ([TensorGalerkin](https://arxiv.org/abs/2602.05052)) of weak forms written in Python, with eager execution and autograd through assembly and solve, on CPU and GPU.
- Triangle, quadrilateral, tetrahedron, hexahedron, pyramid and prism elements, mesh generators, and Gmsh and VTKHDF5 I/O.
- Linear, nonlinear and eigenvalue solves through torch-sla (SciPy, native PyTorch, CuPy and cuDSS backends). The `[gpu]` extra installs CuPy and cuDSS.
- Boundary conditions and time integration.
- `python -m tensormesh.verify_install` to check an installation.

[Unreleased]: https://github.com/camlab-ethz/TensorMesh/compare/v0.3.1...HEAD
[0.3.1]: https://github.com/camlab-ethz/TensorMesh/releases/tag/v0.3.1
[0.3.0]: https://github.com/camlab-ethz/TensorMesh/releases/tag/v0.3.0
[0.2.1]: https://github.com/camlab-ethz/TensorMesh/releases/tag/v0.2.1
[0.2.0]: https://github.com/camlab-ethz/TensorMesh/releases/tag/v0.2.0
[0.1.1]: https://github.com/camlab-ethz/TensorMesh/releases/tag/v0.1.1
[0.1.0]: https://github.com/camlab-ethz/TensorMesh/releases/tag/v0.1.0

[#36]: https://github.com/camlab-ethz/TensorMesh/pull/36
[#38]: https://github.com/camlab-ethz/TensorMesh/pull/38
[#39]: https://github.com/camlab-ethz/TensorMesh/pull/39
[#47]: https://github.com/camlab-ethz/TensorMesh/pull/47
[#51]: https://github.com/camlab-ethz/TensorMesh/pull/51
[#52]: https://github.com/camlab-ethz/TensorMesh/pull/52
[#53]: https://github.com/camlab-ethz/TensorMesh/pull/53
[#54]: https://github.com/camlab-ethz/TensorMesh/pull/54
[#55]: https://github.com/camlab-ethz/TensorMesh/pull/55
[#57]: https://github.com/camlab-ethz/TensorMesh/pull/57
[#58]: https://github.com/camlab-ethz/TensorMesh/pull/58
[#61]: https://github.com/camlab-ethz/TensorMesh/pull/61
[#63]: https://github.com/camlab-ethz/TensorMesh/pull/63
[#64]: https://github.com/camlab-ethz/TensorMesh/pull/64
[#65]: https://github.com/camlab-ethz/TensorMesh/pull/65
[#66]: https://github.com/camlab-ethz/TensorMesh/pull/66
[#67]: https://github.com/camlab-ethz/TensorMesh/pull/67
[#68]: https://github.com/camlab-ethz/TensorMesh/pull/68
[#69]: https://github.com/camlab-ethz/TensorMesh/pull/69
[#70]: https://github.com/camlab-ethz/TensorMesh/pull/70
[#71]: https://github.com/camlab-ethz/TensorMesh/pull/71
[#72]: https://github.com/camlab-ethz/TensorMesh/pull/72
[#73]: https://github.com/camlab-ethz/TensorMesh/discussions/73
[#78]: https://github.com/camlab-ethz/TensorMesh/pull/78
[#79]: https://github.com/camlab-ethz/TensorMesh/pull/79
[#83]: https://github.com/camlab-ethz/TensorMesh/pull/83
[#85]: https://github.com/camlab-ethz/TensorMesh/pull/85
[#92]: https://github.com/camlab-ethz/TensorMesh/pull/92
[#94]: https://github.com/camlab-ethz/TensorMesh/pull/94
[#96]: https://github.com/camlab-ethz/TensorMesh/pull/96
[#102]: https://github.com/camlab-ethz/TensorMesh/pull/102
[#106]: https://github.com/camlab-ethz/TensorMesh/pull/106
[#110]: https://github.com/camlab-ethz/TensorMesh/pull/110
[#113]: https://github.com/camlab-ethz/TensorMesh/pull/113
