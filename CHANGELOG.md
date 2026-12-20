# Changelog

User-visible changes to TensorMesh (PyPI `tensormesh-fem`), newest first.
The layout follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/):
each release groups its lines under Added, Changed, Fixed and Removed.

A line that starts with **Breaking** changes numerical results, quadrature
point counts, a dependency floor or a public name. Read those lines before
upgrading.

## [Unreleased]

### Added

- `tensormesh.mesh.MeshEntities` (experimental), cached as `Mesh.entities`: the vertices, edges, faces and facets of a triangle or tetrahedron mesh of any order, with the entities of every cell, the cells on both sides of every facet and the orientation codes of each cell relative to its entities, computed from the connectivity alone. ([#84])
- `tensormesh.space` (experimental subpackage): `FunctionSpace` numbers the degrees of freedom of an element family on a triangle or tetrahedron mesh of any order from `Mesh.entities`, orients shared edges and faces through sorted reference frames and interpolates functions, and `SpaceEvaluator` turns batched, real or complex DOF vectors into values and gradients, curls or divergences at the quadrature points, differentiably and without assembling a matrix. Ships `"Lagrange"`, `"DG"` (degree 0 and up) and the lowest-order Nédélec (`"N1curl"`) and Raviart–Thomas (`"RT"`) elements; other families plug in through `ElementFamily` and `register_family`. ([#86])
- `tensormesh.space.TraceEvaluator` (experimental), built by `FunctionSpace.trace(facets)`: the values and gradients, curls or divergences of a DOF vector on either side of a set of facets, interior and boundary ones mixed, at quadrature points that match from both sides also on curved cells, with the facet weights, the unit normals from the minus to the plus side and their orientation relative to the canonical facet normal; batched, real or complex, and differentiable in the DOF vector and in the points. `cells(side)` and `cell_dofs(side)` give the cell on each side and its DOFs for scattering, and `basis(..., derivative=False)`, also on `SpaceEvaluator`, returns the value table alone. ([#87])
- `tensormesh.space.SpaceAssembler` (experimental), with `SpaceField` and `SpaceLayout`: assembles volume integrals of bilinear forms into a `SparseMatrix` and of linear forms into a vector over any combination of function spaces on one mesh (curl-curl and mass of `"N1curl"`, mixed `"RT"` × `"DG"` systems, Lagrange fields with `components`), real or complex and differentiable in the data and the points. `forward` is one scalar integrand per quadrature point and basis pair, blocks are extracted by one-hot evaluation, bilinearity is probed at the first call with each integrand, cells can be processed in chunks (`batch_size`), the sparsity pattern is cached so that one `Condenser` serves repeated assemblies, and `layout.boundary_mask` / `layout.cat` give essential conditions for every family. With Lagrange spaces it reproduces the matrices of `ElementAssembler` and `MixedElementAssembler`. ([#88])
- `tensormesh.space.SpaceFacetAssembler` (experimental): the boundary-facet counterpart of `SpaceAssembler`, for absorbing, impedance and port conditions of `"N1curl"` problems, pressure data of mixed `"RT"` × `"DG"` problems and Robin, Neumann and Nitsche terms. The integrand takes the traces of the fields from the cell behind each facet, their derivatives, the unit outward normal `n` and data per facet, per quadrature point, at the nodes or on other spaces; facets are selected as in `FunctionSpace.boundary_dofs` (all boundary facets, a side set, a mask or ids), `from_assembler` shares the spaces and the numbering of a volume assembler, and `like=K` returns the matrix on the row and column tensors of `K`, so that `K + B` keeps the `layout_signature` of `K` and a `Condenser` built on `K`. Real or complex, chunked over facets and differentiable in the data and the points; with Lagrange spaces it reproduces `FacetBilinearAssembler` and `FacetAssembler`. ([#89])
- Time-harmonic electromagnetics in `tensormesh.space` (experimental): the ready-made forms `CurlCurl`, `VectorMass`, `TimeHarmonicMaxwell`, `TangentialMass` and `FacetLoad` for `"N1curl"` spaces, whose static integrands also serve as `func=`, the tangential trace `tangential(n, E)`, and `WavePort`, which drives a port with a given real mode profile, absorbs that mode and reads out its amplitude (S-parameters), differentiably in the field, the material data and the points; `rectangular_te` gives the `TE_mn` profiles of a rectangular cross-section. Example: S-parameters of a WR-90 waveguide, empty and with a dielectric plug, against the analytic values, differentiated with respect to the permittivity through the solve (`examples/maxwell/waveguide_sparams.py`). ([#90])
- `tensormesh.dg` (experimental subpackage, imported as `import tensormesh.dg`): discontinuous Galerkin residuals of systems of conservation laws on `"DG"` spaces over straight or curved triangles and tetrahedra. A `ConservationLaw` subclass writes the flux, the wave-speed bound, the source and the boundary states or fluxes as plain batched tensor functions and gets the residual with numerical fluxes on interior facets (Rusanov by default) and boundary groups, the block-diagonal mass matrix and its inverse, `rhs`, `L2` projection, integrals, errors and a time-step estimate, batched over leading dimensions of the state and differentiable in the state, in the parameters and in the mesh points. Ships `LinearAdvection` and `CompressibleEuler` (Rusanov and HLLC fluxes, walls and exterior states), with an isentropic-vortex convergence example (`examples/fluid/dg_euler/`). Its building block is the new (experimental) `load` of `SpaceEvaluator` and `TraceEvaluator`, the transpose of evaluation: data at the quadrature points tested with every basis function, for every family, without forming mapped basis tables. ([#91])
- `tensormesh.ode.SSPRK3` (the strong-stability-preserving scheme of Shu and Osher) and `tensormesh.ode.RK4`, with tableaux in `float64` and an optional right-hand side `f(t, u)`. `ExplicitRungeKutta.step` now accepts states of any shape (it accepted 1-D states only) and combines the stages out of place, so a step is differentiable, also twice, with respect to the state, the time step and the parameters of the right-hand side; results for 1-D states are unchanged up to round-off. ([#91])
- Nédélec elements of the first kind (`"N1curl"`) and Raviart–Thomas elements (`"RT"`) of degrees 2 to 4 in `tensormesh.space` (experimental), on straight and curved triangles and tetrahedra: their DOFs are moments against orthonormal polynomial bases on edges, faces and cells, and the assemblers, `WavePort`, `load`, the evaluators and interpolation work with them unchanged; degree 1 is unchanged. Above degree 1 pass `quadrature_order = 2 * degree` to `FunctionSpace.evaluator` and `trace`, and `batch_size` to assemblies on large tetrahedral meshes. The waveguide example takes a `degree` argument (`--degree`). ([#93])
- Periodic meshes: `Mesh.make_periodic(*translations, tol=None)` identifies the corner points of the sides that the translations map onto each other (matched with a KD-tree in `O(n log n)` whatever `tol`; triangles of any order, tetrahedra up to order 4), checks that the glued facets are translates of each other and caches the entities of the quotient, in which every glued facet is an interior facet (`Mesh.entities.periodic_facets`); `Mesh.identify_points(image)` stores an identification given as a map of point ids, without reading coordinates, and `Mesh.periodic_image` returns it. Invalid gluings (a periodic direction less than three cells wide, overlapping cells, identified points that no chain of glued facets relates) raise `ValueError` and leave the mesh unchanged; copies, pickling, `clone` and `torch.save(mesh)` keep the identification, which is not part of `state_dict()` nor of mesh files. The `"DG"`, `"N1curl"` and `"RT"` spaces of `tensormesh.space` and the laws of `tensormesh.dg` work on periodic meshes without a change of interface (a `"Lagrange"` space raises `NotImplementedError`), and the isentropic-vortex example runs in a periodic box (`run(..., periodic=True)`, `--periodic`). ([#97])
- Viscous fluxes in `tensormesh.dg` (experimental), discretised by the second scheme of Bassi and Rebay (BR2): a `ConservationLaw` that writes `viscous_flux(u, grad_u, x, t)` (and, as needed, `viscous_boundary_state`, `boundary_viscous_flux` for Neumann or Robin data, and `diffusivity`) gets the liftings of the jumps, the viscous cell and facet terms in `residual` and `rhs`, `lifted_gradient` (the gradient with the lifting, for dissipation rates and enstrophy) and a diffusive bound in `time_step`, on straight or curved triangles and tetrahedra of degree 1 and up, batched and differentiable in the state, the parameters and the points like the inviscid terms; laws without a viscous flux are unchanged. `from_space` takes the penalty `viscous_penalty` (default `D + 2`). `LinearAdvection` takes a `diffusion` (with a zero velocity, the heat equation), and the new `CompressibleNavierStokes` adds constant viscosity and heat conduction to `CompressibleEuler`, with no-slip adiabatic or isothermal walls, also moving ones (`CompressibleNavierStokes.wall`), exterior states and HLLC by default, with examples on periodic meshes: compressible Couette flow (convergence) and the Taylor–Green vortex (kinetic energy and dissipation) in `examples/fluid/dg_navier_stokes/`. ([#99])
- Shock capturing in `tensormesh.dg` (experimental), without limiters: `ArtificialViscosity`, given to any `ConservationLaw` of degree 1 and up as `from_space(..., shock_capturing=...)` or assigned to `law.shock_capturing`, adds a viscosity `ε_K ∇u` constant per cell on every component. A smoothness sensor (the share of the top-degree modes in the modal energy of an indicator: a component, the density, pressure or `ρ p` of `CompressibleEuler`, or a callable) switches it on through a smooth ramp; it is scaled with the local wave speed and `h / p`, spread to the neighbouring cells, and discretised by the BR2 machinery with the interior facets only, so it passes nothing through the boundary and conserves mass, momentum and energy. The residual stays differentiable almost everywhere, also twice, in the state, the points and the parameters of the viscosity (`strength`, `threshold`, `width`, `threshold_offset`); `time_step` includes the artificial viscosity, and `law.sensor(u)` and `law.viscosity(u)` return the sensor and the viscosity per cell. Smooth flows on resolved meshes are not touched (zero viscosity: the results of the law without shock capturing). Example: Sod's shock tube on a strip of triangles against the exact solution (`examples/fluid/dg_euler/sod.py`). ([#100])
- Multi-mode wave ports in `tensormesh.space` (experimental): `MultiModeWavePort` terminates every listed mode of a port with its own modal admittance (`TE` and `TM`, `γ = iβ/μr` and `ik0²εr/β`), instead of the one admittance of `WavePort` for the whole tangential trace, so that obstacles close to a port no longer reflect the higher modes they excite; the unlisted remainder is terminated with `remainder` (default 0, a natural boundary; `"first"`, a number, a tensor or a callable). The port launches and reads the `T`-orthonormal discrete modes of an equilibrated Löwdin orthonormalisation of the projected profiles (`columns`, `gram`, `profile_norms`), with the rim of the port inferred from all listed profiles, differentiably in the points (also at degenerate modes), `k0` and the port medium; `apply`, `source` and `amplitudes` act matrix-free. `PortSystem` assembles the bordered complex symmetric system of one or more such ports on index tensors built once (one `Condenser` for a sweep), stays accurate at the resonances of the volume operator, and returns the S-parameters of all modes of all ports from one solve with a matrix right-hand side (`sparameters`), reciprocal and, with a zero or real remainder, unitary on the propagating modes to round-off. `rectangular_modes` lists the `TE` and `TM` modes (`PortMode`) of a rectangular cross-section by cut-off. With one mode and `remainder="first"` the S-parameters are those of `WavePort`. ([#103])
- `tensormesh.mesh.structured_box`: triangle and tetrahedron meshes of boxes built from connectivity alone (Kuhn simplices on a rectilinear grid given by cell counts or a cell size, with extra grid planes and box cutouts such as steps, irises and posts, clipped to the box), with side sets `xmin` … `zmax` and one per cutout, identical on every platform; `box_cells` selects the cells in a box (material regions) and `plane_facets` the facets on a coordinate plane. The waveguide example's `box_mesh` is built with it and returns the same mesh. ([#103])
- API reference page for `tensormesh.space` (function spaces and evaluators, element families, assemblers, the electromagnetic forms and the wave ports, `WavePort`, `MultiModeWavePort` and `PortSystem` included); the docstrings it renders have their cross-references fixed. ([#104])
- Numerical port modes in `tensormesh.space` (experimental): `port_modes(mesh, facets, k0, ...)` computes the guided modes of any planar cross-section of a waveguide port, inhomogeneous (`eps`, `mu` per tetrahedron), lossy, with interior conductors (`pec=`) or symmetry walls (`natural=`), by the eigenproblem of Lee, Sun and Cendes on the port's own discrete trace space (2-D `"N1curl"` and `"Lagrange"` spaces whose DOFs are the 3-D field's trace DOFs, degrees 1 to 4), and returns them as `PortModes`: propagation constants (backward waves and complex modes included), Rayleigh admittances, kinds (`TE`, `TM`, `TEM`, hybrid), profiles and the biorthogonal pairs of DOF vectors and port functionals, with degenerate clusters and conjugate pairs kept whole. `MultiModeWavePort` takes `PortModes` in place of analytic modes and launches, terminates and reads those exact discrete modes (port term `R H⁻¹ Rᵀ` with their biorthogonality matrix `H = sym(Xᵀ R)`, source `2 R a`, amplitudes `H⁻¹ Rᵀ E`; a non-zero remainder through an oblique projection onto the listed modes), and `set_modes` replaces them for the next frequency of a sweep; `PortSystem` gives each port its own corner block and S-parameter norms, so systems that mix analytic and numerical ports stay reciprocal and, lossless, unitary. Gradients with respect to `k0`, the materials and the mesh points flow through simple listed modes (a custom backward that never divides by eigenvalue differences). ([#105])
- VTKHDF I/O (`tensormesh.mesh.vtkhdf`), the HDF5-based format of VTK and ParaView. `Mesh.save` and `Mesh.read` handle `.vtkhdf` files (or `file_format="vtkhdf"`) through `write_vtkhdf` / `read_vtkhdf`; such a file reads back as it was written, in TensorMesh node ordering, with boolean and complex arrays, 2-D coordinates, point sets, side sets and cell sets. Elements of order 1 and 2 are supported (not `pyramid14`). Needs h5py: `pip install "tensormesh-fem[vtkhdf]"`. ([#110])
- `VTKHDFWriter` writes a time series to one VTKHDF file: the mesh once, then the point, cell and field data of every `write_step`. A file is valid up to its last complete step, and `mode="a"` continues it; `locking=False` lets ParaView open a run in progress. `VTKHDFReader` reads steps and arrays one at a time (`point_data`, `cell_data`, `field_data`, `read_step`), also from `UnstructuredGrid` files written by VTK or ParaView. ([#110])
- Quadrature-point data in VTKHDF files: `VTKHDFWriter(..., quadrature=assembler)` and `write_step(..., quadrature_data=...)` store tensors of shape `[n_element, n_quadrature, ...]` on a cloud of the quadrature points, a second dataset of the file that ParaView shows next to the mesh. `VTKHDFReader.quadrature_data` returns them in the form the assemblers take, and `check_quadrature` raises when an assembler uses another quadrature rule than the file. `cell_average=True` also writes cell averages. ([#110])
- Partitioned VTKHDF files: `partition=` (cell labels, the submeshes of `partition_mesh`, or a `DistributedMesh`) writes the mesh as VTK partitions; the reader merges them back into the original mesh, and `read_pieces` returns them one by one. ([#110])

### Changed

- `WavePort` (experimental) normalises its read-out by the discrete mode its source launches. `WavePort.norm` is now `m_P = c_Fᵀ T_FF⁻¹ c_F`, the norm of the projection of the profile onto the tangential traces of the port's free DOFs (those on its facets that are not Dirichlet DOFs), assembled in float64 whatever the port's precision, computed by a sparse direct solve on the CPU and differentiable once in the points, and `amplitude` divides `E_F · c_F`, the port vector without the Dirichlet DOFs, by it; the analytic norm `∮ |n × e|²` it was before is the new `profile_norm`. A read-out by hand, `(E @ port.vector) / port.norm`, equals `amplitude(E)` only when `E` vanishes at the port's Dirichlet DOFs (as after a `Condenser` with zero values), since `vector`, the source, is not zero there. A face matrix that is not positive definite, also the singular one of a facet rule of too low an order, raises `ValueError`, and so does a facet rule with a negative weight (`quadrature_order` 3 or 7 on triangles), which the port refuses at construction. S-parameters read out with the port change by `O(δ)`, `δ = 1 − m_P / m`, of second order at degree 1 and fourth order at degree 2: on the meshes of the waveguide example `1 − |S21|` of the empty guide goes from 2.1e-2, 6.1e-3 and 1.4e-3 to 6.9e-4, 6.4e-5 and 3.8e-6 at degree 1 (`n` = 6, 12, 24) and from 2.2e-3, 5.9e-5 and 4.2e-6 to 1.5e-3, 2.9e-5 and 1.9e-6 at degree 2 (`n` = 3, 6, 12), and its lost power at degree 1 from 4.1e-2, 1.2e-2 and 2.8e-3 to 1.2e-3, 1.1e-4 and 6.5e-6 (the example's README is re-measured). The new keyword `dirichlet` gives the Dirichlet DOFs of the port's rim, as a boolean mask over the global DOFs (the `Condenser`'s), a side-set name or a sequence of names, or `False`; by default they are inferred from the profile, as the rim edges on which its tangential part vanishes, and a tensor profile on a 3-D port with rim edges then needs `dirichlet=`. A callable profile must take points of any leading shape, `x [..., D] → e [..., D]`: it is evaluated at `port.x` and, for the inference, once at points on the rim edges. `tensormesh.space` is experimental, so there is no deprecation path. ([#101])

### Fixed

- The README and the documentation front page listed VTKHDF among the supported file formats before the library could read or write it. ([#110])

- `Condenser` keeps the imaginary part of complex Dirichlet values and right-hand sides when the matrix, or in `condense_rhs` the right-hand side, is real: the condensed right-hand side is complex whenever an operand is complex, with the precision of the matrix, and `recover` returns a complex solution when the Dirichlet values are complex. Before, `__call__` and `condense_rhs` cast these values to a real dtype and overwrote the stored `dirichlet_value` with the truncated values, so the condensed right-hand side and the boundary values written by `recover` were wrong, and `recover` of a real solution raised an error. Results for real data are unchanged. A real `K_inner` cannot be solved against the complex `f_inner` directly (torch-sla requires equal dtypes): cast it first, `K_inner.to(dtype=f_inner.dtype).solve(f_inner)`. ([#83])
- `Condenser` no longer replaces the stored Dirichlet values by a copy cast to the dtype and device of the matrix or of the right-hand side: `__call__`, `condense_rhs` and `recover` each cast a local copy, and `cond.dirichlet_value` keeps the dtype and device it was given. Before, once a call had made that copy, in-place updates of the boundary-length tensor passed to the condenser (an optimiser stepping on boundary values, say) were ignored, a first call under `torch.no_grad()` cut the gradient with respect to the Dirichlet values for all later calls, and double-precision values used once with a single-precision matrix stayed rounded to single precision in later double-precision calls and in `recover`. `condense_rhs` also works with a right-hand side on another device than the matrix, and `recover` with a solution on another device than the stored values. ([#85])
- `Condenser` keeps the row and column index tensors of the matrix its layout was computed from, and its layout check, which compares `layout_signature` (the addresses and version counters of these tensors), also requires index tensors of the same shapes and strides, so the check no longer accepts a matrix with another sparsity pattern. Before, once that matrix (and its assembler) had been freed, the allocator could give the same addresses to the index tensors of another pattern with as many entries and the same shape, and two views of one tensor starting at the same address with other strides passed as well: the condenser applied its cached masks to the other matrix, a wrong condensed system without any error. Matrices on the same index tensors (the same matrix, `K + B` on the same index tensors, other values) are accepted as before. What stays alive, for the lifetime of the condenser, is the storage behind the two index tensors (all of it when they are views of a larger tensor), on the device they were created on: moving the condenser does not move it. For a matrix from an `ElementAssembler` or a `MixedElementAssembler` this is storage the assembler caches anyway; other sources (`FacetBilinearAssembler`, hand-built matrices) have no such cache. A copy (`copy.copy`, `copy.deepcopy`, pickling) holds no index tensors and no `layout_signature`, and computes its layout from the matrix of its first call; `update_dirichlet`, casts and moves of a shallow copy (`copy.copy`) no longer change the original. A `DSparseMatrix` is condensed with a layout recomputed at every call, so one condenser can condense the same or another distributed matrix repeatedly, where a second call usually failed the layout check before. ([#92])
- `BatchPoissonSolver.assemble_rhs` (`tensormesh.dataset.equation`) returns the rows of the load vector `M f` at the inner nodes, `[n_inner]` for one source and `[batch_size, n_inner]` for a batch (also for a batch of one), in the dtype of `M f`: the right-hand side that `solve` uses. It always raised before: it called a source-term assembler that the solver never creates (`AttributeError`), and it handed the stiffness matrix, already condensed in the constructor, back to the `Condenser`, which rejects it. ([#94])
- Importing `tensormesh` no longer warns about invalid escape sequences (a `SyntaxWarning` from Python 3.12 on, a `DeprecationWarning` before) in the docstrings of `ReduceProjector`, `SparseProjector`, `Element.element_to_facet` and `Polynomials`, and the array shapes in the `ReduceProjector` and `SparseProjector` documentation render as written: `\text` was read as a tab. ([#96])
- Lid-driven cavity example (`examples/fluid/cavity/`, `notebooks/cavity.ipynb`, gallery page): the moving lid no longer includes the two top corner nodes, which belong to the side walls and keep the no-slip value, and in `cavity_3d.py` it no longer includes the four top edges. A lid velocity at the corners carried fluid through the side walls in the corner elements, and the 2D example converged to the reference values at first order only; it now matches the spectral benchmark of Botella and Peyret (1998) at Re = 100. On the default 30 × 30 mesh the minimum of u_x on the vertical centreline was −0.2013 and is now −0.21404 (Botella and Peyret: −0.2140424). `solve_cavity` and `solve_cavity_3d` return `(mesh, layout, sol)` and take a `make_plot` argument (default `True`; with `False` they write no files), and `cavity_3d.py` runs without PyVista, which it needs only for the picture. ([#102])
- The mesh generators (`Mesh.gen_rectangle`, `gen_circle`, `gen_L`, `gen_cube`, `gen_sphere`, their hollow variants and the `tensormesh.dataset` functions behind them) write their cache file atomically: gmsh writes the mesh to a temporary file next to the cache file, which then replaces the cache file in one step, and the temporary file is removed if the write fails. Before, gmsh wrote the cache file in place, so a process that found it while another one was still writing it read a partial mesh, and a write that failed halfway left a truncated cache file that later calls read; two processes creating `.gmsh_cache/` at the same time could also fail with `FileExistsError`. `MeshGen.gen` writes the mesh to a new file in the system temporary directory instead of `./tmp.msh` (`cache_path` now defaults to `None`) and removes it also when the build fails: two builds in one directory overwrote and deleted each other's file, and a failed build left `tmp.msh` behind. The generators and `MeshGen.gen` also end their gmsh session when they fail: the session stayed open, and since gmsh keeps one session per process, its options (mesh sizes, element order, ...) applied to every later mesh in the process. ([#106])
- TensorMesh works with gmsh 5. gmsh 5 writes `.msh` files in revision 4.2 of the MSH format by default, which meshio (5.3.5, the latest release) cannot read, so with gmsh 5 installed every mesh generator (`Mesh.gen_rectangle`, `gen_circle`, `gen_L`, `gen_cube`, `gen_sphere`, their hollow variants) and `MeshGen.gen` failed in `meshio.read` with `ValueError: string or file could not be read to its end due to unmatched data` or `IndexError: index 0 is out of bounds for axis 0 with size 0`. The generators, `MeshGen` and the examples that build their mesh with gmsh now set the gmsh option `Mesh.MshFileVersion` to 4.1, the revision that gmsh 4 writes. The `gmsh<5` requirement, added after 0.3.0 as a stopgap, is removed. A cache file written by gmsh 5 before this change is still in revision 4.2 and still fails: delete `.gmsh_cache/`. `Mesh.read` of a revision 4.2 file from another source fails in the same way until meshio reads that revision ([meshio#1615](https://github.com/nschloe/meshio/issues/1615)); the user guide shows how to write such a file in revision 4.1. ([#113])
- `load_state_dict` of the laws of `tensormesh.dg` (experimental) restores the constants of the boundary groups (constant exterior states, wall velocities and temperatures) by the names of the groups. They are stored under the position of their group (`_condition_0`, `_wall_temperature_1`, …), so a law built with the same groups in another order loaded with every key matched and gave each group the constants of another one: on a unit square with DG1 and the left and right sides swapped, the right-hand side of the gas at rest changed by 15.97 for `CompressibleEuler` with Sod's states and by 280 for `CompressibleNavierStokes` with walls at temperatures 2 and 1. The `state_dict` now has the entry `_extra_state`, a `uint8` tensor of versioned JSON that describes the groups (their names in order, the kinds of their conditions, their facets and the keys of their constants), and a load raises `RuntimeError`, whatever `strict` and before anything of the law changes, when the groups differ in a name, a kind of condition or the facets, or are in another order while the law has state of its own that may belong to a group by position. A checkpoint saved before this change that holds constants of the groups loads only when it and the law have one boundary group each (with a `UserWarning`) and raises otherwise; `state_dict[prefix + "_extra_state"] = law.get_extra_state()` loads one known to have the law's groups in the law's order. ([#120])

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

[Unreleased]: https://github.com/camlab-ethz/TensorMesh/compare/v0.3.0...HEAD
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
[#84]: https://github.com/camlab-ethz/TensorMesh/pull/84
[#85]: https://github.com/camlab-ethz/TensorMesh/pull/85
[#86]: https://github.com/camlab-ethz/TensorMesh/pull/86
[#87]: https://github.com/camlab-ethz/TensorMesh/pull/87
[#88]: https://github.com/camlab-ethz/TensorMesh/pull/88
[#89]: https://github.com/camlab-ethz/TensorMesh/pull/89
[#90]: https://github.com/camlab-ethz/TensorMesh/pull/90
[#91]: https://github.com/camlab-ethz/TensorMesh/pull/91
[#92]: https://github.com/camlab-ethz/TensorMesh/pull/92
[#93]: https://github.com/camlab-ethz/TensorMesh/pull/93
[#94]: https://github.com/camlab-ethz/TensorMesh/pull/94
[#96]: https://github.com/camlab-ethz/TensorMesh/pull/96
[#97]: https://github.com/camlab-ethz/TensorMesh/pull/97
[#99]: https://github.com/camlab-ethz/TensorMesh/pull/99
[#100]: https://github.com/camlab-ethz/TensorMesh/pull/100
[#101]: https://github.com/camlab-ethz/TensorMesh/pull/101
[#102]: https://github.com/camlab-ethz/TensorMesh/pull/102
[#103]: https://github.com/camlab-ethz/TensorMesh/pull/103
[#104]: https://github.com/camlab-ethz/TensorMesh/pull/104
[#105]: https://github.com/camlab-ethz/TensorMesh/pull/105
[#106]: https://github.com/camlab-ethz/TensorMesh/pull/106
[#110]: https://github.com/camlab-ethz/TensorMesh/pull/110
[#113]: https://github.com/camlab-ethz/TensorMesh/pull/113
[#120]: https://github.com/camlab-ethz/TensorMesh/pull/120
