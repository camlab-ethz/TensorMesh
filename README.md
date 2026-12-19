<p align="center">
  <img src="https://raw.githubusercontent.com/camlab-ethz/TensorMesh/main/assets/logo.png" alt="TensorMesh" width="600"/>
</p>

<p align="center">
  <strong>A fast, differentiable, JIT-free, debugging-friendly finite element library for PyTorch.</strong>
</p>

<p align="center">
  <a href="https://docs.tensor-mesh.com/">Documentation</a> &nbsp;|&nbsp;
  <a href="#installation">Installation</a> &nbsp;|&nbsp;
  <a href="#quickstart">Quickstart</a> &nbsp;|&nbsp;
  <a href="#examples">Examples</a> &nbsp;|&nbsp;
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <a href="https://pypi.org/project/tensormesh-fem/"><img src="https://img.shields.io/pypi/v/tensormesh-fem?color=blue" alt="PyPI version"/></a>
  <a href="https://pypi.org/project/tensormesh-fem/"><img src="https://img.shields.io/pypi/pyversions/tensormesh-fem" alt="Python versions"/></a>
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch 2.0+"/>
  <a href="https://github.com/camlab-ethz/TensorMesh/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="License: Apache-2.0"/></a>
  <a href="https://docs.tensor-mesh.com/"><img src="https://github.com/camlab-ethz/TensorMesh/actions/workflows/docs.yml/badge.svg" alt="Documentation"/></a>
  <a href="https://github.com/camlab-ethz/TensorMesh/tree/main/notebooks"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Run examples in Colab"/></a>
</p>

---

TensorMesh is a finite element method (FEM) library built natively on PyTorch.
It is designed to solve partial differential equations (PDEs) with the
ergonomics of modern deep learning frameworks — automatic differentiation,
GPU acceleration, eager execution — without sacrificing the rigour of
classical FEM. Custom weak forms are written in pure Python; the library
takes care of tensorized assembly, sparse linear algebra, boundary
conditions, and time integration.

## Core strengths

- **GPU-native & differentiable.** Built on PyTorch from the ground up. Moving an entire FEM workflow to the GPU takes a single line of code — every downstream assembly, solve, and gradient inherits the device automatically, with no separate backend or data-marshalling step. Native autograd flows seamlessly through assembly and solve, enabling end-to-end differentiable PDE pipelines.
- **High-performance tensorized assembly.** A fully tensorized Map-Reduce algorithm powered by [TensorGalerkin](https://arxiv.org/abs/2602.05052), which fuses element-wise operations into monolithic GPU kernels, eliminating Python-level loops and delivering order-of-magnitude speedups over CPU-based FEM stacks.
- **JIT-free & debugging-friendly.** Eager execution with no compilation overhead. Dynamic meshes, adaptive refinement, and interactive workflows just work — no recompilation latency, no opaque traces.
- **Comprehensive element & mesh support.** Triangular, tetrahedral, pyramid, and prismatic elements with automated mesh generation for common geometries and seamless Gmsh / VTK / VTKHDF / Exodus II I/O (with node sets and side sets; time series, partitions and quadrature-point data in one VTKHDF file). Multi-field mixed assembly (e.g. LBB-stable Taylor-Hood Stokes) declares each field's order independently of the mesh — quadratic spaces are generated topologically even on linear meshes.
- **Flexible Solvers.** Powered by [torch-sla](https://www.torchsla.com/), our companion library for differentiable sparse linear algebra. Linear, nonlinear, and eigenvalue solvers run across multiple backends on CPU and GPU, with full autograd support, batched solves, and distributed multi-GPU scaling.
- **Pythonic API.** Custom weak forms in pure Python — no separate DSL, no form compiler. If you can write PyTorch, you can write FEM.

## Installation

**Requirements:** Python ≥ 3.10, PyTorch ≥ 2.0.

```bash
pip install tensormesh-fem             # CPU stack (SciPy + PyTorch Krylov)
pip install "tensormesh-fem[gpu]"      # + all PyPI solver backends (cuDSS + PyAMG)
```

The base install ships the CPU sparse stack via
[torch-sla](https://www.torchsla.com/) — SciPy direct/iterative plus a
device-agnostic native-PyTorch Krylov backend that already runs on
CUDA/ROCm. If you only want one extra backend, use `[cudss]` or `[pyamg]`
instead:

```bash
pip install "tensormesh-fem[cudss]"    # NVIDIA cuDSS (fastest GPU direct)
pip install "tensormesh-fem[pyamg]"    # PyAMG algebraic multigrid
```

Two more backends — STRUMPACK (portable direct, CPU/CUDA/ROCm) and NVIDIA
AmgX — ship as prebuilt wheels on
[torch-sla's GitHub Releases](https://github.com/sparsexlab/torch-sla),
not PyPI. The quotes are needed because `[...]` is a shell glob character.

<details>
<summary>Install from source (for development)</summary>

```bash
git clone https://github.com/camlab-ethz/TensorMesh.git
cd TensorMesh
pip install -e ".[test]"
```
</details>

After installing, sanity-check the install:

```bash
python -m tensormesh.verify_install
```

To see which sparse-solver backends are usable on your machine — and a
one-line install hint for any that are not — run:

```python
import torch_sla
torch_sla.show_backends()
```

## Quickstart

Solve $-\Delta u = f$ on the unit square with homogeneous Dirichlet
boundary conditions, where $f(x, y) = 2\pi^2\sin(\pi x)\sin(\pi y)$ so
the exact solution is $u(x, y) = \sin(\pi x)\sin(\pi y)$:

```python
import math
import torch
from tensormesh import ElementAssembler, NodeAssembler, Mesh, Condenser

# 1. Generate a triangular mesh of the unit square.
mesh = Mesh.gen_rectangle(chara_length=0.05)

# 2. Stiffness weak form:  a(u, v) = ∫ ∇u · ∇v dΩ
class LaplaceAssembler(ElementAssembler):
    def forward(self, gradu, gradv):
        return gradu @ gradv

# 3. Load weak form:  l(v) = ∫ f v dΩ
class SourceAssembler(NodeAssembler):
    def forward(self, v, f):
        return f * v

# 4. Source term, evaluated at every mesh node.
x, y = mesh.points[:, 0], mesh.points[:, 1]
f_vals = 2 * math.pi**2 * torch.sin(math.pi * x) * torch.sin(math.pi * y)

# 5. Assemble the stiffness matrix and load vector.
K = LaplaceAssembler.from_mesh(mesh)()
b = SourceAssembler.from_mesh(mesh)(point_data={"f": f_vals})

# 6. Apply Dirichlet BCs by static condensation, then solve.
condenser = Condenser(mesh.boundary_mask)
K_, b_ = condenser(K, b)
u_ = K_.solve(b_, verbose = True)
u = condenser.recover(u_)

# 7. Compare against the analytical solution.
u_exact = torch.sin(math.pi * x) * torch.sin(math.pi * y)
print(f"L2 error: {(u - u_exact).norm() / u_exact.norm():.3e}")
```

```
[torch-sla] solve: n=431, nnz=2859, dtype=float64, device=cpu, symmetric=True, spd=False, backend=scipy, method=lu
L2 error: 3.135e-03
```

The workflow is **Mesh → Assembler → SparseMatrix → Condenser → Solve**.
Move everything to GPU with a single `mesh = mesh.cuda()`; enable
gradients with `mesh.points.requires_grad_(True)` and the same script
becomes an inverse problem.

See the full walkthrough in the
[Quickstart](https://docs.tensor-mesh.com/getting_started/quickstart.html).

## Examples

A small selection from the
[example gallery](https://docs.tensor-mesh.com/example_gallery/index.html).
**Nothing to install** — these run in your browser as
[Colab notebooks](https://github.com/camlab-ethz/TensorMesh/tree/main/notebooks):

<table>
  <tr>
    <td><a href="https://colab.research.google.com/github/camlab-ethz/TensorMesh/blob/main/notebooks/basics.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"/></a></td>
    <td><b>Basics</b> — elements, basis functions, meshes</td>
    <td><a href="https://colab.research.google.com/github/camlab-ethz/TensorMesh/blob/main/notebooks/poisson.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"/></a></td>
    <td><b>Poisson</b> — the full pipeline in 25 lines</td>
  </tr>
  <tr>
    <td><a href="https://colab.research.google.com/github/camlab-ethz/TensorMesh/blob/main/notebooks/poisson_h_adaptivity.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"/></a></td>
    <td><b>h-adaptivity</b> — solve → estimate → mark → remesh</td>
    <td><a href="https://colab.research.google.com/github/camlab-ethz/TensorMesh/blob/main/notebooks/helmholtz.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"/></a></td>
    <td><b>Helmholtz</b> — complex-valued FEM end to end</td>
  </tr>
  <tr>
    <td><a href="https://colab.research.google.com/github/camlab-ethz/TensorMesh/blob/main/notebooks/stokes_taylor_hood.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"/></a></td>
    <td><b>Stokes</b> — Taylor-Hood mixed elements + convergence</td>
    <td><a href="https://colab.research.google.com/github/camlab-ethz/TensorMesh/blob/main/notebooks/cavity.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"/></a></td>
    <td><b>Lid-driven cavity</b> — steady Navier-Stokes</td>
  </tr>
  <tr>
    <td><a href="https://colab.research.google.com/github/camlab-ethz/TensorMesh/blob/main/notebooks/flow_obstacles.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"/></a></td>
    <td><b>Flow past obstacles</b> — CSG meshing + Picard iteration</td>
    <td><a href="https://colab.research.google.com/github/camlab-ethz/TensorMesh/blob/main/notebooks/coefficient_identification.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"/></a></td>
    <td><b>Inverse design</b> — autograd <i>through</i> the FEM solve</td>
  </tr>
  <tr>
    <td><a href="https://colab.research.google.com/github/camlab-ethz/TensorMesh/blob/main/notebooks/poisson_galerkin.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"/></a></td>
    <td><b>Physics-informed learning</b> — train on the Galerkin residual</td>
    <td><a href="https://colab.research.google.com/github/camlab-ethz/TensorMesh/blob/main/notebooks/poisson_3d.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"/></a></td>
    <td><b>3D Poisson</b> — the same weak form on tetrahedra</td>
  </tr>
  <tr>
    <td><a href="https://colab.research.google.com/github/camlab-ethz/TensorMesh/blob/main/notebooks/cantilever_beam.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"/></a></td>
    <td><b>Cantilever beam</b> — 3D linear elasticity</td>
    <td><a href="https://colab.research.google.com/github/camlab-ethz/TensorMesh/blob/main/notebooks/hyperelastic_beam.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"/></a></td>
    <td><b>Hyperelastic beam</b> — large deformation, energy minimisation</td>
  </tr>
  <tr>
    <td><a href="https://colab.research.google.com/github/camlab-ethz/TensorMesh/blob/main/notebooks/heat.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"/></a></td>
    <td><b>Heat equation</b> — implicit stepping, animated</td>
    <td><a href="https://colab.research.google.com/github/camlab-ethz/TensorMesh/blob/main/notebooks/wave.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"/></a></td>
    <td><b>Wave equation</b> — explicit stepping + energy conservation</td>
  </tr>
  <tr>
    <td><a href="https://colab.research.google.com/github/camlab-ethz/TensorMesh/blob/main/notebooks/allen_cahn.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"/></a></td>
    <td><b>Allen-Cahn</b> — phase field, a Newton solve every step</td>
    <td colspan="2"></td>
  </tr>
</table>

<table>
  <tr>
    <td align="center" width="25%">
      <img src="https://raw.githubusercontent.com/camlab-ethz/TensorMesh/main/assets/poisson_3d_half_from_cut.png" alt="3D Poisson" width="100%"/><br/>
      <sub><b>3D Poisson</b> — tetrahedral mesh, cut view of the scalar field.</sub>
    </td>
    <td align="center" width="25%">
      <img src="https://raw.githubusercontent.com/camlab-ethz/TensorMesh/main/assets/Allen-Cahn.gif" alt="Allen–Cahn phase field" width="100%"/><br/>
      <sub><b>Allen–Cahn phase field</b> — nonlinear time evolution with Newton iteration per step.</sub>
    </td>
    <td align="center" width="25%">
      <img src="https://raw.githubusercontent.com/camlab-ethz/TensorMesh/main/assets/wave.gif" alt="2D wave equation" width="100%"/><br/>
      <sub><b>Wave equation</b> — explicit central-difference time integration.</sub>
    </td>
    <td align="center" width="25%">
      <img src="https://raw.githubusercontent.com/camlab-ethz/TensorMesh/main/assets/hyperelastic_rubber.png" alt="Hyperelastic rubber" width="100%"/><br/>
      <sub><b>Hyperelastic rubber</b> — large-deformation solid mechanics with a Newton solver.</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="25%">
      <img src="https://raw.githubusercontent.com/camlab-ethz/TensorMesh/main/assets/cavity_results.png" alt="Lid-driven cavity flow" width="100%"/><br/>
      <sub><b>Lid-driven cavity</b> — incompressible Navier–Stokes; velocity field and streamlines.</sub>
    </td>
    <td align="center" width="25%">
      <img src="https://raw.githubusercontent.com/camlab-ethz/TensorMesh/main/assets/magnetostatic_field.png" alt="Magnetostatic field" width="100%"/><br/>
      <sub><b>Magnetostatics</b> — 3D magnetic field around a current-carrying wire (stabilized nodal curl-curl).</sub>
    </td>
    <td align="center" width="25%">
      <img src="https://raw.githubusercontent.com/camlab-ethz/TensorMesh/main/assets/tensormesh_optimization.gif" alt="Topology optimization" width="100%"/><br/>
      <sub><b>Topology optimization</b> — compliance minimization via the Optimality Criteria method.</sub>
    </td>
    <td align="center" width="25%">
      <img src="https://raw.githubusercontent.com/camlab-ethz/TensorMesh/main/assets/poisson_galerkin_loss.png" alt="Physics-informed Galerkin training" width="100%"/><br/>
      <sub><b>Physics-informed learning</b> — a network trained to minimize the assembled Galerkin residual.</sub>
    </td>
  </tr>
</table>

| Category | Path | Description |
|---|---|---|
| **Basics** | [`examples/basics/`](https://github.com/camlab-ethz/TensorMesh/tree/main/examples/basics) | Mesh visualization, basis functions, element gallery |
| **Poisson** | [`examples/poisson/`](https://github.com/camlab-ethz/TensorMesh/tree/main/examples/poisson) | 2D / 3D Poisson, batched RHS, h-adaptivity |
| **Diffusion** | [`examples/diffusion/`](https://github.com/camlab-ethz/TensorMesh/tree/main/examples/diffusion) | Heat equation, Allen-Cahn phase field |
| **Wave** | [`examples/wave/`](https://github.com/camlab-ethz/TensorMesh/tree/main/examples/wave) | Wave equation; Helmholtz; phononic-crystal band structures (Bloch-Floquet); open-domain acoustics/photonics with PML + plane-wave ports; waveguide mode analysis |
| **Solid** | [`examples/solid/`](https://github.com/camlab-ethz/TensorMesh/tree/main/examples/solid) | Cantilever beam, hyperelasticity, contact, plasticity, vibration modes + FRF |
| **Fluid** | [`examples/fluid/`](https://github.com/camlab-ethz/TensorMesh/tree/main/examples/fluid) | Taylor-Hood mixed elements throughout: Stokes convergence study, lid-driven cavity, cylinder flow, flow past obstacles, Rayleigh-Bénard, Taylor-Green |
| **Magnetostatics** | [`examples/maxwell/`](https://github.com/camlab-ethz/TensorMesh/tree/main/examples/maxwell) | 3D Maxwell: magnetic field around a current-carrying wire via a stabilized nodal curl-curl formulation |
| **Inverse design** | [`examples/inverse_design/`](https://github.com/camlab-ethz/TensorMesh/tree/main/examples/inverse_design) | Coefficient-field identification and density-based topology optimization, all via autograd |
| **Physics-informed** | [`examples/physics_informed/`](https://github.com/camlab-ethz/TensorMesh/tree/main/examples/physics_informed) | Train a neural network to minimize the assembled Galerkin residual |
| **Dataset** | [`examples/dataset/`](https://github.com/camlab-ethz/TensorMesh/tree/main/examples/dataset) | Batch dataset generation for ML (heat, wave, Poisson) |
| **Distributed** | [`examples/distributed/`](https://github.com/camlab-ethz/TensorMesh/tree/main/examples/distributed) | Multi-GPU Poisson via `torchrun` (partitioned assembly + distributed solve), graph coloring, partitioning, benchmarks |

## Feature comparison

| Feature                       | FEniCS | scikit-fem | JAX-FEM | torch-fem | **TensorMesh** |
| :---                          | :---:  | :---:      | :---:   | :---:     | :---:          |
| Custom weak forms (Pythonic)  | ⚠️     | ✅         | ❌      | ❌        | ✅             |
| Easy install                  | ❌     | ✅         | ⚠️      | ✅        | ✅             |
| Easy debug                    | ❌     | ✅         | ❌      | ✅        | ✅             |
| Easy I/O                      | ❌     | ❌         | ❌      | ❌        | ✅             |
| Large meshes                  | ✅     | ✅         | ❌      | ❌        | ✅             |
| GPU support                   | ✅     | ❌         | ✅      | ✅        | ✅             |
| Efficiency                    | ✅     | ❌         | ✅      | ⚠️        | ✅             |
| End-to-end autograd           | ⚠️     | ❌         | ✅      | ✅        | ✅             |
| Deep-learning integration     | ❌     | ❌         | ⚠️      | ✅        | ✅             |
| Maturity                      | ✅     | ✅         | ⚠️      | ⚠️        | ⚠️             |

> **Custom Weak Forms (Pythonic)** — user-defined bilinear / linear forms
> directly in Python, without a separate DSL such as UFL.
> **End-to-End Autograd** — gradients flow natively through the entire
> pipeline; FEniCS supports this via the external `dolfin-adjoint` package.
> **Maturity** — reflects project age, ecosystem size, and production
> deployments.

## Architecture

The core workflow: **Mesh → Assembler → SparseMatrix → Condenser → Solve**.

| Module                       | Description |
| ---                          | --- |
| `tensormesh.mesh`            | Mesh data structure; built-in generators (`gen_rectangle`, `gen_circle`, `gen_cube`, `gen_L`, …); Gmsh / VTK / VTKHDF / Exodus II I/O |
| `tensormesh.element`         | Shape functions, quadrature rules, element transformations (geometric order 1–4) |
| `tensormesh.assemble`        | `ElementAssembler`, `NodeAssembler`, `FacetAssembler`, `FacetBilinearAssembler` for matrix, vector, and boundary-matrix assembly; `MixedElementAssembler` for multi-field block systems (Taylor-Hood, generalized order pairs) |
| `tensormesh.sparse`          | `SparseMatrix` (subclass of `torch_sla.SparseTensor`); linear & nonlinear sparse solves via torch-sla backends (SciPy / native PyTorch Krylov / cuDSS / STRUMPACK / PyAMG / AmgX) |
| `tensormesh.operator`        | `Condenser` for Dirichlet boundary conditions via static condensation; `BlochReducer` for Bloch-Floquet periodic BCs; `robin_operator` / `port_source` wave boundary operators |
| `tensormesh.ode`             | Time integrators: explicit / implicit Euler, midpoint, Runge–Kutta |
| `tensormesh.dataset`         | Parametric PDE dataset generation (Poisson, Heat, Wave, linear elasticity) |
| `tensormesh.visualization`   | Matplotlib and PyVista plotting backends |
| `tensormesh.functional`      | Tensor utilities for FEM (elasticity, Voigt notation, common ops) |
| `tensormesh.material`        | Material property definitions for solid mechanics |
| `tensormesh.optimizer`       | Optimization algorithms (e.g. OC for topology optimization) |

## Documentation

Full documentation, including a user guide, an example gallery, the API
reference, and performance benchmarks, lives at
[**docs.tensor-mesh.com**](https://docs.tensor-mesh.com/).

Key entry points:

- [Getting started](https://docs.tensor-mesh.com/getting_started/index.html) — installation, quickstart, and an install smoke-test.
- [User guide](https://docs.tensor-mesh.com/user_guide/index.html) — meshes, weak forms, mixed assembly, boundary conditions, linear solvers, time integration, differentiability, distributed FEM.
- [Example gallery](https://docs.tensor-mesh.com/example_gallery/index.html) — runnable examples from Poisson to Navier–Stokes and topology optimization.
- [API reference](https://docs.tensor-mesh.com/api/index.html) — module-by-module signatures and docstrings.
- [Performance](https://docs.tensor-mesh.com/performance/index.html) — benchmarks against FEniCS / Firedrake / MFEM / scikit-fem / JAX-FEM / torch-fem.

## Community

- [Discord](https://discord.gg/EC9kbHSnrx) — real-time chat, help channels, and showcase.
- [GitHub Discussions](https://github.com/camlab-ethz/TensorMesh/discussions) — announcements, Q&A, ideas & RFCs.
- [GitHub Issues](https://github.com/camlab-ethz/TensorMesh/issues) — bug reports and feature requests.
- Email to Shizheng Wen at [shizheng.wen@sam.math.ethz.ch](mailto:shizheng.wen@sam.math.ethz.ch) — collaborations and partnerships.

## Changelog

[`CHANGELOG.md`](https://github.com/camlab-ethz/TensorMesh/blob/main/CHANGELOG.md)
lists the changes in each release and on `main` since the last one.
Lines marked **Breaking** change numerical results, quadrature point
counts, a dependency floor or a public name.

## Contributing

Contributions are welcome — see [`CONTRIBUTING.md`](https://github.com/camlab-ethz/TensorMesh/blob/main/CONTRIBUTING.md) for the
development setup, test workflow, documentation build, and PR conventions.

## Citation

TensorMesh is the FEM solver component of the **TensorGalerkin** framework.
If you use TensorMesh in your research, please cite the TensorGalerkin paper:

```bibtex
@article{wen2026tensorgalerkin,
  title   = {Learning, Solving and Optimizing PDEs with {TensorGalerkin}:
             an Efficient High-Performance Galerkin Assembly Algorithm},
  author  = {Wen, Shizheng and Chi, Mingyuan and Yu, Tianwei and
             Moseley, Ben and Michelis, Mike Yan and Ren, Pu and
             Sun, Hao and Mishra, Siddhartha},
  journal = {arXiv preprint arXiv:2602.05052},
  year    = {2026}
}
```

If your work also relies on `torch-sla` (TensorMesh's solver backend),
please additionally cite:

```bibtex
@article{chi2026torchsla,
  title   = {torch-sla: Differentiable Sparse Linear Algebra with Adjoint
             Solvers and Sparse Tensor Parallelism for PyTorch},
  author  = {Chi, Mingyuan and Wen, Shizheng},
  journal = {arXiv preprint arXiv:2601.13994},
  year    = {2026}
}
```


## Acknowledgements

<p align="center">
  <a href="https://camlab.ethz.ch/"><img src="https://raw.githubusercontent.com/camlab-ethz/TensorMesh/main/assets/affiliations/CAMLab_logo.png" alt="CAMLab — ETH Zürich" height="60"/></a>
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://ai.ethz.ch/"><img src="https://raw.githubusercontent.com/camlab-ethz/TensorMesh/main/assets/affiliations/eth_ai_center_logo.png" alt="ETH AI Center" height="60"/></a>
  &nbsp;&nbsp;&nbsp;
  <a href="https://ethz.ch/"><img src="https://raw.githubusercontent.com/camlab-ethz/TensorMesh/main/assets/affiliations/eth-logo-pos.png" alt="ETH Zürich" height="60"/></a>
</p>
