Verify Install
==============

A self-contained smoke test that confirms TensorMesh, ``torch-sla``, and
your PyTorch build are wired up correctly. The script:

* prints the core versions (TensorMesh, PyTorch, torch-sla, CUDA),
* solves a tiny Poisson problem on the **CPU** (always),
* repeats the solve on the **GPU** if CUDA is available, and
* reports the ``torch-sla`` sparse-solver backends available on your
  machine.

The checker ships with the package, so after installing just run
``python -m tensormesh.verify_install`` — there is no file to save. Total
runtime is a couple of seconds; the full source is reproduced below for
reference.


The script
----------

.. code-block:: python

   """Verify a TensorMesh install: print the core versions, solve a tiny
   Poisson problem on CPU (and on GPU if available), and report the
   torch-sla sparse-solver backends available on this machine.

   Exits with status 1, without the final line, when the relative error of
   a Poisson solve is not finite or above MAX_RELATIVE_ERROR."""

   import inspect
   import math
   import os
   import sys
   import tempfile
   import time

   import torch
   import torch_sla
   import tensormesh

   # The mesh of the check gives a relative error of about 1.2e-2.
   MAX_RELATIVE_ERROR = 0.05


   def unit_square_mesh():
       """The mesh of Mesh.gen_rectangle(chara_length=0.1), made in a gmsh
       session that reads no gmsh configuration files and written to a
       temporary directory, so that neither the user's gmsh options nor a
       mesh cached in the working directory can change it. If gmsh is
       already initialized in this process, it raises RuntimeError and
       leaves that session as it is (gmsh 4.9.4 and later; older bindings
       cannot tell). With gmsh 4.12.0 and later it keeps the SIGINT handler
       of the process. It must not run while another thread uses gmsh."""
       import gmsh
       from tensormesh import Mesh

       # gmsh.isInitialized exists from gmsh 4.9.4 on; without it the check goes on
       is_initialized = getattr(gmsh, "isInitialized", lambda: False)
       # interruptible=False (gmsh 4.12.0 on): keep the process's SIGINT handler (gmsh.finalize() does not restore it)
       options = {"interruptible": False} if "interruptible" in inspect.signature(gmsh.initialize).parameters else {}
       with tempfile.TemporaryDirectory() as tmp:
           path = os.path.join(tmp, "unit_square.msh")
           # the check directly before gmsh.initialize, which reuses an open session with only a warning
           if is_initialized():
               raise RuntimeError("the install check needs a process without an open Gmsh session, and gmsh is "
                                  "initialized in this one; run python -m tensormesh.verify_install instead")
           gmsh.initialize(readConfigFiles=False, **options)
           try:
               gmsh.option.setNumber("General.Terminal", 0)
               gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)  # readable by meshio
               gmsh.option.setNumber("Mesh.ElementOrder", 1)
               square = gmsh.model.occ.addRectangle(0, 0, 0, 1, 1)
               gmsh.model.occ.synchronize()
               gmsh.model.mesh.setSize(gmsh.model.getEntities(0), 0.1)
               boundary = gmsh.model.getBoundary([(2, square)], oriented=False)
               gmsh.model.addPhysicalGroup(1, [tag for _, tag in boundary])
               gmsh.model.addPhysicalGroup(2, [square])
               gmsh.model.mesh.generate(2)
               gmsh.write(path)
           finally:
               gmsh.finalize()
           return Mesh.from_file(path, reorder=True)


   def solve_poisson(device):
       from tensormesh import ElementAssembler, NodeAssembler, Condenser

       mesh = unit_square_mesh().to(device)

       class Laplace(ElementAssembler):
           def forward(self, gradu, gradv):
               return gradu @ gradv

       class Source(NodeAssembler):
           def forward(self, v, f):
               return f * v

       x, y = mesh.points[:, 0], mesh.points[:, 1]
       f_vals = 2 * math.pi**2 * torch.sin(math.pi * x) * torch.sin(math.pi * y)

       K = Laplace.from_mesh(mesh)()
       b = Source.from_mesh(mesh)(point_data={"f": f_vals})

       cond = Condenser(mesh.boundary_mask)
       K_, b_ = cond(K, b)
       u = cond.recover(K_.solve(b_))

       u_exact = torch.sin(math.pi * x) * torch.sin(math.pi * y)
       return float((u - u_exact).norm() / u_exact.norm())


   def check_poisson(label, device):
       t0 = time.perf_counter()
       err = solve_poisson(device)
       ok = math.isfinite(err) and err <= MAX_RELATIVE_ERROR
       print(f"[{label}] Poisson 2D ... {'OK' if ok else 'FAILED'}   L2 error = {err:.3e}   "
             f"{time.perf_counter() - t0:.2f} s")
       return ok


   def main():
       print("TensorMesh smoke test")
       print("=" * 40)
       print(f"tensormesh : {tensormesh.__version__}")
       print(f"torch      : {torch.__version__}")
       print(f"torch-sla  : {torch_sla.__version__}")
       print(f"cuda       : {torch.version.cuda or 'not available'}")
       print()

       ok = check_poisson("CPU ", "cpu")

       if torch.cuda.is_available():
           ok = check_poisson("CUDA", "cuda") and ok
       else:
           print("[CUDA] not available, skipping GPU test")

       print()
       # Every sparse-solver backend is provided by torch-sla; let it report them.
       torch_sla.show_backends()

       print()
       if not ok:
           print(f"FAILED: a Poisson L2 error is not finite or above {MAX_RELATIVE_ERROR}.", file=sys.stderr)
           sys.exit(1)
       print("All required checks passed.")


   if __name__ == "__main__":
       main()


Expected output
---------------

On a CUDA machine (a Linux box with an NVIDIA GPU and a CUDA-enabled
PyTorch build), you should see something close to:

.. code-block:: text

   TensorMesh smoke test
   ========================================
   tensormesh : 0.3.0
   torch      : 2.10.0+cu128
   torch-sla  : 0.5.2
   cuda       : 12.8

   [CPU ] Poisson 2D ... OK   L2 error = 1.185e-02   0.05 s
   [CUDA] Poisson 2D ... OK   L2 error = 1.185e-02   0.88 s

   torch-sla backend status (CUDA: available)
     scipy      [CPU]           available
     pytorch    [CPU/CUDA]      available
     cudss      [CUDA]          available
     pyamg      [CPU]           available
     amgx       [CUDA]          not available — pip install torch-sla[amgx]
     strumpack  [CPU/CUDA/ROCm] not available — pip install torch-strumpack

   All required checks passed.

On a CPU-only machine (e.g. a macOS / Linux laptop) the ``cuda`` line
reads ``not available``, the ``[CUDA]`` solve is skipped, and the
backend-table header reads ``(CUDA: not available)`` with the CUDA-only
backends listed as optional extras to install.

The exact L2 error depends on the mesh, but should be on the order of
:math:`10^{-2}` — anything more than a few percent indicates a numerical
problem. The script then fails: when an error is not finite or above
``MAX_RELATIVE_ERROR`` (0.05), its line reads ``FAILED`` instead of ``OK``,
the final line is not printed and the exit status is 1.

.. note::

   **Why is the GPU run sometimes *slower* than the CPU run?**
   The smoke-test mesh is intentionally tiny (:math:`\sim` 100 DOFs). At
   this scale, the CUDA solve is dominated by one-time overheads —
   context creation, JIT kernel compilation, host↔device transfers, and
   ``cuSPARSE``/``cuSOLVER`` workspace allocation — rather than by
   actual floating-point work. The first GPU call also pays for CUDA
   driver initialization. Run a real-sized problem
   (:math:`\geq 10^4`–:math:`10^5` DOFs) to see the GPU pull ahead;
   see :doc:`../performance/index` for benchmarks.

.. note::

   **Which solver does ``A.solve(b)`` actually use by default?**
   ``SparseMatrix.solve`` is inherited from ``torch_sla.SparseTensor``
   and called with ``backend="auto"``, ``method="auto"``. torch-sla's
   auto-selector then picks the backend from the device, the problem
   size and the installed backends, and the method from the properties
   it detects in the matrix:

   * **CPU** → SciPy / **SuperLU** (``backend="scipy"``, ``method="lu"``) —
     a direct factorization, fast and machine-precision for the sizes
     reachable on CPU.
   * **CUDA, DOF ≤ 2M** → **cuDSS** if available (``method="cholesky"``
     for a matrix detected as SPD, ``ldlt`` for one detected as
     symmetric, ``lu`` otherwise); without cuDSS, the PyTorch-native
     iterative solvers of the next item.
   * **CUDA, DOF > 2M** → PyTorch-native iterative solver
     (``backend="pytorch"``, ``method="cg"`` for a matrix detected as
     SPD, ``bicgstab`` otherwise) with Jacobi preconditioning, to stay
     within GPU memory.

   torch-sla's SPD test (Gershgorin circles) is fast but only
   sufficient: an SPD matrix, such as the Poisson matrix of the smoke
   test, can fail it and is then solved as a symmetric or a general one.
   Which method runs therefore depends on the matrix properties torch-sla
   detects and on the backends available. To pick a solver explicitly,
   pass ``backend=...`` / ``method=...`` to ``solve`` — see
   :doc:`../user_guide/linear_solvers`.

Every sparse-solver backend is provided by ``torch-sla`` — TensorMesh
adds none of its own. Backends reported as ``not available`` are not a
failure; they are optional ``torch-sla`` extras you can install when you
need them:

* **scipy** ``[CPU]`` — SciPy / SuperLU direct and iterative solvers; the
  default CPU path, always available.
* **pytorch** ``[CPU/CUDA]`` — torch-native Krylov solvers (CG, BiCGStab,
  GMRES, MINRES, LSQR, LSMR), always available, device-agnostic (incl.
  AMD ROCm) and fully autograd-friendly.
* **cudss** ``[CUDA]`` — NVIDIA cuDSS, the fastest GPU direct solver
  (``pip install torch-sla[cudss]``).
* **pyamg** ``[CPU]`` — algebraic multigrid
  (``pip install torch-sla[pyamg]``).
* **strumpack** ``[CPU/CUDA/ROCm]`` / **amgx** ``[CUDA]`` — compiled
  native backends (portable multifrontal direct / NVIDIA AmgX); prebuilt
  wheels on torch-sla's GitHub Releases, not PyPI.

Run ``torch_sla.show_backends()`` at any time to re-check status. See
:doc:`../user_guide/linear_solvers` for guidance on choosing among them.


Troubleshooting
---------------

**``ModuleNotFoundError: No module named 'tensormesh'``** — the package
isn't installed in the active Python environment. Re-check
:doc:`installation`.

**``ModuleNotFoundError: No module named 'torch_sla'``** — install it
with ``pip install "torch-sla>=0.5.2"``. torch-sla is a hard,
import-time dependency: :mod:`tensormesh.sparse` refuses to import
without it, and every sparse-solver backend is provided through it.

**No** ``[CPU ] Poisson 2D`` **line after the versions** — that line is
printed when the CPU solve has returned, which takes well under a second
on a working install. The check downloads nothing: on every run it
meshes its unit square with gmsh in a temporary directory, and it leaves
no files behind. If the solve does not return, open an issue at
`github.com/camlab-ethz/TensorMesh/issues
<https://github.com/camlab-ethz/TensorMesh/issues>`_ with the output
printed so far.

**``L2 error`` ≫ ``1e-2``** — likely an issue with the mesh or PyTorch
build. Open an issue at
`github.com/camlab-ethz/TensorMesh/issues
<https://github.com/camlab-ethz/TensorMesh/issues>`_ with the full output
of this script.
