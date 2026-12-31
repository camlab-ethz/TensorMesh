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
