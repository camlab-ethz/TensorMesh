"""Iteration counts, time and memory of the auxiliary-space preconditioners AMS and ADS of ``tensormesh.space``.

Assembles the matrix ``A`` of the coercive H(curl) form ``(α curl u, curl v) + (β u, v)`` on ``"N1curl"`` k
(``--family N1curl``, AMS) or of the H(div) form ``(α div u, div v) + (β u, v)`` on ``"RT"`` k (``--family RT``,
ADS) on unstructured tetrahedral meshes of the unit cube (``Mesh.gen_cube`` with the characteristic lengths
``--h``), with the essential condition ``n × u = 0`` (``n · u = 0``) on the whole boundary, and solves
``A x = b`` for a random ``b`` (normal, seeded) with

* ``aux``: conjugate gradients preconditioned with ``AMS`` (``ADS``) with its defaults: a Chebyshev smoother of
  degree 2 and, for the auxiliary problems, ``solver="auto"`` (``--aux-solver`` overrides it);
* ``aux-exact``: the same with exact auxiliary solves (``solver="direct"``: SuperLU on the CPU, cuDSS on a GPU),
  which separates the preconditioner from the quality of the multigrid of the auxiliary problems;
* ``jacobi``: conjugate gradients preconditioned with the diagonal of ``A`` (the same iteration);
* ``direct``: a sparse factorization through torch-sla's ``SparseTensor.factorize`` (SciPy's SuperLU on the
  CPU, cuDSS on a GPU) and its triangular solves.

The iterations stop at ``||b - A x||_2 <= rtol ||b||_2`` (default ``1e-8``) from ``x = 0``. The coefficient
cases (``--cases``):

* ``beta=<value>``: ``α = 1`` and ``β = value`` everywhere;
* ``alpha-jump``: ``α = 1e6`` on the cells whose centroid lies in the inner cube ``(1/4, 3/4)^3``, ``1``
  elsewhere; ``β = 1``;
* ``beta-jump``: ``β = 1`` in the inner cube and ``1e-6`` elsewhere (a conductor in air); ``α = 1``.

Each mesh, degree, case and method runs in a fresh process. ``setup`` is the time of the preconditioner (the
maps, the auxiliary matrices and the multigrid hierarchies) or of the factorization, ``solve`` that of the
iteration or of the triangular solves, and the peak the memory of setup and solve above what the process
held once ``A`` and ``b`` were assembled: on a GPU the memory in use on the device, sampled every 2 ms (it
includes the memory of cuDSS and AmgX, which PyTorch's allocator does not see; ``torch_peak_MiB`` is
PyTorch's own, exact, and ``--report`` gives the larger of the two, since the sampling can miss a short
peak), on the CPU the high-water mark of the resident set size, reset before the setup (Linux). A
process that is killed (for example for lack of memory) or exceeds ``--timeout`` seconds is reported as such,
and the method is skipped on the finer meshes of the degree; a method that does not converge in
``--maxiter`` iterations is skipped on the finer meshes of the degree and case.

Usage::

    python auxiliary_study.py --family N1curl --h 0.4 0.2 0.1 0.05 --degrees 1 2 --cases beta=1 beta=1e-6
    python auxiliary_study.py --family RT --device cuda --methods aux direct --json ads.json
    python auxiliary_study.py --report ams_cpu.json ams_cuda.json      # the tables of the README, from the records
    python auxiliary_study.py --spectrum --h 0.2 0.1 --cases beta=1 alpha-jump beta-jump

``--spectrum`` prints the extreme eigenvalues of ``B A`` instead, for the cycle ``B`` of ``AMS`` (``ADS``) with exact
auxiliary solves, formed column by column as a dense matrix (small meshes only).
"""
import argparse
import json
import multiprocessing as mp
import os
import platform
import queue as queues
import resource
import sys
import threading
import time
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

import torch  # noqa: E402

JUMP = 1e6


def _status_bytes(field):
    with open("/proc/self/status") as handle:
        for line in handle:
            if line.startswith(field + ":"):
                return int(line.split()[1]) * 1024
    raise OSError(field)


def _reset_peak():
    """Reset the high-water mark of the resident set size (Linux); returns the resident set size."""
    with open("/proc/self/clear_refs", "w") as handle:
        handle.write("5")
    return _status_bytes("VmRSS")


def _peak():
    if os.path.exists("/proc/self/status"):
        return _status_bytes("VmHWM")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


class DevicePeak:
    """The peak of the memory in use on a GPU, sampled every few milliseconds with ``torch.cuda.mem_get_info``:
    it includes what cuDSS and AmgX allocate outside PyTorch's allocator."""

    def __init__(self, device, interval=0.002):
        self.device, self.interval = device, interval
        self.peak = self.used()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()

    def used(self):
        free, total = torch.cuda.mem_get_info(self.device)
        return total - free

    def _sample(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self.used())
            time.sleep(self.interval)

    def stop(self):
        self._stop.set()
        self._thread.join()
        return max(self.peak, self.used())


def cpu_name():
    try:
        with open("/proc/cpuinfo") as handle:
            for line in handle:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def mesh_path(cache, h):
    return os.path.join(cache, f"cube_h{h:g}.msh")


def coefficients(mesh, case, device):
    """``(α, β)`` per cell for a case name."""
    x = mesh.points.detach().cpu().double()[mesh.elements().cpu()].mean(dim=1)              # centroids
    inner = ((x > 0.25) & (x < 0.75)).all(dim=-1)
    one = torch.ones(inner.shape[0], dtype=torch.float64)
    if case.startswith("beta="):
        alpha, beta = one, one * float(case[5:])
    elif case == "alpha-jump":
        alpha, beta = torch.where(inner, JUMP * one, one), one
    elif case == "beta-jump":
        alpha, beta = one, torch.where(inner, one, one / JUMP)
    else:
        raise ValueError(f"unknown case {case!r}")
    return alpha.to(device), beta.to(device)


def system(family, degree, h, case, cache, device):
    """The space, the matrix on the DOFs off the boundary, and a random right-hand side."""
    from tensormesh import Condenser, Mesh
    from tensormesh.space import FunctionSpace, SpaceAssembler, SpaceField

    class CurlCurlMass(SpaceAssembler):
        fields = [SpaceField(trial="u", test="v")]

        def forward(self, curlu, curlv, u, v, alpha, beta):
            return alpha * (curlu * curlv).sum() + beta * (u * v).sum()

    class DivDivMass(SpaceAssembler):
        fields = [SpaceField(trial="u", test="v")]

        def forward(self, divu, divv, u, v, alpha, beta):
            return alpha * divu * divv + beta * (u * v).sum()

    mesh = Mesh.gen_cube(chara_length=h, cache_path=mesh_path(cache, h)).to(device=device, dtype=torch.float64)
    space = FunctionSpace(mesh, family, degree)
    alpha, beta = coefficients(mesh, case, device)
    form = CurlCurlMass if family == "N1curl" else DivDivMass
    nb = space.cell_dofs.shape[1]                          # chunks of cells: integrand values of about 1 GiB
    batch_size = max(256, 2 ** 27 // (64 * nb * nb))
    with torch.no_grad():
        K = form.from_spaces({"u": space})(element_data={"alpha": alpha, "beta": beta}, batch_size=batch_size)
        A, _ = Condenser(space.boundary_dofs().to(device))(K, torch.zeros(space.n_dofs, dtype=torch.float64,
                                                                           device=device))
    del K
    b = torch.randn(A.shape[0], dtype=torch.float64, generator=torch.Generator().manual_seed(0)).to(device)
    return mesh, space, A, b


def sum_components(preconditioner):
    """Sum the corrections of the components of ``Π`` in one step of the cycle (hypre's AMS cycle "01(3+4+5)10"),
    and of its inner cycle in ADS, instead of taking them in turn: the comparison of ``--summed``."""
    for cycle in (preconditioner, getattr(preconditioner, "inner", None)):
        if cycle is not None:
            steps = [step for step in cycle._steps if not step.startswith("Pi")]
            cycle._steps = steps + [tuple(step for step in cycle._steps if step.startswith("Pi"))]


def auxiliary_factory(name, options):
    """The auxiliary solver ``name`` (``amg`` or ``amgx``) with the options of ``--aux-options`` (JSON; a list of a
    name and a dict, such as PyAMG's ``CF``, becomes a tuple)."""
    from tensormesh.space.auxiliary import amg_solver, amgx_solver

    options = {key: tuple(value) if isinstance(value, list) else value for key, value in json.loads(options).items()}
    if name == "amgx":
        return amgx_solver(options)
    if name == "amg":
        return amg_solver(**options)
    raise ValueError(f"--aux-options needs --aux-solver amg or amgx, got {name!r}")


def run_case(spec, queue):
    """One mesh, degree, case and method in a fresh process; puts the record on the queue."""
    try:
        from tensormesh.space import ADS, AMS
        from tensormesh.space.auxiliary import _csr, _mv, _pcg

        device = torch.device(spec["device"])
        mesh, space, A, b = system(spec["family"], spec["degree"], spec["h"], spec["case"], spec["cache"], device)
        record = dict(spec, cells=mesh.entities.n_cell, dofs=int(A.shape[0]), nnz=int(A.nnz))
        _sync(device)
        if device.type == "cuda":
            torch.cuda.empty_cache()
            base = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            sampler = DevicePeak(device)
            device_base = sampler.peak
        else:
            try:
                base = _reset_peak()
            except OSError:
                base = _peak()
        method = spec["method"]
        start = time.perf_counter()
        if method in ("aux", "aux-exact"):
            solver = "direct" if method == "aux-exact" else spec["aux_solver"]
            if method == "aux" and spec.get("aux_options"):
                solver = auxiliary_factory(spec["aux_solver"], spec["aux_options"])
            preconditioner = (AMS if spec["family"] == "N1curl" else ADS)(
                A, space, essential=True, solver=solver, smoother=spec.get("smoother", "chebyshev"),
                sweeps=spec.get("sweeps", 2), vector=spec.get("vector", "components"))
            if spec.get("summed"):
                sum_components(preconditioner)
            _sync(device)
            middle = time.perf_counter()
            x, info = preconditioner.solve(b, rtol=spec["rtol"], maxiter=spec["maxiter"], return_info=True)
            used = preconditioner.auxiliary_solver
            record.update(iterations=info["iterations"], converged=info["converged"],
                          auxiliary=used if isinstance(used, str) else "callable",
                          setup_parts={key: round(value, 4) for key, value in preconditioner.timings.items()})
        elif method == "jacobi":
            values = A.values.detach()
            matrix = _csr(values, A.row_indices, A.col_indices, tuple(A.shape))
            diagonal = torch.zeros(A.shape[0], dtype=values.dtype, device=values.device)
            on = A.row_indices == A.col_indices
            diagonal.index_add_(0, A.row_indices[on], values[on])
            inverse = 1.0 / diagonal
            _sync(device)
            middle = time.perf_counter()
            out = _pcg(lambda v: _mv(matrix, v), b, lambda r: inverse * r, None, spec["rtol"], 0.0, spec["maxiter"])
            x = out["x"]
            record.update(iterations=out["iterations"], converged=out["converged"])
        elif method == "direct":
            factors = A.factorize(matrix_type="spd")
            _sync(device)
            middle = time.perf_counter()
            x = factors.solve(b)
            backend = str(getattr(factors, "backend", type(factors).__name__))
            record.update(iterations=None, converged=True, backend=backend)
        else:
            raise ValueError(f"unknown method {method!r}")
        _sync(device)
        end = time.perf_counter()
        if device.type == "cuda":
            peak = sampler.stop() - device_base
            record.update(torch_peak_MiB=max(torch.cuda.max_memory_allocated(device) - base, 0) / 2 ** 20)
        else:
            peak = _peak() - base
        matrix = _csr(A.values.detach(), A.row_indices, A.col_indices, tuple(A.shape))
        residual = float(torch.linalg.vector_norm(b - _mv(matrix, x.detach())) / torch.linalg.vector_norm(b))
        record.update(setup_s=middle - start, solve_s=end - middle, peak_MiB=max(peak, 0) / 2 ** 20,
                      residual=residual)
        queue.put(record)
    except Exception as error:                   # reported by the parent, which carries on with the next case
        frames = [frame for frame in traceback.extract_tb(error.__traceback__) if "tensormesh" in frame.filename]
        where = f" [{os.path.basename(frames[-1].filename)}:{frames[-1].lineno} in {frames[-1].name}]" if frames else ""
        queue.put(f"{type(error).__name__}: {str(error).splitlines()[0][:160]}{where}")


def wait_for(process, queue, timeout, poll=5.0):
    """The record that ``process`` puts on ``queue``; an error message if it exits without one (killed, for
    example for lack of memory) or runs longer than ``timeout`` seconds (then it is terminated)."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            return queue.get(timeout=poll)
        except queues.Empty:
            if not process.is_alive():
                try:
                    return queue.get(timeout=poll)
                except queues.Empty:
                    return f"the process exited with code {process.exitcode} without a result"
            if time.monotonic() > deadline:
                process.terminate()
                process.join(30)
                return f"stopped after {timeout:.0f} s"


CASE_TITLES = {"alpha-jump": "α-jump", "beta-jump": "β-jump"}


def spectrum(args):
    """The extreme eigenvalues and the condition number of ``B A``, ``B`` the cycle with exact auxiliary solves."""
    from tensormesh.space import ADS, AMS

    print(f"{'h':>6} {'k':>2} {'case':>12} {'dofs':>6} {'smallest eigenvalues':>34} {'largest':>14} {'kappa':>6}")
    for degree in args.degrees:
        for h in args.h:
            for case in args.cases:
                _, space, A, _ = system(args.family, degree, h, case, args.cache, torch.device("cpu"))
                n = A.shape[0]
                if n > 6000:
                    print(f"{h:6g} {degree:2d} {case:>12} {n:6d} skipped: more than 6000 DOFs")
                    continue
                cycle = (AMS if args.family == "N1curl" else ADS)(A, space, essential=True, solver="direct")
                B = torch.stack([cycle(e) for e in torch.eye(n, dtype=torch.float64)], dim=1)
                factor = torch.linalg.cholesky((B + B.T) / 2)               # B A is similar to Lᵀ A L, B = L Lᵀ
                eigenvalues = torch.linalg.eigvalsh(factor.T @ A.to_dense() @ factor)
                low = " ".join(f"{v:.3f}" for v in eigenvalues[:4].tolist())
                high = " ".join(f"{v:.3f}" for v in eigenvalues[-2:].tolist())
                print(f"{h:6g} {degree:2d} {case:>12} {n:6d} {low:>34} {high:>14} "
                      f"{float(eigenvalues[-1] / eigenvalues[0]):6.1f}", flush=True)


OUT_OF_MEMORY = ("memory", "exited", "ALLOC_FAILED", "insufficient resources")   # PyTorch, killed, cuDSS, cuSPARSE


def _cell(record):
    """An iteration count, ``nc`` (no convergence in ``--maxiter``), ``oom``, ``t/o`` or ``-`` (not run)."""
    if record is None:
        return "-"
    if "error" in record:
        if record["error"].startswith("skipped"):
            return "-"
        if record["error"].startswith("stopped"):
            return "t/o"
        return "oom" if any(text in record["error"] for text in OUT_OF_MEMORY) else "error"
    if record["iterations"] is None:
        return "-"
    return f"{record['iterations']}" if record["converged"] else "nc"


def _timing(record):
    """``iterations: setup + solve s, peak MiB`` of a run, or its :func:`_cell` if it did not finish."""
    if record is None or "error" in record:
        return _cell(record)
    its = "" if record["iterations"] is None else f"{_cell(record)}: "
    peak = max(record["peak_MiB"], record.get("torch_peak_MiB", 0.0))       # the sampling can miss a short peak
    return f"{its}{record['setup_s']:.2f} + {record['solve_s']:.2f} s, {peak:.0f} MiB"


def default_cycle(record):
    """Whether a record has the default cycle (the comparisons of ``--summed``, ``--smoother``, ``--sweeps`` and
    ``--vector`` are left out of the tables)."""
    return (not record.get("summed") and record.get("smoother", "chebyshev") == "chebyshev"
            and record.get("sweeps", 2) == 2 and record.get("vector", "components") == "components")


def report(paths, min_dofs=30000):
    """Markdown tables of the records in the JSON files: for each family, device and degree the iteration counts of
    ``aux / aux-exact / jacobi`` (meshes down, coefficient cases across), then the time and memory of all methods
    for ``β = 1`` on the meshes with at least ``min_dofs`` DOFs."""
    records, hardware = [], {}
    for path in paths:
        with open(path) as handle:
            data = json.load(handle)
        hardware[data["device"].split(":")[0]] = data["hardware"]
        records.extend(dict(r, device=data["device"].split(":")[0]) for r in data["records"] if default_cycle(r))
    # a later record of the same run replaces an earlier one, unless it failed where the earlier one did not
    runs, sizes = {}, {}
    for r in records:
        solver = r.get("aux_solver", "auto") + (f" {r['aux_options']}" if r.get("aux_options") else "")
        key = (r["family"], r["device"], r["method"], solver, r["degree"], r["h"], r["case"])
        if key not in runs or "error" not in r or "error" in runs[key]:
            runs[key] = r
        if r.get("dofs"):                                   # a run that failed early has no size of its own
            sizes[r["family"], r["degree"], r["h"]] = r["dofs"]
    methods = ("aux", "aux-exact", "jacobi")
    lines = []
    for family, device, degree in sorted({(k[0], k[1], k[4]) for k in runs if k[3] == "auto"}):
        keys = [k for k in runs if (k[0], k[1], k[3], k[4]) == (family, device, "auto", degree) and k[2] in methods]
        if not keys:
            continue
        cases = sorted({k[6] for k in keys}, key=lambda c: (c.startswith(("alpha", "beta-")),
                                                            -float(c[5:]) if c.startswith("beta=") else 0, c))
        meshes = sorted({k[5] for k in keys}, reverse=True)
        used = sorted({runs[k].get("auxiliary", "?") for k in keys if k[2] == "aux" and "error" not in runs[k]})
        lines.append(f"\n{family} k = {degree}, {hardware[device]}: iterations of aux ({', '.join(used)}) / "
                     "aux-exact / jacobi\n")
        lines.append("| h | DOFs | " + " | ".join(CASE_TITLES.get(c, c.replace("beta=", "β = ")) for c in cases) + " |")
        lines.append("|---:|---:|" + "---:|" * len(cases))
        for h in meshes:
            cells = [" / ".join(_cell(runs.get((family, device, m, "auto", degree, h, c))) for m in methods)
                     for c in cases]
            lines.append(f"| {h:g} | {sizes.get((family, degree, h), '')} | " + " | ".join(cells) + " |")
    devices = {"cuda": "GPU", "cpu": "CPU"}
    lines.append(f"\nβ = 1 on the meshes with at least {min_dofs} DOFs: iterations: setup + solve time, peak memory\n")
    lines.append("| family | k | h | DOFs | device | aux | aux-exact | jacobi | direct |")
    lines.append("|---|---:|---:|---:|---|---|---|---|---|")
    rows = {(k[0], k[4], k[5], k[1]) for k in runs if k[3] == "auto" and k[6] == "beta=1"}
    for family, degree, h, device in sorted(rows, key=lambda row: (row[0], row[1], -row[2], row[3] != "cpu")):
        dofs = sizes.get((family, degree, h), 0)
        if dofs >= min_dofs:
            cells = [_timing(runs.get((family, device, m, "auto", degree, h, "beta=1"))) for m in methods + ("direct",)]
            lines.append(f"| {family} | {degree} | {h:g} | {dofs} | {devices.get(device, device)} | "
                         + " | ".join(cells) + " |")
    print("\n".join(lines))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--family", default="N1curl", choices=["N1curl", "RT"])
    parser.add_argument("--h", type=float, nargs="+", default=[0.4, 0.2, 0.1], help="characteristic lengths")
    parser.add_argument("--degrees", type=int, nargs="+", default=[1])
    parser.add_argument("--cases", nargs="+", default=["beta=1", "beta=1e-2", "beta=1e-4", "beta=1e-6",
                                                         "alpha-jump", "beta-jump"])
    parser.add_argument("--methods", nargs="+", default=["aux", "aux-exact", "jacobi", "direct"],
                        choices=["aux", "aux-exact", "jacobi", "direct"])
    parser.add_argument("--aux-solver", default="auto", help="the auxiliary solver of 'aux': auto, amg, amgx")
    parser.add_argument("--aux-options", default=None, metavar="JSON",
                        help="options of the auxiliary solver of 'aux' (needs --aux-solver amg or amgx; left out of "
                             "--report), e.g. '{\"CF\": [\"RS\", {\"second_pass\": true}]}'")
    parser.add_argument("--smoother", default="chebyshev", choices=["chebyshev", "l1_jacobi"],
                        help="aux, aux-exact: the smoother of the cycle")
    parser.add_argument("--sweeps", type=int, default=2,
                        help="aux, aux-exact: the degree of the Chebyshev smoother or the number of l1-Jacobi sweeps")
    parser.add_argument("--summed", action="store_true",
                        help="aux, aux-exact: sum the corrections of the components of the interpolation in one step "
                             "instead of taking them in turn (left out of --report, as are --smoother, --sweeps and "
                             "--vector)")
    parser.add_argument("--vector", default="components", choices=["components", "block"],
                        help="aux, aux-exact: the vector option of AMS and ADS ('block' needs exact auxiliary "
                             "solves, aux-exact)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--rtol", type=float, default=1e-8)
    parser.add_argument("--maxiter", type=int, default=20000)
    parser.add_argument("--timeout", type=float, default=3600.0, help="seconds per process")
    parser.add_argument("--max-dofs", type=int, nargs=4, default=None, metavar=("AUX", "EXACT", "JACOBI", "DIRECT"),
                        help="skip a method above this number of DOFs (known from a smaller case)")
    parser.add_argument("--cache", default=".gmsh_cache", help="directory of the generated meshes")
    parser.add_argument("--json", default=None, help="write the records to this file")
    parser.add_argument("--report", nargs="+", default=None, metavar="JSON",
                        help="print the tables of the records in these files instead of running")
    parser.add_argument("--spectrum", action="store_true",
                        help="print the extreme eigenvalues of the preconditioned matrix instead "
                             "(exact auxiliary solves)")
    args = parser.parse_args(argv)
    if args.report:
        return report(args.report)
    if args.spectrum:
        os.makedirs(args.cache, exist_ok=True)
        return spectrum(args)

    os.makedirs(args.cache, exist_ok=True)
    from tensormesh import Mesh
    for h in args.h:                                         # generate each mesh once, before the cases
        Mesh.gen_cube(chara_length=h, cache_path=mesh_path(args.cache, h))
    if args.device.startswith("cuda"):
        hardware = torch.cuda.get_device_name(torch.device(args.device))
    else:
        hardware = f"{cpu_name()}, {torch.get_num_threads()} threads"
    import torch_sla
    meta = dict(device=args.device, hardware=hardware, torch=torch.__version__, torch_sla=torch_sla.__version__,
                family=args.family, rtol=args.rtol)
    print(f"# {meta}", flush=True)
    print(f"{'h':>6} {'k':>2} {'case':>12} {'method':>9} {'cells':>8} {'dofs':>9} {'its':>6} "
          f"{'setup [s]':>9} {'solve [s]':>9} {'peak [MiB]':>10} {'residual':>9}", flush=True)
    limits = dict(zip(["aux", "aux-exact", "jacobi", "direct"], args.max_dofs)) if args.max_dofs else {}
    sizes = {}                                                     # (degree, h) -> dofs, from an earlier run
    failed = {}                         # (degree, method) -> h of a failure; (degree, case, method) -> no convergence
    records = []
    context = mp.get_context("spawn")
    for degree in args.degrees:
        for h in args.h:
            for case in args.cases:
                for method in args.methods:
                    spec = dict(family=args.family, degree=degree, h=h, case=case, method=method,
                                device=args.device, rtol=args.rtol, maxiter=args.maxiter, cache=args.cache,
                                aux_solver=args.aux_solver, aux_options=args.aux_options, summed=args.summed,
                                smoother=args.smoother, sweeps=args.sweeps, vector=args.vector)
                    dofs = sizes.get((degree, h))
                    if method in limits and dofs is not None and dofs > limits[method]:
                        record = dict(spec, dofs=dofs, error=f"skipped: more than {limits[method]} DOFs")
                    elif failed.get((degree, method), 0.0) >= h:
                        record = dict(spec, dofs=dofs, error=f"skipped: failed at h = {failed[degree, method]:g}")
                    elif failed.get((degree, case, method), 0.0) >= h:
                        record = dict(spec, dofs=dofs, error="skipped: did not converge at h = "
                                                             f"{failed[degree, case, method]:g}")
                    else:
                        queue = context.Queue()
                        process = context.Process(target=run_case, args=(spec, queue))
                        process.start()
                        result = wait_for(process, queue, args.timeout)
                        process.join(30)
                        record = result if isinstance(result, dict) else dict(spec, dofs=dofs, error=result)
                        if "error" in record:
                            failed[degree, method] = max(failed.get((degree, method), 0.0), h)
                        elif record["iterations"] is not None and not record["converged"]:
                            failed[degree, case, method] = h
                    if "cells" in record:
                        sizes[degree, h] = record["dofs"]
                    records.append(record)
                    if "error" in record:
                        print(f"{h:6g} {degree:2d} {case:>12} {method:>9} {record['error']}", flush=True)
                    else:
                        its = "-" if record["iterations"] is None else (
                            f"{record['iterations']}" + ("" if record["converged"] else "*"))
                        print(f"{h:6g} {degree:2d} {case:>12} {method:>9} {record['cells']:8d} {record['dofs']:9d} "
                              f"{its:>6} {record['setup_s']:9.3f} {record['solve_s']:9.3f} "
                              f"{record['peak_MiB']:10.1f} {record['residual']:9.1e}", flush=True)
    if args.json:
        with open(args.json, "w") as handle:
            json.dump(dict(meta, records=records), handle, indent=1)


if __name__ == "__main__":
    main()
