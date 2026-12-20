"""Assembly time and memory of the discrete de Rham maps of ``tensormesh.space``.

Builds ``discrete_gradient`` ("Lagrange" k -> "N1curl" k), ``discrete_curl`` ("N1curl" k -> "RT" k) and
``discrete_divergence`` ("RT" k -> "DG" k - 1) on structured meshes of the unit cube (``structured_box``,
``6 n^3`` tetrahedra) and reports, per map, the number of rows, columns and non-zeros, the time of the first
call (which also tabulates the reference blocks of the degree, cached afterwards), the median time of the
following calls, the storage of the matrix (values and int64 indices) and the peak memory above the
spaces: on a GPU ``torch.cuda.max_memory_allocated``, on the CPU the growth of the peak resident set size
of the process (each case runs in a fresh process). The function spaces are built before the timers start.

Usage::

    python derham_timing.py                                   # CPU, n = 8 16, k = 1 2 3 4
    python derham_timing.py --device cuda --n 8 16 32 --degrees 1 2 --json timing.json
    python derham_timing.py --n 24 --degrees 3 --dtype float32
"""
import argparse
import json
import multiprocessing as mp
import os
import platform
import resource
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

import torch  # noqa: E402


def _peak_rss_bytes():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024          # bytes on macOS, KiB on Linux


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_case(n, degree, device, dtype, repeats, queue):
    """One mesh and degree in a fresh process; puts a list of per-map records on the queue."""
    try:
        from tensormesh.mesh import structured_box
        from tensormesh.space import FunctionSpace, discrete_curl, discrete_divergence, discrete_gradient

        device = torch.device(device)
        mesh = structured_box((0, 0, 0), (1, 1, 1), cells=n).to(device=device, dtype=dtype)
        V, W = FunctionSpace(mesh, "Lagrange", degree), FunctionSpace(mesh, "N1curl", degree)
        Q, U = FunctionSpace(mesh, "RT", degree), FunctionSpace(mesh, "DG", degree - 1)
        maps = (("G", discrete_gradient, V, W), ("C", discrete_curl, W, Q), ("D", discrete_divergence, Q, U))
        records = []
        for name, fn, source, target in maps:
            _sync(device)
            if device.type == "cuda":
                torch.cuda.empty_cache()
                base = torch.cuda.memory_allocated(device)
                torch.cuda.reset_peak_memory_stats(device)
            else:
                base = _peak_rss_bytes()
            start = time.perf_counter()
            A = fn(source, target)
            _sync(device)
            first = time.perf_counter() - start
            peak = (torch.cuda.max_memory_allocated(device) if device.type == "cuda" else _peak_rss_bytes()) - base
            times = []
            for _ in range(repeats):
                del A
                start = time.perf_counter()
                A = fn(source, target)
                _sync(device)
                times.append(time.perf_counter() - start)
            storage = A.nnz * (A.values.element_size() + 2 * A.row_indices.element_size())
            records.append(dict(n=n, cells=mesh.entities.n_cell, degree=degree, map=name, rows=A.shape[0],
                                cols=A.shape[1], nnz=int(A.nnz), first_s=first,
                                median_s=statistics.median(times) if times else first,
                                storage_MB=storage / 2 ** 20, peak_MB=max(peak, 0) / 2 ** 20))
            del A
        queue.put(records)
    except Exception as error:                   # reported by the parent, which carries on with the next case
        queue.put(f"{type(error).__name__}: {error}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--n", type=int, nargs="+", default=[8, 16], help="cells per axis of the cube")
    parser.add_argument("--degrees", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="float64", choices=["float32", "float64"])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--json", default=None, help="write the records to this file")
    args = parser.parse_args(argv)
    dtype = getattr(torch, args.dtype)

    hardware = platform.processor() or platform.machine()
    if args.device.startswith("cuda"):
        hardware = torch.cuda.get_device_name(torch.device(args.device))
    print(f"device {args.device} ({hardware}), {args.dtype}, torch {torch.__version__}, "
          f"{torch.get_num_threads()} CPU threads")
    print(f"{'n':>4} {'cells':>8} {'k':>2} {'map':>3} {'rows':>10} {'cols':>10} {'nnz':>11} {'first [s]':>10} "
          f"{'median [s]':>10} {'storage MB':>11} {'peak MB':>9}")
    context = mp.get_context("spawn")
    results = []
    for n in args.n:
        for degree in args.degrees:
            queue = context.Queue()
            process = context.Process(target=run_case, args=(n, degree, args.device, dtype, args.repeats, queue))
            process.start()
            out = queue.get()
            process.join()
            if isinstance(out, str):
                print(f"{n:4d} {'':8} {degree:2d}  failed: {out}")
                results.append(dict(n=n, degree=degree, error=out))
                continue
            for r in out:
                print(f"{r['n']:4d} {r['cells']:8d} {r['degree']:2d} {r['map']:>3} {r['rows']:10d} {r['cols']:10d} "
                      f"{r['nnz']:11d} {r['first_s']:10.3f} {r['median_s']:10.3f} {r['storage_MB']:11.1f} "
                      f"{r['peak_MB']:9.1f}")
            results.extend(out)
    if args.json:
        with open(args.json, "w") as handle:
            json.dump(dict(device=args.device, hardware=hardware, dtype=args.dtype, torch=torch.__version__,
                           threads=torch.get_num_threads(), results=results), handle, indent=2)
    return results


if __name__ == "__main__":
    main()
