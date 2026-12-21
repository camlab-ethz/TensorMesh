"""Time and memory of the volume assembly of an ``H(curl)`` form.

Assembles the curl-curl plus mass form

    ∫ curl E · curl F + ∫ E · F

on ``FunctionSpace(mesh, "N1curl", degree)`` over the unit cube, meshed by
:func:`tensormesh.mesh.structured_box` with ``n`` cells per side (six Kuhn
tetrahedra per cell, ``6 n³`` in all), in float64, with a
``SpaceAssembler`` that works in chunks of ``batch_size`` cells. It prints

* the setup time (the space and the assembler, moved to the device);
* the time of the first assembly, which also builds the index tensors and
  runs the bilinearity probe, and of a repeated one (the fastest of the
  ``--repeat`` calls after the first, all of them listed);
* the peak of the device memory allocated by PyTorch during the
  assemblies (``torch.cuda.max_memory_allocated``, and the peak reserved
  by its caching allocator), and the peak resident memory of the whole
  process (``ru_maxrss``: libraries and setup included) after the setup
  and at the end;
* the numbers of DOFs and of stored non-zeros, the dtype, the quadrature
  rule and the hardware.

The last line repeats everything as JSON. The resident memory is the peak
of the whole process, so run one case per process. The degree-2 and
degree-3 figures in the "Cost" section of ``README.md`` come from::

    python examples/maxwell/assembly_cost.py --n 26 --degree 2 --batch-size 20000 --device cuda --threads 16
    python examples/maxwell/assembly_cost.py --n 26 --degree 3 --batch-size 2000 --device cuda --threads 16
    python examples/maxwell/assembly_cost.py --n 55 --degree 2 --batch-size 20000 --device cuda --threads 16

(the runs behind the README used the defaults of ``--device`` and
``--threads``, which there were the GPU and 16 threads), and the two
degree-2 runs with ``--quadrature-order 4`` give the 11-point rule that was
the default at degree 2 before the order-5 rule (15 points). At degree 3
order 4 would not integrate the mass term, a polynomial of degree 6,
exactly.
"""
from __future__ import annotations

import argparse
import json
import platform
import resource
import sys
import time

import torch

from tensormesh.mesh import structured_box
from tensormesh.space import FunctionSpace, SpaceAssembler, SpaceField


class CurlCurlPlusMass(SpaceAssembler):
    """``∫ curl E · curl F + ∫ E · F``, the inner product of ``H(curl)``."""

    fields = [SpaceField(trial="E", test="F")]

    @staticmethod
    def forward(curlE, curlF, E, F):
        return (curlE * curlF).sum() + (E * F).sum()


def _peak_rss() -> int:
    """Peak resident memory of this process, in bytes (``ru_maxrss`` is in kB on Linux, in bytes on macOS)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak) if sys.platform == "darwin" else int(peak) * 1024


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _timed(device: torch.device, fn):
    _sync(device)
    start = time.perf_counter()
    out = fn()
    _sync(device)
    return out, time.perf_counter() - start


def measure(n: int, degree: int, batch_size: int = -1, quadrature_order=None, device=None,
            repeat: int = 3) -> dict:
    """Assemble once and then ``repeat >= 1`` times; return the measured times, memory and sizes as a dict."""
    if isinstance(repeat, bool) or not isinstance(repeat, int) or repeat < 1:
        raise ValueError(f"repeat must be an integer >= 1, got {repeat!r}")
    device = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.ones(1, device=device).sum().item()               # create the CUDA context before timing
    mesh = structured_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), cells=(n, n, n))
    n_cells = int(mesh.elements().shape[0])

    def setup():
        space = FunctionSpace(mesh, "N1curl", degree)
        return CurlCurlPlusMass.from_spaces({"E": space}, quadrature_order).to(device)

    asm, t_setup = _timed(device, setup)
    rss_setup = _peak_rss()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    K, t_first = _timed(device, lambda: asm(batch_size=batch_size))
    nnz = int(K.values.numel())
    dtype = str(K.values.dtype).replace("torch.", "")
    del K
    t_repeat = []
    for _ in range(repeat):
        K, t = _timed(device, lambda: asm(batch_size=batch_size))
        del K
        t_repeat.append(t)
    result = {
        "n": n, "cells": n_cells, "degree": degree, "dofs": int(asm.n_dofs), "nnz": nnz, "dtype": dtype,
        "quadrature_order": int(asm.quadrature_order), "quadrature_points": int(asm.n_quadrature),
        "batch_size": batch_size, "device": str(device),
        "setup_s": t_setup, "first_s": t_first, "repeat_s": min(t_repeat),
        "repeat_all_s": t_repeat, "peak_rss_setup_GB": rss_setup / 1e9, "peak_rss_GB": _peak_rss() / 1e9,
        "torch": torch.__version__, "threads": torch.get_num_threads(), "python": platform.python_version(),
    }
    if device.type == "cuda":
        result.update({"gpu": torch.cuda.get_device_name(device), "cuda": torch.version.cuda,
                       "peak_gpu_allocated_GB": torch.cuda.max_memory_allocated(device) / 1e9,
                       "peak_gpu_reserved_GB": torch.cuda.max_memory_reserved(device) / 1e9})
    return result


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description="Time and memory of the curl-curl plus mass assembly on "
                                                 "N1curl elements over the unit cube.")
    parser.add_argument("--n", type=int, default=26, help="cells per side of the cube, 6 n^3 tetrahedra (default 26)")
    parser.add_argument("--degree", type=int, default=2, help="degree of the Nédélec elements (default 2)")
    parser.add_argument("--batch-size", type=int, default=-1, help="cells per chunk, -1 for all at once (default)")
    parser.add_argument("--quadrature-order", type=int, default=None,
                        help="order of the cell rule (default: the assembler's default for the degree)")
    parser.add_argument("--device", type=str, default=None, help="default: cuda if available, else cpu")
    parser.add_argument("--repeat", type=int, default=3, help="repeated assemblies after the first, >= 1 (default 3)")
    parser.add_argument("--threads", type=int, default=None, help="CPU threads of PyTorch (default: its own choice)")
    args = parser.parse_args(argv)
    if args.repeat < 1:
        parser.error(f"--repeat must be at least 1, got {args.repeat}")
    if args.threads is not None:
        if args.threads < 1:
            parser.error(f"--threads must be at least 1, got {args.threads}")
        torch.set_num_threads(args.threads)
    r = measure(args.n, args.degree, args.batch_size, args.quadrature_order, args.device, args.repeat)
    print(f"{r['cells']} tetrahedra (n = {r['n']}), N1curl degree {r['degree']}: {r['dofs']} DOFs, "
          f"{r['nnz']} stored non-zeros, {r['dtype']}; rule of order {r['quadrature_order']} ({r['quadrature_points']} points); "
          f"chunks of {r['batch_size']} cells; {r['device']} {r.get('gpu', platform.processor())}, "
          f"torch {r['torch']}, {r['threads']} threads")
    print(f"setup {r['setup_s']:.2f} s, first assembly {r['first_s']:.2f} s, repeated {r['repeat_s']:.3f} s "
          f"(all: {', '.join('%.3f' % t for t in r['repeat_all_s'])})")
    if "peak_gpu_allocated_GB" in r:
        print(f"peak GPU memory {r['peak_gpu_allocated_GB']:.1f} GB allocated, "
              f"{r['peak_gpu_reserved_GB']:.1f} GB reserved")
    print(f"peak resident memory of the process {r['peak_rss_setup_GB']:.1f} GB after the setup, "
          f"{r['peak_rss_GB']:.1f} GB in all")
    print(json.dumps(r))
    return r


if __name__ == "__main__":
    main()
