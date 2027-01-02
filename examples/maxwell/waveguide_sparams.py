"""S-parameters of a rectangular waveguide, empty and with a dielectric plug.

A WR-90 waveguide (``a = 22.86 mm``, ``b = 10.16 mm``) of length
``L = 50 mm`` is driven at ``z = 0`` by its ``TE_10`` mode and terminated at
``z = L`` by a matched port; the walls are perfect conductors. With the time
convention ``e^{+iωt}`` the electric field ``E`` in ``H(curl)`` solves

    ∫ curl E · curl F − k0² ∫ εr E · F + γ ∮_{port1 ∪ port2} (n × E) · (n × F)
        = 2 γ ∮_{port1} e · F,          n × E = 0 on the walls,

for every test function ``F``, with ``k0 = 2πf/c``, the ``TE_10`` profile
``e = −(1/a) sin(πx/a) ŷ`` and ``γ = iβ1``, ``β1 = sqrt(k0² − (π/a)²)``.
The modal amplitudes on the two ports, normalised by the norm of the
discrete mode the source launches (``WavePort.norm``), give ``S11`` and
``S21`` at the port planes, which are compared with the analytic values of
the empty guide and of a guide with a dielectric plug ``εr`` between ``z1``
and ``z2``.

What this exercises:

* Nédélec elements of the first kind (``FunctionSpace(mesh, "N1curl",
  degree)``, the lowest order ``degree = 1`` by default, up to 4) and the
  ready-made forms ``CurlCurl`` and ``VectorMass``, assembled once per sweep
  on one pattern;
* ``WavePort`` for the port operator, the source and the read-out (with
  the PEC side set as its Dirichlet DOFs), and ``rectangular_te`` for the
  mode;
* PEC walls by static condensation (one ``Condenser`` for the sweep), and a
  complex symmetric indefinite system solved by sparse LU on the CPU;
* the gradient of the S-parameters with respect to the permittivity of the
  plug, through the solve.

Run::

    python examples/maxwell/waveguide_sparams.py --n 10 --n-freq 9 --plot sparams.png
    python examples/maxwell/waveguide_sparams.py --n 6 --degree 2
    python examples/maxwell/waveguide_sparams.py --check
"""
from __future__ import annotations

import argparse
import math
import numbers
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from tensormesh import Condenser, Mesh
from tensormesh.mesh import structured_box
from tensormesh.sparse import SparseMatrix
from tensormesh.space import (CurlCurl, FunctionSpace, TimeHarmonicMaxwell, VectorMass, WavePort,
                              rectangular_te)

#: speed of light in vacuum, m/s (exact)
C0 = 299_792_458.0
#: WR-90: broad and narrow side, and the length of the example's guide, in metres
WR90_A, WR90_B, LENGTH = 22.86e-3, 10.16e-3, 50e-3
#: the plug of the example: relative permittivity and the planes z1, z2 (off-centre)
PLUG_EPS, PLUG = 1.5, (10e-3, 30e-3)
#: a frequency within this relative distance of the cut-off counts as at the cut-off
CUTOFF_RTOL = 1e-12
#: two planes of box_mesh closer than this (relative to L) coincide
PLANE_RTOL = 1e-12
#: a cell lies on one side of a plug plane if all its nodes are within this distance (relative to L)
SIDE_RTOL = 1e-9
#: the degrees of the Nédélec elements the example accepts
DEGREES = (1, 2, 3, 4)


# --------------------------------------------------------------------- #
# arguments
# --------------------------------------------------------------------- #
def _degree(degree) -> int:
    if isinstance(degree, bool) or not isinstance(degree, numbers.Integral) or int(degree) not in DEGREES:
        raise ValueError(f"degree must be an integer from 1 to 4, got {degree!r}")
    return int(degree)


def _positive(value, name: str) -> float:
    if isinstance(value, torch.Tensor) and value.dim() == 0 and value.is_floating_point():
        value = float(value)
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive number, got {value!r}")
    return float(value)


def _frequencies(freqs, a: float) -> torch.Tensor:
    """``freqs`` as a float64 CPU tensor ``[n_freq]``, every one above the TE_10 cut-off ``c / (2a)``."""
    try:
        f = freqs.detach() if isinstance(freqs, torch.Tensor) else torch.as_tensor(np.asarray(freqs))
    except Exception:
        raise ValueError(f"freqs must be a 1-D sequence of real numbers, got {type(freqs).__name__}") from None
    if f.dtype == torch.bool or f.is_complex():
        raise TypeError(f"freqs must be real numbers, got {f.dtype}")
    if f.dim() != 1:
        raise ValueError(f"freqs must be one-dimensional, got the shape {list(f.shape)}")
    f = f.to(device="cpu", dtype=torch.float64)
    if not bool(torch.isfinite(f).all()):
        raise ValueError("freqs must be finite")
    cutoff = C0 / (2 * a)
    if bool((f <= cutoff * (1 + CUTOFF_RTOL)).any()):
        raise ValueError(f"every frequency must be above the TE_10 cut-off c / (2a) = {cutoff:.6e} Hz, got "
                         f"{float(f.min()):.6e} Hz")
    return f


def _permittivity(eps_r):
    """A Python number (float or complex) or a 0-d tensor, as given."""
    if isinstance(eps_r, torch.Tensor):
        if eps_r.dtype == torch.bool:
            raise TypeError("eps_r must be a number or a numeric 0-d tensor, got a bool tensor")
        if eps_r.dim() != 0:
            raise ValueError(f"eps_r must be a number or a 0-d tensor, got the shape {list(eps_r.shape)}")
        return eps_r
    if isinstance(eps_r, bool) or not isinstance(eps_r, numbers.Number):
        raise TypeError(f"eps_r must be a number or a 0-d tensor, got {type(eps_r).__name__}")
    return float(eps_r) if isinstance(eps_r, numbers.Real) else complex(eps_r)


def _plug(plug, L: float) -> Optional[Tuple[float, float]]:
    if plug is None:
        return None
    try:
        z1, z2 = plug
        z1, z2 = float(z1), float(z2)
    except (TypeError, ValueError):
        raise ValueError(f"plug must be None or a pair (z1, z2), got {plug!r}") from None
    if not 0 < z1 < z2 < L:
        raise ValueError(f"plug (z1, z2) must satisfy 0 < z1 < z2 < L = {L}, got ({z1}, {z2})")
    return z1, z2


def _eps_tensor(eps_r, device=None) -> torch.Tensor:
    """``eps_r`` as a 0-d tensor (float64 or complex128 for a number), keeping the graph of a tensor."""
    if isinstance(eps_r, torch.Tensor):
        return eps_r if device is None else eps_r.to(device)
    dtype = torch.complex128 if isinstance(eps_r, complex) else torch.float64
    return torch.tensor(eps_r, dtype=dtype, device=device)


# --------------------------------------------------------------------- #
# mesh
# --------------------------------------------------------------------- #
def box_mesh(a: float, b: float, L: float, n: int, planes: Sequence[float] = ()) -> Mesh:
    r"""A tetrahedral mesh of the guide ``[0, a] × [0, b] × [0, L]`` with side sets.

    A grid of ``nx = n`` cells along ``a``, ``ny = max(1, round(b * n / a))``
    along ``b`` and, along ``z``, grid planes at ``0``, ``L`` and every value
    of ``planes``, each interval of length ``l`` between consecutive planes
    divided into ``max(1, round(l * n / a))`` equal layers. Every grid cell
    is split into the six tetrahedra of the Kuhn subdivision along its
    diagonal ``(0, 0, 0) → (1, 1, 1)``, the same in every cell, so the mesh
    is conforming (the orientation of the tetrahedra varies). The mesh is
    built by :func:`tensormesh.mesh.structured_box`, whose side sets are
    renamed: ``"zmin"`` is ``"port1"``, ``"zmax"`` is ``"port2"``, and the
    four walls together are ``"pec"``.

    Parameters
    ----------
    a, b, L : float
        Positive edge lengths along ``x``, ``y`` and ``z``.
    n : int
        Cells along ``a``, at least 1 (the cell size is ``h = a / n``).
    planes : sequence of float, optional
        Extra grid planes ``0 < z < L``, in any order (they are sorted), for
        material interfaces such as the faces of a plug.

    Returns
    -------
    Mesh
        Float64 on the CPU, with the side sets ``"port1"`` (``z = 0``),
        ``"port2"`` (``z = L``) and ``"pec"`` (the four walls), registered
        with :meth:`Mesh.register_side_set`: disjoint, and together every
        boundary facet.

    Raises
    ------
    ValueError
        For ``a``, ``b``, ``L`` that are not positive numbers, ``n`` that is
        not an integer ``>= 1`` (a ``bool`` is not), a plane outside
        ``(0, L)``, or two planes (``0`` and ``L`` included) closer than
        ``1e-12 L``.
    """
    a, b, L = _positive(a, "a"), _positive(b, "b"), _positive(L, "L")
    if isinstance(n, bool) or not isinstance(n, numbers.Integral) or n < 1:
        raise ValueError(f"n must be an integer >= 1, got {n!r}")
    n = int(n)
    try:
        cuts = sorted(float(z) for z in planes)
    except (TypeError, ValueError):
        raise ValueError(f"planes must be a sequence of numbers, got {planes!r}") from None
    for z in cuts:
        if not 0 < z < L:
            raise ValueError(f"every plane must lie in (0, L) = (0, {L}), got {z}")
    stops = [0.0] + cuts + [L]
    for lo, hi in zip(stops[:-1], stops[1:]):
        if hi - lo < PLANE_RTOL * L:
            raise ValueError(f"the planes {lo} and {hi} are closer than {PLANE_RTOL} L")

    nx, ny = n, max(1, round(b * n / a))
    z = [np.zeros(1)]
    for lo, hi in zip(stops[:-1], stops[1:]):
        z.append(np.linspace(lo, hi, max(1, round((hi - lo) * n / a)) + 1)[1:])    # the planes exactly
    z = np.concatenate(z)
    # every z layer of the grid above is a plane of structured_box (which then adds no layer of its own), the
    # Kuhn split and the numbering are those of structured_box
    mesh = structured_box((0.0, 0.0, 0.0), (a, b, L), cells=(nx, ny, 1), planes=((), (), z[1:-1].tolist()))
    walls = [mesh.side_sets[name]["tetra"] for name in ("xmin", "xmax", "ymin", "ymax")]
    pairs = {"port1": mesh.side_sets["zmin"]["tetra"], "port2": mesh.side_sets["zmax"]["tetra"],
             "pec": torch.cat(walls)}
    for name in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax"):
        del mesh.side_sets[name]
    for name, pair in pairs.items():                         # (cell, local facet) pairs by local facet, then cell
        order = np.lexsort((pair[:, 0].numpy(), pair[:, 1].numpy()))
        mesh.register_side_set(name, {"tetra": pair[torch.from_numpy(order)]})
    return mesh


def _plug_cells(mesh: Mesh, plug: Tuple[float, float], L: float) -> torch.Tensor:
    """Bool ``[E]``: the cells between the planes of ``plug``; ``ValueError`` for a cell that straddles one."""
    z1, z2 = plug
    tol = SIDE_RTOL * L
    z = mesh.points.detach()[mesh.elements()][..., 2]                          # [E, nodes]
    inside = ((z >= z1 - tol) & (z <= z2 + tol)).all(1)
    outside = (z <= z1 + tol).all(1) | (z >= z2 - tol).all(1)
    straddling = ~(inside | outside)
    if bool(straddling.any()):
        raise ValueError(f"{int(straddling.sum())} cells straddle a plane of the plug (z1, z2) = ({z1}, {z2}); "
                         f"build the mesh with grid planes there, e.g. box_mesh(..., planes=plug)")
    return inside


# --------------------------------------------------------------------- #
# the sweep and the analytic reference
# --------------------------------------------------------------------- #
def solve_sweep(mesh: Mesh, a: float, b: float, L: float, freqs, eps_r=1.0, plug=None,
                device: Union[str, torch.device] = "cpu",
                batch_size: int = -1, degree: int = 1) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""``S11`` and ``S21`` of the guide over a frequency sweep, by the finite-element method.

    The ``TE_10`` mode is incident at the side set ``"port1"`` with
    amplitude 1 and both ports absorb it; the side set ``"pec"`` is a
    perfect conductor. The field is sought in ``FunctionSpace(mesh,
    "N1curl", degree)``. The frequency-independent matrices (curl-curl, mass,
    port operators) are assembled once, on ``device``, with the default
    quadrature orders of the assembler and of ``WavePort`` (``2 · degree``,
    and 5 for the cells at degree 2, the order-4 rule of the tetrahedron
    having a negative weight);
    for each frequency the system ``S - k0² M + γ (T1 + T2)`` is condensed,
    solved by sparse LU (``method="lu"``) on the CPU and read out at the two
    ports with ``c`` the port vector and ``m_P`` the norm of the discrete mode
    the port launches (``WavePort.norm``), the ports built with the side set
    ``"pec"`` as their Dirichlet DOFs, the set the ``Condenser`` removes (so
    ``E · c`` is what ``WavePort.amplitude`` reads): ``S11 = (E · c1) / m1 -
    1`` and, for the two ports' equal ``γ``, ``S21 = (E · c2) / sqrt(m1 m2)``,
    passive and reciprocal also when the meshes of the two ports differ (on
    ``box_mesh`` ``m1 = m2``, and that is ``port2.amplitude(E)``).

    Parameters
    ----------
    mesh : Mesh
        A float64 tetrahedral mesh of ``[0, a] × [0, b] × [0, L]`` with the
        side sets ``"port1"`` (``z = 0``), ``"port2"`` (``z = L``) and
        ``"pec"``, such as :func:`box_mesh` builds. It is neither moved nor
        modified.
    a, b, L : float
        The dimensions of the guide, in metres.
    freqs : sequence, numpy.ndarray or torch.Tensor
        ``[n_freq]`` frequencies in Hz, converted to float64 on the CPU.
        Every one must exceed ``c / (2a) · (1 + 1e-12)``: frequencies up to
        that value, the ``TE_10`` cut-off with a relative margin, raise
        :class:`ValueError`.
    eps_r : number or torch.Tensor, optional
        Relative permittivity of the plug, a Python number or a 0-d tensor,
        real or complex (``Im eps_r < 0`` for a passive lossy material,
        ``Im eps_r > 0`` is a gain medium); it may require grad. Not used
        without a plug.
    plug : tuple of float, optional
        ``(z1, z2)`` with ``0 < z1 < z2 < L``: the cells between the two
        planes have the permittivity ``eps_r``, the others 1. Every cell must
        lie wholly on one side of each plane (its nodes within ``1e-9 L``).
        ``None`` (default): the empty guide.
    device : str or torch.device, optional
        Where the matrices are assembled (the assembler is moved there, the
        mesh is not). Off the CPU, the matrix values and the right-hand side
        are brought to the CPU by plain tensor moves onto CPU index tensors
        made once per sweep, which keeps the gradient; condensation, the
        solve and the read-out are on the CPU.
    batch_size : int, optional
        Cells per chunk of the volume assembly (``-1``: all at once). Above
        degree 1 the memory of a chunk grows with ``Q · nb²`` per cell
        (``nb = 20, 45, 84`` at degrees 2, 3, 4): pass a ``batch_size`` on
        large meshes.
    degree : int, optional
        Degree of the Nédélec elements, an integer from 1 (the lowest order,
        default) to 4. Checked before anything else.

    Returns
    -------
    S11, S21 : torch.Tensor
        ``[n_freq]`` complex128 on the CPU, at the port planes; they carry
        the gradient of ``eps_r`` when a plug is given and ``eps_r`` is a
        tensor that requires grad.

    Raises
    ------
    ValueError
        For a ``degree`` that is not an integer from 1 to 4 (a ``bool`` is
        not, also with empty ``freqs``), a frequency up to ``c / (2a) · (1 +
        1e-12)``, ``freqs`` that is not one-dimensional, an invalid ``plug``,
        a cell that straddles a plug plane, a tensor ``eps_r`` that is not
        0-d, or invalid ``a``, ``b``, ``L``.
    TypeError
        For complex or boolean ``freqs``, a boolean or non-numeric
        ``eps_r``.
    """
    degree = _degree(degree)
    a, b, L = _positive(a, "a"), _positive(b, "b"), _positive(L, "L")
    freqs = _frequencies(freqs, a)
    eps_r = _permittivity(eps_r)
    plug = _plug(plug, L)
    inside = None if plug is None else _plug_cells(mesh, plug, L)
    empty = torch.zeros(0, dtype=torch.complex128)
    if freqs.numel() == 0:
        return empty, empty.clone()

    device = torch.device(device)
    vol = TimeHarmonicMaxwell.from_spaces({"E": FunctionSpace(mesh, "N1curl", degree)}).to(device)
    S = vol(func=CurlCurl.forward, scalar_data={"nu": 1.0}, batch_size=batch_size)
    if plug is None:
        M = vol(func=VectorMass.forward, scalar_data={"c": 1.0}, batch_size=batch_size)
    else:
        eps = _eps_tensor(eps_r, vol.device)
        coefficient = torch.where(inside.to(vol.device), eps, torch.ones((), dtype=eps.dtype, device=vol.device))
        M = vol(func=VectorMass.forward, element_data={"c": coefficient}, batch_size=batch_size)

    mode, kc = rectangular_te(1, 0, corner=(0.0, 0.0, 0.0), u=(a, 0.0, 0.0), v=(0.0, b, 0.0))
    # the PEC walls are the ports' Dirichlet DOFs, as for the Condenser (the default infers the same set from TE_10)
    port1, port2 = WavePort(vol, "port1", mode, dirichlet="pec"), WavePort(vol, "port2", mode, dirichlet="pec")
    T = port1.operator(like=S) + port2.operator(like=S)                     # on the tensors of S
    condenser = Condenser(vol.layout.boundary_mask("E", selector="pec").cpu())
    on_cpu = vol.device.type == "cpu"
    if not on_cpu:                                                           # once per sweep: one Condenser
        rows, cols = S.row_indices.cpu(), S.col_indices.cpu()
    # vector c and norm m_P of the launched discrete mode, on the CPU once (E is zero at the PEC DOFs, so E · c is
    # the read-out of WavePort.amplitude, E_F · c_F)
    readout = [(port.vector.cpu(), port.norm.cpu()) for port in (port1, port2)]

    S11, S21 = [], []
    for f in freqs.tolist():
        k0 = 2 * math.pi * f / C0
        gamma = 1j * math.sqrt(k0 * k0 - kc * kc)                            # TE_10 in vacuum at the ports
        A = S - (k0 * k0) * M + gamma * T
        rhs = port1.source(gamma)
        if not on_cpu:
            A = SparseMatrix(A.values.cpu(), rows, cols, tuple(A.shape))
            rhs = rhs.cpu()
        A_, rhs_ = condenser(A, rhs)
        E = condenser.recover(A_.solve(rhs_, method="lu"))
        (c1, m1), (c2, m2) = readout
        S11.append((E @ c1.to(E.dtype)) / m1 - 1)                             # port1.amplitude(E) - 1
        # S21 = sqrt(m2 / m1) t2 for equal gamma: reciprocal and passive also on ports of different meshes
        S21.append((E @ c2.to(E.dtype)) / torch.sqrt(m1 * m2))
    return torch.stack(S11).to(torch.complex128), torch.stack(S21).to(torch.complex128)


def analytic(a: float, L: float, freqs, eps_r=1.0, plug=None) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""The exact ``S11`` and ``S21`` of the ``TE_10`` mode at the port planes.

    With ``k0 = 2πf/c``, ``β1 = sqrt(k0² − (π/a)²)`` and, in the plug,
    ``β2 = sqrt(εr k0² − (π/a)²)`` on the branch ``Im β2 <= 0`` (a real
    negative radicand gives ``β2 = −i sqrt(·)``, the evanescent field that
    decays into the plug), ``Γ = (β1 − β2)/(β1 + β2)``, ``P = e^{−iβ2 d}``,
    ``d = z2 − z1``:

    .. code-block:: text

        S11 = Γ (1 − P²) / (1 − Γ² P²) · e^{−2iβ1 z1}
        S21 = P (1 − Γ²) / (1 − Γ² P²) · e^{−iβ1 (L − d)}

    and without a plug ``S11 = 0``, ``S21 = e^{−iβ1 L}``. They are evaluated
    in the algebraically equal form without the division by ``β1 + β2``
    (``β1² − β2² = k0² (1 − εr)``):

    .. code-block:: text

        D   = (β1 + β2)² − (β1 − β2)² P²
        S11 = (1 − εr) k0² (1 − P²) / D · e^{−2iβ1 z1}
        S21 = 4 β1 β2 P / D · e^{−iβ1 (L − d)}

    which stays finite, with a finite gradient, where ``β2 → −β1``: a gain
    medium with ``Re εr = 1`` and a tiny ``Im εr > 0``, which the branch rule
    maps there. On this branch a thick evanescent plug gives finite values
    (``P`` underflows to 0: ``S21 = 0``, ``|S11| = 1``). Not defined when
    the plug is exactly at its cut-off (``β2 = 0``, where the formula is
    ``0/0``).

    Parameters
    ----------
    a, L : float
        Broad side and length of the guide, in metres (``TE_10`` does not
        depend on the narrow side).
    freqs : sequence, numpy.ndarray or torch.Tensor
        ``[n_freq]`` frequencies in Hz, converted to float64. Every one must
        exceed ``c / (2a) · (1 + 1e-12)``: frequencies up to that value, the
        cut-off with a relative margin, raise :class:`ValueError`.
    eps_r : number or torch.Tensor, optional
        Relative permittivity of the plug, real or complex, a Python number
        or a 0-d tensor (the result is differentiable in it).
    plug : tuple of float, optional
        ``(z1, z2)``, ``0 < z1 < z2 < L``; ``None``: the empty guide.

    Returns
    -------
    S11, S21 : torch.Tensor
        ``[n_freq]`` complex128 on the CPU.

    Raises
    ------
    ValueError
        For a frequency up to ``c / (2a) · (1 + 1e-12)``, ``freqs`` that is
        not one-dimensional, an invalid ``plug``, ``a`` or ``L``, a tensor
        ``eps_r`` that is not 0-d.
    TypeError
        For complex or boolean ``freqs``, a boolean or non-numeric
        ``eps_r``.
    """
    a, L = _positive(a, "a"), _positive(L, "L")
    freqs = _frequencies(freqs, a)
    eps_r = _permittivity(eps_r)
    plug = _plug(plug, L)
    k0 = 2 * math.pi * freqs / C0
    kc = math.pi / a
    beta1 = torch.sqrt(k0 * k0 - kc * kc).to(torch.complex128)
    if plug is None:
        return torch.zeros_like(beta1), torch.exp(-1j * beta1 * L)
    z1, z2 = plug
    d = z2 - z1
    eps = _eps_tensor(eps_r).to(device="cpu", dtype=torch.complex128)
    beta2 = torch.sqrt(eps * (k0 * k0) - kc * kc)
    beta2 = torch.where(beta2.imag > 0, -beta2, beta2)                       # the branch Im β2 <= 0
    P = torch.exp(-1j * beta2 * d)
    P2 = P * P
    # Γ(1 − P²)/(1 − Γ²P²) and P(1 − Γ²)/(1 − Γ²P²) times (β1 + β2)² / (β1 + β2)²: no pole at β2 = −β1
    D = (beta1 + beta2) ** 2 - (beta1 - beta2) ** 2 * P2
    S11 = (1 - eps) * (k0 * k0) * (1 - P2) / D * torch.exp(-2j * beta1 * z1)
    S21 = 4 * beta1 * beta2 * P / D * torch.exp(-1j * beta1 * (L - d))
    return S11, S21


# --------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------- #
def _complex(z: complex) -> str:
    return f"{z.real:+.5f}{z.imag:+.5f}j"


def _print_case(title: str, freqs: torch.Tensor, case: Dict[str, torch.Tensor]) -> None:
    print(title)
    print(f"  {'f [GHz]':>8}  {'S11':>20}  {'S11 analytic':>20}  {'|dS11|':>8}  "
          f"{'S21':>20}  {'S21 analytic':>20}  {'|dS21|':>8}  {'|S11|²+|S21|²':>13}")
    for k, f in enumerate(freqs.tolist()):
        s11, s21 = complex(case["S11"][k]), complex(case["S21"][k])
        r11, r21 = complex(case["S11_ref"][k]), complex(case["S21_ref"][k])
        print(f"  {f / 1e9:8.3f}  {_complex(s11):>20}  {_complex(r11):>20}  {abs(s11 - r11):8.2e}  "
              f"{_complex(s21):>20}  {_complex(r21):>20}  {abs(s21 - r21):8.2e}  "
              f"{abs(s11) ** 2 + abs(s21) ** 2:13.6f}")


def _plot(results: dict, path) -> None:
    """|S11|, |S21| and the errors of both cases against frequency, written to ``path`` (Agg backend)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    f = results["freqs"].numpy() / 1e9
    fig = Figure(figsize=(13, 3.8))
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 3)
    styles = {"empty": ("tab:blue", "empty guide"), "plug": ("tab:red", f"plug εr = {PLUG_EPS}")}
    for name, (color, label) in styles.items():
        case = results[name]
        for ax, key in zip(axes[:2], ("S11", "S21")):
            ax.plot(f, case[key + "_ref"].abs().numpy(), "-", color=color, label=f"{label}, analytic")
            ax.plot(f, case[key].abs().numpy(), "o", color=color, mfc="none", label=f"{label}, FEM")
        for key, marker in (("S11", "o"), ("S21", "s")):
            error = (case[key] - case[key + "_ref"]).abs().numpy()
            axes[2].semilogy(f, error, marker + "-", color=color, mfc="none", label=f"{label}, {key}")
    for ax, title in zip(axes, ("|S11|", "|S21|", "|S - S analytic|")):
        ax.set_xlabel("f [GHz]")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"wrote {path}")


def main(n: int = 10, n_freq: int = 9, plot=None, degree: int = 1) -> dict:
    r"""The WR-90 sweep from 8 to 10 GHz, empty and with an off-centre plug, against the analytic values.

    Parameters
    ----------
    n : int, optional
        Cells along the broad side (mesh size ``h = a / n``).
    n_freq : int, optional
        Number of frequencies, ``torch.linspace(8e9, 10e9, n_freq)``.
    plot : str or path-like, optional
        Where to write a figure (needs matplotlib); nothing is written
        without it.
    degree : int, optional
        Degree of the Nédélec elements, an integer from 1 (default) to 4;
        :class:`ValueError` otherwise, before anything is computed.

    Returns
    -------
    dict
        ``{"freqs": f, "empty": {...}, "plug": {...}}``: ``f`` the
        frequencies (CPU float64 ``[n_freq]``), each case
        ``{"S11", "S21", "S11_ref", "S21_ref"}`` of CPU complex128
        ``[n_freq]`` tensors, the ``_ref`` values from :func:`analytic`.
        The plug has ``εr = 1.5`` between ``z = 10 mm`` and ``30 mm``.
        The heading of each printed case gives the degree and the number of
        DOFs of the space.
    """
    degree = _degree(degree)
    a, b, L = WR90_A, WR90_B, LENGTH
    freqs = torch.linspace(8e9, 10e9, n_freq, dtype=torch.float64)
    results = {"freqs": freqs}
    for name, eps_r, plug in (("empty", 1.0, None), ("plug", PLUG_EPS, PLUG)):
        mesh = box_mesh(a, b, L, n, planes=() if plug is None else plug)
        S11, S21 = solve_sweep(mesh, a, b, L, freqs, eps_r=eps_r, plug=plug, degree=degree)
        S11_ref, S21_ref = analytic(a, L, freqs, eps_r=eps_r, plug=plug)
        results[name] = {"S11": S11.detach(), "S21": S21.detach(), "S11_ref": S11_ref, "S21_ref": S21_ref}
        what = "empty guide" if plug is None else f"plug εr = {eps_r} in z = ({plug[0]}, {plug[1]}) m"
        n_dofs = FunctionSpace(mesh, "N1curl", degree).n_dofs
        _print_case(f"WR-90, {what}, degree {degree}: n = {n}, {n_dofs} N1curl DOFs, "
                    f"{mesh.elements().shape[0]} tetrahedra", freqs, results[name])
    if plot is not None:
        _plot(results, plot)
    return results


def check() -> bool:
    """Check refinement, passivity and sensitivity to the permittivity of a short guide's plug.

    AD and FD combine the derivatives along the real and imaginary directions
    into one complex number each. The bound on the modulus of their difference
    is ``1e-6 * max(1, |FD|) + 1e-6 * |FD|``.
    """
    a, b, length = 0.02, 0.01, 0.03
    plug = (0.005, 0.015)
    freqs = (9e9, 10e9)
    meshes = {n: box_mesh(a, b, length, n, planes=plug) for n in (4, 8)}
    results = []

    def report(ok, message):
        print("PASS" if ok else "FAIL", message)
        results.append(ok)

    def sweep(n, eps):
        return solve_sweep(meshes[n], a, b, length, freqs, eps_r=eps, plug=plug, degree=1)

    lossy = 1.5 - 0.4j
    for eps in (1.5, lossy):
        reference = torch.stack(analytic(a, length, freqs, eps_r=eps, plug=plug))
        errors = {}
        for n in meshes:
            s11, s21 = sweep(n, eps)
            errors[n] = (torch.stack((s11, s21)) - reference).abs()
            if eps == 1.5:
                power = s11.abs().square() + s21.abs().square()
                for freq, value in zip(freqs, power.tolist()):
                    report(
                        value <= 1 + 1e-10,
                        f"{freq / 1e9:g} GHz n={n} real plug power {value:.12f} <= 1 + 1e-10",
                    )
        for index, name in enumerate(("S11", "S21")):
            for j, freq in enumerate(freqs):
                coarse, fine = errors[4][index, j].item(), errors[8][index, j].item()
                report(
                    math.isfinite(coarse) and fine <= 0.5 * coarse and fine < 0.08,
                    f"{freq / 1e9:g} GHz eps={eps} |{name} - exact| at n=8 {fine:.6e} "
                    f"<= 0.5 * {coarse:.6e} at n=4 and < 0.08",
                )

    def objectives(eps):
        s11, s21 = sweep(4, eps)
        values = torch.stack((s21.abs().square().sum(), s11.real.sum()))
        if not torch.isfinite(torch.cat((s11, s21, values))).all():
            report(
                False,
                f"n=4 eps={eps} expected finite amplitudes and objectives, got "
                f"{s11.tolist()}, {s21.tolist()}, {values.tolist()}",
            )
        return values

    eps = torch.tensor(lossy, dtype=torch.complex128, requires_grad=True)
    values = objectives(eps)
    # For a real objective, PyTorch returns d/d(Re eps) + i d/d(Im eps).
    h = 1e-5
    real = (objectives(lossy + h) - objectives(lossy - h)) / (2 * h)
    imag = (objectives(lossy + 1j * h) - objectives(lossy - 1j * h)) / (2 * h)
    differences = torch.complex(real, imag).tolist()
    for label, value, fd in zip(("sum |S21|^2", "sum Re S11"), values, differences):
        grad = None
        if value.requires_grad:
            grad = torch.autograd.grad(value, eps, retain_graph=True, allow_unused=True)[0]
        if grad is None:
            report(False, f"n=4 missing derivative, autograd cannot trace {label} to eps")
            continue
        ad = grad.item()
        tol = 1e-6 * max(1.0, abs(fd)) + 1e-6 * abs(fd)
        report(
            math.isfinite(abs(fd)) and abs(ad - fd) <= tol,
            f"n=4 eps={lossy} h={h:g} d({label})/d(Re eps, Im eps) "
            f"AD=({ad.real:.12f}, {ad.imag:.12f}) FD=({fd.real:.12f}, {fd.imag:.12f}) "
            f"|AD-FD| {abs(ad - fd):.6e} <= {tol:.6e}",
        )
    print("These frequencies do not test derivatives near a waveguide cutoff.")
    return all(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="S-parameters of a WR-90 waveguide, empty and with a "
                                                 "dielectric plug, against the analytic values.")
    parser.add_argument("--n", type=int, default=10, help="cells along the broad side (default 10)")
    parser.add_argument("--n-freq", type=int, default=9, help="frequencies from 8 to 10 GHz (default 9)")
    parser.add_argument("--plot", type=str, default=None, help="write a figure to this path")
    parser.add_argument("--degree", type=int, default=1,
                        help="degree of the Nédélec elements, 1 to 4 (default 1, the lowest order)")
    parser.add_argument(
        "--check",
        action="store_true",
        help="run a fixed CPU check of a short guide and its plug sensitivity",
    )
    args = parser.parse_args()
    if args.check:
        raise SystemExit(0 if check() else 1)
    main(n=args.n, n_freq=args.n_freq, plot=args.plot, degree=args.degree)
