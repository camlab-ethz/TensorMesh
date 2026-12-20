# Isentropic Vortex (DG, compressible Euler)

High-order discontinuous Galerkin for the compressible Euler equations with
the experimental `tensormesh.dg` subpackage: an isentropic vortex carried by a
uniform flow, an exact solution, used to measure the order of accuracy.

## Problem Setup

- **PDE:** compressible Euler equations of an ideal gas, $\gamma = 1.4$,
  state $(\rho, \rho v_1, \rho v_2, E)$
- **Exact solution:** with $x' = x - t$, $y' = y - t$, $r^2 = x'^2 + y'^2$, $\beta = 5$:
  $(v_1, v_2) = (1, 1) + \frac{\beta}{2\pi} e^{(1 - r^2)/2} (-y', x')$,
  $T = 1 - \frac{(\gamma - 1)\beta^2}{8\gamma\pi^2} e^{1 - r^2}$,
  $\rho = T^{1/(\gamma-1)}$, $p = \rho^\gamma$
- **Geometry:** the square $[-10, 10]^2$, $n \times n$ squares split into two
  triangles each, built from connectivity (no gmsh)
- **Boundary conditions:** every boundary facet has the exact solution as its
  exterior state
- **Discretization:** `"DG"` of degree 1 to 3 (`FunctionSpace(mesh, "DG", p)`),
  `CompressibleEuler` with the HLLC flux, default quadrature orders
- **Time stepping:** `SSPRK3` with `law.time_step(u, t, cfl=0.3)`, the last
  step shortened to end at `t_end`

## Usage

```bash
python isentropic_vortex.py                  # CPU, t_end = 1
python isentropic_vortex.py --device cuda
python isentropic_vortex.py --periodic --t-end 20 --degrees 3   # one period in the periodic box
```

```python
from isentropic_vortex import run

out = run(n=32, degree=2, t_end=1.0)     # {"error": tensor [4], "steps": int, "n_dofs": int}
out = run(n=32, degree=3, t_end=20.0, periodic=True)
```

## Output

For degrees 1 to 3 on two meshes, the `L2` errors of the four conserved
variables at `t_end` and the observed orders, which approach `degree + 1`.

## Periodic box

With `periodic=True` (`--periodic`) the square is made periodic,
`mesh.make_periodic([20, 0], [0, 20])`, so that every facet of a side is glued
to its image on the opposite side and becomes an interior facet: the law has
no boundary group, and the exact solution is the vortex wrapped into the box,
$x' = ((x - t + 10) \bmod 20) - 10$ and likewise $y'$ (at the boundary of
$[-10, 10]^2$ the vortex differs from the uniform flow by $e^{-49.5}$). After
one period, $t = 20$, the vortex is back where it started; with degree 3,
HLLC and `cfl = 0.3` the `L2` errors are

| $n$ | DOFs | steps | $\rho$ | $\rho v_1$ | $\rho v_2$ | $E$ |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 5120 | 6043 | 3.93e-02 | 7.31e-02 | 7.03e-02 | 1.62e-01 |
| 32 | 20480 | 12161 | 1.54e-03 | 3.17e-03 | 2.84e-03 | 6.93e-03 |

observed orders 4.68, 4.53, 4.63, 4.55 (the coarse mesh, `h = 1.25`, barely
resolves the vortex, whose core radius is about 1; the expected order is 4).

# Sod's Shock Tube (DG, shock capturing)

Shock capturing without limiters: `ArtificialViscosity` adds a viscosity
$\varepsilon_K \nabla u$, constant per cell, where a smoothness sensor (the
share of the top-degree modes in the modal energy of the density) says the
solution is not resolved, and the residual stays differentiable almost
everywhere.

## Problem Setup

- **PDE:** compressible Euler equations, $\gamma = 1.4$
- **Riemann problem (Sod):** left $(\rho, u, p) = (1, 0, 1)$, right
  $(0.125, 0, 0.1)$, the diaphragm at $s = 0.5$ of a strip of length 1, run to
  $t = 0.2$; the exact solution comes from the exact Riemann solver of Toro
  (chapter 4) in `sod.py` (star region $p^* = 0.30313$, $u^* = 0.92745$,
  $\rho^*_L = 0.42632$, $\rho^*_R = 0.26557$)
- **Geometry:** a strip two squares wide, each square split into two triangles,
  built from connectivity: *aligned* (the squares along the strip) or
  *rotated* (the strip along the diagonal of the squares: no edge parallel to
  the waves)
- **Boundary conditions:** slip walls on the long sides, the initial left and
  right states as exterior states at the ends
- **Initial state:** constant per cell, the cell means of the Riemann data
  smoothed over half a cell (`start="smoothed"`, the default) or of the
  Riemann data themselves (`start="sharp"`). A jump that lies on facets is
  invisible to the sensor (constant cells), and the first step of an
  unlimited DG scheme at $p = 1$ then drives the pressure next to the jump
  negative before any viscosity can act
- **Discretization:** `"DG"` of degree 1 to 3, HLLC,
  `ArtificialViscosity()` with its defaults (density sensor, threshold
  offset 1.4, strength 0.25, one neighbour sweep)
- **Time stepping:** `SSPRK3` with `law.time_step(u, t, cfl=0.5)`, which
  includes the artificial viscosity
- **Admissibility:** `AdmissibilityCheck` as the stage hook of `SSPRK3`
  checks every stage value: positive density and pressure at every point the
  residual evaluates (the cell quadrature points, both sides of every facet
  and the exterior states). A run that leaves that set stops there, before a
  NaN can appear, and reports the time and the point

## Usage

```bash
python sod.py                               # CPU: n = 50, 100, 200, p = 1, 2, aligned and rotated
python sod.py --meshes 100 --degrees 2 --device cuda
python sod.py --start sharp --meshes 16 50 100 200 --degrees 1 2
```

```python
from sod import run

out = run(n=100, degree=2, rotated=True)    # L1 errors, oscillations, minima, steps, ...
```

## Output

`run(n, degree, rotated)` with the defaults, `float64` on the CPU, at
$t = 0.2$: the `L1` errors per unit length, their observed order (density),
the oscillations of the profiles (the total variation in excess of the exact
one, halved), the overshoot of the velocity, the smallest density and
pressure over the whole run at every point the residual evaluates, in every
stage (exact: 0.125 and 0.1), and the factor by which the artificial
viscosity shortens the mean time step.

| mesh | $p$ | $n$ | steps | `L1` $\rho$ | `L1` $u$ | `L1` $p$ | order $\rho$ | osc. $\rho$ | osc. $u$ | over. $u$ | min $\rho$ | min $p$ | $\Delta t$ factor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| aligned | 1 | 50 | 710 | 9.09e-3 | 1.64e-2 | 7.73e-3 | | 0.026 | 0.16 | 0.034 | 0.095 | 0.057 | 1.65 |
| aligned | 1 | 100 | 1440 | 4.70e-3 | 9.12e-3 | 3.91e-3 | 0.95 | 0.027 | 0.18 | 0.039 | 0.095 | 0.057 | 1.63 |
| aligned | 1 | 200 | 2902 | 2.46e-3 | 5.19e-3 | 1.95e-3 | 0.94 | 0.029 | 0.20 | 0.041 | 0.095 | 0.057 | 1.62 |
| aligned | 2 | 50 | 1803 | 7.62e-3 | 1.32e-2 | 6.68e-3 | | 0.013 | 0.091 | 0.016 | 0.096 | 0.065 | 2.26 |
| aligned | 2 | 100 | 3716 | 3.98e-3 | 6.97e-3 | 3.40e-3 | 0.94 | 0.020 | 0.094 | 0.0070 | 0.096 | 0.065 | 2.28 |
| aligned | 2 | 200 | 7545 | 2.13e-3 | 3.92e-3 | 1.80e-3 | 0.91 | 0.023 | 0.11 | 0.0043 | 0.096 | 0.065 | 2.30 |
| aligned | 3 | 50 | 3838 | 7.34e-3 | 1.18e-2 | 6.41e-3 | | 0.0026 | 0.038 | 0.0044 | 0.113 | 0.080 | 2.87 |
| aligned | 3 | 100 | 7931 | 3.83e-3 | 6.22e-3 | 3.25e-3 | 0.94 | 0.013 | 0.039 | 0.0013 | 0.113 | 0.080 | 2.91 |
| aligned | 3 | 200 | 16124 | 2.06e-3 | 3.17e-3 | 1.73e-3 | 0.90 | 0.019 | 0.074 | 0.0017 | 0.113 | 0.080 | 2.93 |
| rotated | 1 | 50 | 695 | 1.05e-2 | 1.80e-2 | 9.02e-3 | | 0.028 | 0.14 | 0.041 | 0.101 | 0.061 | 1.63 |
| rotated | 1 | 100 | 1415 | 5.45e-3 | 9.40e-3 | 4.53e-3 | 0.95 | 0.032 | 0.17 | 0.039 | 0.101 | 0.061 | 1.60 |
| rotated | 1 | 200 | 2850 | 2.82e-3 | 4.54e-3 | 2.27e-3 | 0.95 | 0.029 | 0.14 | 0.033 | 0.100 | 0.061 | 1.58 |
| rotated | 2 | 50 | 2003 | 8.45e-3 | 1.41e-2 | 7.24e-3 | | 0.018 | 0.12 | 0.026 | 0.108 | 0.071 | 2.41 |
| rotated | 2 | 100 | 4163 | 4.25e-3 | 7.45e-3 | 3.64e-3 | 0.99 | 0.014 | 0.10 | 0.026 | 0.108 | 0.071 | 2.45 |
| rotated | 2 | 200 | 8480 | 2.14e-3 | 3.62e-3 | 1.77e-3 | 0.99 | 0.015 | 0.096 | 0.020 | 0.108 | 0.071 | 2.47 |
| rotated | 3 | 50 | 3821 | 8.72e-3 | 1.37e-2 | 7.72e-3 | | 0.0044 | 0.030 | 0.0077 | 0.110 | 0.084 | 2.85 |
| rotated | 3 | 100 | 7963 | 4.50e-3 | 6.94e-3 | 3.96e-3 | 0.95 | 0.010 | 0.041 | 0.0037 | 0.108 | 0.082 | 2.90 |
| rotated | 3 | 200 | 16202 | 2.39e-3 | 3.54e-3 | 2.02e-3 | 0.92 | 0.013 | 0.041 | 0.00074 | 0.109 | 0.083 | 2.92 |

The `L1` errors converge at first order, as they must across a shock, and
the velocity oscillations shrink with the degree (0.14 to 0.20 at $p = 1$,
0.09 to 0.12 at $p = 2$, 0.03 to 0.07 at $p = 3$). The aligned and rotated
meshes give errors within 20 % of each other. Without
shock capturing (`run(..., shock_capturing=False)`) the same start runs at
$p = 1$ with larger velocity oscillations (0.29 and 0.42 aligned, 0.22 and
0.20 rotated, at $n = 50, 100$) and blows up at $p = 2$ and $p = 3$ within
216 to 400 steps on every mesh.

The artificial viscosity is not a positivity limiter. From the sharp start
(`--start sharp`) the aligned strip at $p = 1$ stops at the end of its first
step on every mesh ($n = 16$ to 200): the pressure is −0.035 at a point of a
wall facet of the cell right of the jump, and the smallest density 0.013.
On the rotated strip, where the cells the diaphragm cuts take mixed means,
$p = 1$ runs to $t = 0.2$, and so does $p = 2$ on both strips, with errors
of first order (the smallest values over the four meshes):

| mesh | $p$ | `L1` $\rho$, $n = 16, 50, 100, 200$ | min $\rho$ | min $p$ |
|---|---:|---|---:|---:|
| aligned | 1 | stops at the end of the first step | | |
| rotated | 1 | 2.95e-2, 9.78e-3, 5.17e-3, 2.60e-3 | 0.074 | 0.044 |
| aligned | 2 | 1.26e-2, 4.18e-3, 2.15e-3, 1.15e-3 | 0.045 | 0.017 |
| rotated | 2 | 1.92e-2, 6.51e-3, 3.39e-3, 1.84e-3 | 0.099 | 0.071 |

Stronger problems need a positivity limiter, which `tensormesh.dg` does not
have. The Mach 3 forward-facing step of Woodward and Colella, for one, breaks
down within $t = 0.05$ of $t = 4$ at $p = 1$ ($h = 1/80$) and $p = 2$
($h = 1/40$). The impulsive start fails at the step face, in the first stage
at $p = 1$ and after three steps at $p = 2$. Starts with the velocity slowed
near the face over 3 or 10 cells fail at the stagnation corner, where the
bottom wall meets the face: the pressure turns negative at facet points of
compressed cells while it stays positive at the cell points. At $p = 1$ these
failures come at the same time with half the time step, nearly the same time
without shock capturing, and a little later with twice the strength or the
pressure sensor.

# Cost of the Admissibility Check (`admissibility_cost.py`)

`law.time_step` of a compressible law checks, by default, the states it
evaluates for its wave speeds anyway (`check=False` turns this off), and
`AdmissibilityCheck` as a stage hook checks every stage value as well, three
per step of `SSPRK3`. `admissibility_cost.py` times a step (`time_step` and
an `SSPRK3` step) without any check, with the check of `time_step` and with
the stage hook as well, on the isentropic vortex in the unit square (two
triangles per square) or the unit cube (six tetrahedra per cube) with slip
walls, `float64`, $p = 1$ to 3 (the ranges below are over the degrees).

```bash
python admissibility_cost.py                     # CPU
python admissibility_cost.py --device cuda
```

| device | cells | shock capturing | one check / `rhs` | `time_step` check | + stage hook |
|---|---|:---:|---:|---:|---:|
| NVIDIA RTX 4090 | 32768 triangles | no | 0.22–0.23 | +2.6 to +2.8 % | +35 to +41 % |
| NVIDIA RTX 4090 | 32768 triangles | yes | 0.14–0.15 | +1.5 to +1.7 % | +15 to +20 % |
| NVIDIA RTX 4090 | 48000 tetrahedra | no | 0.29–0.37 | +4.8 to +6.3 % | +31 to +39 % |
| NVIDIA RTX 4090 | 48000 tetrahedra | yes | 0.10–0.13 | +1.8 to +2.4 % | +12 to +15 % |
| AMD EPYC 7H12, 8 threads | 8192 triangles | no | 0.40–0.43 | +6.0 to +8.1 % ¹ | +34 to +39 % ¹ |
| AMD EPYC 7H12, 8 threads | 8192 triangles | yes | 0.15–0.19 | +1.2 to +2.5 % | +15 to +18 % |
| AMD EPYC 7H12, 8 threads | 10368 tetrahedra | no | 0.35–0.38 | +1.1 to +7.6 % | +31 to +42 % |
| AMD EPYC 7H12, 8 threads | 10368 tetrahedra | yes | 0.13–0.15 | +2.1 to +2.4 % | +12 to +18 % |

¹ $p = 2, 3$; at $p = 1$ the step without checks timed slower than with
them, by noise.

torch 2.10. The check of `time_step` adds a few per cent to a step, the
stage hook +31 to +42 % without shock capturing and +12 to +20 % with it. A
single check costs a tenth to two fifths of a residual evaluation: it
evaluates the states at the same points, but no fluxes.
