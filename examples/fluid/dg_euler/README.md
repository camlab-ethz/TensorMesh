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
- **Initial state:** the cell means of the Riemann data smoothed over half a
  cell. A jump that lies on facets is invisible to the sensor (constant
  cells), and the first step of an unlimited DG scheme at $p = 1$ then drives
  the pressure in the next cell negative before any viscosity can act
- **Discretization:** `"DG"` of degree 1 to 3, HLLC,
  `ArtificialViscosity()` with its defaults (density sensor, threshold
  offset 1.4, strength 0.25, one neighbour sweep)
- **Time stepping:** `SSPRK3` with `law.time_step(u, t, cfl=0.5)`, which
  includes the artificial viscosity

## Usage

```bash
python sod.py                               # CPU: n = 50, 100, 200, p = 1, 2, aligned and rotated
python sod.py --meshes 100 --degrees 2 --device cuda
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
pressure at the quadrature points over the whole run (exact: 0.125 and 0.1)
and the factor by which the artificial viscosity shortens the mean time step.

| mesh | $p$ | $n$ | steps | `L1` $\rho$ | `L1` $u$ | `L1` $p$ | order $\rho$ | osc. $\rho$ | osc. $u$ | over. $u$ | min $\rho$ | min $p$ | $\Delta t$ factor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| aligned | 1 | 50 | 710 | 9.09e-3 | 1.64e-2 | 7.73e-3 | | 0.026 | 0.16 | 0.034 | 0.106 | 0.078 | 1.65 |
| aligned | 1 | 100 | 1440 | 4.70e-3 | 9.12e-3 | 3.91e-3 | 0.95 | 0.027 | 0.18 | 0.039 | 0.106 | 0.078 | 1.63 |
| aligned | 1 | 200 | 2902 | 2.46e-3 | 5.19e-3 | 1.95e-3 | 0.94 | 0.029 | 0.20 | 0.041 | 0.106 | 0.078 | 1.62 |
| aligned | 2 | 50 | 1803 | 7.62e-3 | 1.32e-2 | 6.68e-3 | | 0.013 | 0.091 | 0.016 | 0.104 | 0.079 | 2.26 |
| aligned | 2 | 100 | 3716 | 3.98e-3 | 6.97e-3 | 3.40e-3 | 0.94 | 0.020 | 0.094 | 0.0070 | 0.104 | 0.079 | 2.28 |
| aligned | 2 | 200 | 7545 | 2.13e-3 | 3.92e-3 | 1.80e-3 | 0.91 | 0.023 | 0.11 | 0.0043 | 0.104 | 0.079 | 2.30 |
| aligned | 3 | 50 | 3838 | 7.34e-3 | 1.18e-2 | 6.41e-3 | | 0.0026 | 0.038 | 0.0044 | 0.113 | 0.084 | 2.87 |
| aligned | 3 | 100 | 7931 | 3.83e-3 | 6.22e-3 | 3.25e-3 | 0.94 | 0.013 | 0.039 | 0.0013 | 0.113 | 0.084 | 2.91 |
| aligned | 3 | 200 | 16124 | 2.06e-3 | 3.17e-3 | 1.73e-3 | 0.90 | 0.019 | 0.074 | 0.0017 | 0.113 | 0.084 | 2.93 |
| rotated | 1 | 50 | 695 | 1.05e-2 | 1.80e-2 | 9.02e-3 | | 0.028 | 0.14 | 0.041 | 0.111 | 0.084 | 1.63 |
| rotated | 1 | 100 | 1415 | 5.45e-3 | 9.40e-3 | 4.53e-3 | 0.95 | 0.032 | 0.17 | 0.039 | 0.111 | 0.084 | 1.60 |
| rotated | 1 | 200 | 2850 | 2.82e-3 | 4.54e-3 | 2.27e-3 | 0.95 | 0.029 | 0.14 | 0.033 | 0.111 | 0.084 | 1.58 |
| rotated | 2 | 50 | 2003 | 8.45e-3 | 1.41e-2 | 7.24e-3 | | 0.018 | 0.12 | 0.026 | 0.114 | 0.085 | 2.41 |
| rotated | 2 | 100 | 4163 | 4.25e-3 | 7.45e-3 | 3.64e-3 | 0.99 | 0.014 | 0.10 | 0.026 | 0.114 | 0.085 | 2.45 |
| rotated | 2 | 200 | 8480 | 2.14e-3 | 3.62e-3 | 1.77e-3 | 0.99 | 0.015 | 0.096 | 0.020 | 0.114 | 0.085 | 2.47 |
| rotated | 3 | 50 | 3821 | 8.72e-3 | 1.37e-2 | 7.72e-3 | | 0.0044 | 0.030 | 0.0077 | 0.116 | 0.088 | 2.85 |
| rotated | 3 | 100 | 7963 | 4.50e-3 | 6.94e-3 | 3.96e-3 | 0.95 | 0.010 | 0.041 | 0.0037 | 0.116 | 0.088 | 2.90 |
| rotated | 3 | 200 | 16202 | 2.39e-3 | 3.54e-3 | 2.02e-3 | 0.92 | 0.013 | 0.041 | 0.00074 | 0.116 | 0.088 | 2.92 |

The `L1` errors converge at first order, as they must across a shock, and
the velocity oscillations shrink with the degree (0.14 to 0.20 at $p = 1$,
0.09 to 0.12 at $p = 2$, 0.03 to 0.07 at $p = 3$). The aligned and rotated
meshes give errors within 20 % of each other. Without
shock capturing (`run(..., shock_capturing=False)`) the same start runs at
$p = 1$ with larger velocity oscillations (0.29 and 0.42 aligned, 0.22 and
0.20 rotated, at $n = 50, 100$) and blows up at $p = 2$ and $p = 3$ within
216 to 400 steps on every mesh. The artificial viscosity is not a positivity
limiter: from a jump that lies on facets, or from the `L2` projection of the
sharp step, $p = 1$ fails within a few steps with or without it.

# Forward-Facing Step (Mach 3, DG, shock capturing)

## Problem Setup

- **PDE:** compressible Euler equations, $\gamma = 1.4$
- **Geometry:** the wind tunnel $[0, 3] \times [0, 1]$ with a step of height
  0.2 at $x = 0.6$ (Emery 1968; Woodward and Colella 1984), squares of side
  $1/n$ split into two triangles each, minus the step, built from
  connectivity
- **Initial and inflow state:** $(\rho, v_1, v_2, p) = (1.4, 3, 0, 1)$ (Mach
  3); supersonic outflow at $x = 3$ (the exterior state is the interior
  one); slip walls elsewhere
- **Discretization:** `"DG"`, HLLC, `ArtificialViscosity()` with its
  defaults; nothing special at the corner of the step (a singular expansion
  point: Woodward and Colella reset the entropy there, which is not
  differentiable)
- **Time stepping:** `SSPRK3` with `law.time_step(u, t, cfl=0.5)` to $t = 4$

## Usage

```bash
python forward_step.py --n 40 --degree 1                                   # CPU, coarse
python forward_step.py --n 80 --degree 1 --device cuda --plot forward_step.png
```

## Output

STEP_RESULT
