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
python isentropic_vortex.py --periodic --beta 10.0828 --limiter --riemann rusanov --meshes 32 64
```

```python
from isentropic_vortex import run

out = run(n=32, degree=2, t_end=1.0)     # {"error": tensor [4], "steps": int, "n_dofs": int}
out = run(n=32, degree=3, t_end=20.0, periodic=True)
out = run(n=64, degree=2, periodic=True, beta=10.0828, limiter=True, riemann="rusanov")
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

## Positivity limiter and the low-density vortex

`run(..., limiter=True)` (`--limiter`) makes `PositivityLimiter` (see the
Sod section below) the stage hook: it limits the projection and every stage
value and checks them, and the time step is also bounded by
`limiter.time_step(u)`. Its positivity property needs the Rusanov flux
(`riemann="rusanov"`).

On the vortex of strength 5 the limiter changes nothing. In the periodic box
with the Rusanov flux, to $t = 1$, on $n = 16$ to 128 and $p = 1$ to 3, it
limits no cell, and the errors are those without it to the digits printed;
the observed orders are 2.02 to 2.25 at $p = 1$, 2.47 to 2.87 at $p = 2$ and
3.66 to 4.30 at $p = 3$.

`beta` (`--beta`) sets the strength of the vortex. At $\beta = 10.0828$
(`LOW_DENSITY_BETA`), the low-density vortex of Zhang and Shu
(*Positivity-preserving high order finite difference WENO schemes for
compressible Euler equations*, J. Comput. Phys. 231 (2012) 2245–2258), the
density at the centre is 7.8e-15 and the pressure 1.8e-20. The projection
of so steep a profile has a negative density or pressure at points near the
centre, so without the limiter `time_step` stops every run at $t = 0$
($n = 32$ to 256, $p = 1$ to 3). With the limiter (Rusanov, periodic box,
to $t = 1$) every run reaches the end:

| $p$ | $n$ | steps | `L2` $\rho$ | order | cells limited | min $\rho$ | min $p$ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32 | 219 | 1.091e-1 |  | 8307 | 3.71e-3 | 3.01e-16 |
| 1 | 64 | 443 | 2.465e-2 | 2.15 | 33306 | 1.52e-5 | 5.71e-18 |
| 1 | 128 | 874 | 5.190e-3 | 2.25 | 118428 | 1.45e-6 | 9.83e-20 |
| 1 | 256 | 1757 | 1.202e-3 | 2.11 | 351659 | 1.18e-10 | 2.77e-21 |
| 2 | 32 | 440 | 2.677e-2 |  | 7111 | 2.18e-3 | 1.20e-15 |
| 2 | 64 | 898 | 3.775e-3 | 2.83 | 19784 | 1.53e-4 | 8.64e-17 |
| 2 | 128 | 1792 | 6.460e-4 | 2.55 | 59719 | 3.64e-7 | 1.61e-18 |
| 2 | 256 | 3499 | 8.663e-5 | 2.90 | 96438 | 9.20e-8 | 6.05e-20 |
| 3 | 32 | 730 | 2.977e-2 |  | 6512 | 2.37e-4 | 6.66e-16 |
| 3 | 64 | 1456 | 4.640e-3 | 2.68 | 24729 | 6.44e-5 | 1.92e-17 |
| 3 | 128 | 2913 | 2.319e-4 | 4.32 | 56337 | 4.96e-7 | 2.96e-19 |
| 3 | 256 | 5825 | 7.384e-6 | 4.97 | 85656 | 1.61e-7 | 8.36e-21 |

The cells limited are summed over the calls of the limiter (three per
step), the minima taken over every point the residual evaluates in every
stage. The other variables converge alike (orders 2.06 to 2.24 at $p = 1$,
2.50 to 3.11 at $p = 2$, 2.85 to 5.36 at $p = 3$), and the integrals of the
conserved variables over the box change by at most 5.6e-14 of their value
over a run. NVIDIA RTX 4090, `float64`, torch 2.10.

# Sod's Shock Tube and the 1-2-3 Problem (DG, shock capturing, positivity limiter)

Shock capturing: `ArtificialViscosity` adds a viscosity
$\varepsilon_K \nabla u$, constant per cell, where a smoothness sensor (the
share of the top-degree modes in the modal energy of the density) says the
solution is not resolved, and the residual stays differentiable almost
everywhere. `PositivityLimiter` (opt-in, last part of this section) keeps
the density and the pressure positive.

## Problem Setup

- **PDE:** compressible Euler equations, $\gamma = 1.4$
- **Riemann problem (Sod):** left $(\rho, u, p) = (1, 0, 1)$, right
  $(0.125, 0, 0.1)$, the diaphragm at $s = 0.5$ of a strip of length 1, run to
  $t = 0.2$; the exact solution comes from the exact Riemann solver of Toro
  (chapter 4) in `sod.py` (star region $p^* = 0.30313$, $u^* = 0.92745$,
  $\rho^*_L = 0.42632$, $\rho^*_R = 0.26557$)
- **1-2-3 problem** (`problem="123"`, `--problem 123`) of Einfeldt, Munz,
  Roe and Sjögreen (*On Godunov-type methods near low densities*, J. Comput.
  Phys. 92 (1991) 273–295): left $(1, -2, 0.4)$, right $(1, 2, 0.4)$, two
  strong rarefactions that leave a region of low density and pressure
  between them (star region $\rho^* = 0.02185$, $p^* = 0.00189$, $u^* = 0$),
  run to $t = 0.15$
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
- **Discretization:** `"DG"` of degree 1 to 3, HLLC (`riemann="rusanov"`,
  `--riemann rusanov`: the Rusanov flux), `ArtificialViscosity()` with its
  defaults (density sensor, threshold offset 1.4, strength 0.25, one
  neighbour sweep; `shock_capturing=False`, `--no-shock-capturing`: none)
- **Time stepping:** `SSPRK3` with `law.time_step(u, t, cfl=0.5)`, which
  includes the artificial viscosity
- **Admissibility:** `AdmissibilityCheck` as the stage hook of `SSPRK3`
  checks every stage value: positive density and pressure at every point the
  residual evaluates (the cell quadrature points, both sides of every facet
  and the exterior states). A run that leaves that set stops there, before a
  NaN can appear, and reports the time and the point
- **Positivity limiter** (`limiter=True`, `--limiter`): `PositivityLimiter`
  with its check as the stage hook instead; the time step is the smaller of
  `law.time_step` and `limiter.time_step`, and a step with a stage value
  whose cell mean is not admissible is repeated with half the time step (at
  most three times)

## Usage

```bash
python sod.py                               # CPU: n = 50, 100, 200, p = 1, 2, aligned and rotated
python sod.py --meshes 100 --degrees 2 --device cuda
python sod.py --start sharp --meshes 16 50 100 200 --degrees 1 2
python sod.py --start sharp --meshes 16 50 100 200 --degrees 1 2 --limiter --riemann rusanov --no-shock-capturing
python sod.py --problem 123 --start sharp --limiter --riemann rusanov --no-shock-capturing
```

```python
from sod import run

out = run(n=100, degree=2, rotated=True)    # L1 errors, oscillations, minima, steps, ...
out = run(n=100, degree=1, start="sharp", limiter=True, riemann="rusanov", shock_capturing=False)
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

## Positivity limiter

`PositivityLimiter` is the limiter of Zhang, Xia and Shu
(*Maximum-principle-satisfying and positivity-preserving high order
discontinuous Galerkin schemes for conservation laws on triangular meshes*,
J. Sci. Comput. 50 (2012) 29–62). On every cell it scales the polynomial
towards its mean until the density and the pressure are positive at the
points that decide the next cell means: the quadrature points of the
residual and the points of a quadrature rule with positive weights. It
keeps the cell means, so the scheme stays conservative: in the runs below a
call changed the integral of a conserved variable over a cell by at most
1.3e-15 of the largest one, and over the strip by at most 4.2e-16.

With the Rusanov flux, no artificial viscosity, straight triangles and time
steps up to `limiter.time_step(u)`,
$\Delta t \, a_K |\partial K| / |K| \le \frac{2}{3} \hat w_1$ ($a_K$ the
largest $|v| + c$ at the cell and across its facets, $\hat w_1 = 1/2$ at
$p = 1$ and $1/6$ at $p = 2, 3$), `SSPRK3` with the limiter as its stage
hook keeps every cell mean admissible, and the limiter then every point.
At cfl 0.5, the step of `law.time_step` is about that bound at $p = 1$ and
1.5 times it at $p = 2$. With HLLC or the artificial viscosity the limiter acts
all the same, but nothing guarantees the cell means; `sod.py` would repeat a
step with half the time step (no run below needed it).

From the sharp start every run with the limiter reaches the final time, with
the density and the pressure positive at every point the residual evaluates
in every stage. Where the limiter acts, the smallest pressure is its floor,
$2 \cdot 10^{-14}$ to $4 \cdot 10^{-14}$ here ($10^{-15}$ to $8 \cdot 10^{-14}$
in the 1-2-3 runs below). The `L1` errors of the density at
$n = 16, 50, 100, 200$, their orders, the cells limited over a run, and what
the same runs do without the limiter:

| mesh | $p$ | flux, shock capturing | `L1` $\rho$ | orders | cells limited | without the limiter |
|---|---:|---|---|---|---|---|
| aligned | 1 | Rusanov, none | 1.62e-2, 6.03e-3, 3.18e-3, 1.75e-3 | 0.87, 0.92, 0.86 | 19 | stops in step 2 |
| aligned | 2 | Rusanov, none | 9.48e-3, 3.52e-3, 1.95e-3, 1.26e-3 | 0.87, 0.85, 0.63 | 277 to 3632 | stops in step 16 |
| rotated | 1 | Rusanov, none | 2.59e-2, 8.46e-3, 4.52e-3, 2.33e-3 | 0.98, 0.90, 0.96 | 0 | reaches the end |
| rotated | 2 | Rusanov, none | 1.78e-2, 7.10e-3, 4.58e-3, 4.00e-3 | 0.81, 0.63, 0.20 | 44 to 1904 | stops in step 20, 19, 235, 281 |
| aligned | 1 | HLLC, viscosity | 2.20e-2, 7.37e-3, 3.84e-3, 2.02e-3 | 0.96, 0.94, 0.93 | 10 | stops at the end of step 1 |
| aligned | 2 | HLLC, viscosity | 1.26e-2, 4.19e-3, 2.15e-3, 1.15e-3 | 0.97, 0.96, 0.90 | 0 | reaches the end |
| rotated | 1 | HLLC, viscosity | 2.95e-2, 9.78e-3, 5.17e-3, 2.60e-3 | 0.97, 0.92, 0.99 | 0 | reaches the end |
| rotated | 2 | HLLC, viscosity | 1.92e-2, 6.51e-3, 3.39e-3, 1.84e-3 | 0.95, 0.94, 0.88 | 0 | reaches the end |

The limiter does not damp oscillations. Without the artificial viscosity at
$p = 2$ the velocity oscillates (its excess total variation, halved, is 0.07
to 0.08 on the aligned strip and grows from 0.30 to 2.2 with $n$ on the
rotated one): on the rotated strip the density errors stall at $n = 200$,
and the velocity errors do not converge (3.1e-2, 2.8e-2, 3.0e-2 at
$n = 50, 100, 200$). Zhang, Xia and Shu combine the limiter with a TVB
limiter; here the artificial viscosity takes that part, outside the
positivity property, and with it the errors converge at first order on
both strips at both degrees. Where the viscosity alone keeps the state
admissible (all cases but the aligned strip at $p = 1$), the limiter
changes no cell; at $p = 2$ such a run takes more steps than without it,
the step of the limiter being the smaller one.

The 1-2-3 problem (`--problem 123`) leaves a region of low density and
pressure between its rarefactions. With the limiter, the Rusanov flux and
no artificial viscosity:

| mesh | $p$ | `L1` $\rho$ | orders | cells limited | min $\rho$ | without the limiter |
|---|---:|---|---|---|---:|---|
| aligned | 1 | 2.10e-2, 1.11e-2, 5.86e-3, 2.90e-3 | 0.56, 0.92, 1.01 | 1190 | 0.010 | stops in step 9 |
| aligned | 2 | 1.86e-2, 8.44e-3, 4.62e-3, 2.51e-3 | 0.69, 0.87, 0.88 | 1648 | 0.00175 | stops in step 8 |
| rotated | 1 | 5.59e-2, 1.71e-2, 8.28e-3, 3.18e-3 | 1.04, 1.05, 1.38 | 0 | 0.022 to 0.11 | reaches the end |
| rotated | 2 | 4.40e-2, 1.33e-2, 7.43e-3, 3.36e-3 | 1.05, 0.84, 1.15 | 432 to 816 | 0.017 to 0.047 | stops in step 16, 14, 16, 16 |

The exact solution has the density 0.022 in the star region. On the
aligned strip the smallest density and the cells limited are the same at
every $n$: a Riemann problem on a uniform strip, with a time step
proportional to $h$, is discretized self-similarly, so the first steps of
every run are those of the coarsest one in units of the mesh, and the
limiter acts only in those, where the sharp start undershoots most.

With HLLC and the artificial viscosity the 1-2-3 problem runs without the
limiter on both strips at $p = 1$ and 2 (`L1` $\rho$ at $n = 200$: 4.49e-3
and 2.54e-3 aligned, 4.83e-3 and 3.33e-3 rotated), and with it the limiter
changes no cell.

The Mach 3 forward-facing step (`forward_step.py`, next section) breaks down
without the limiter in its first steps.

# Mach 3 Forward-Facing Step (`forward_step.py`)

The wind tunnel of Woodward and Colella (*The numerical simulation of
two-dimensional fluid flow with strong shocks*, J. Comput. Phys. 54 (1984)
115–173): a Mach 3 flow against a step, with strong shocks, a Mach stem on
the top wall and a singular expansion around the corner of the step. Here
it tests the positivity limiter (experimental, like the DG solver).

## Problem Setup

- **Domain**: $[0, 3] \times [0, 1]$ without the step $[0.6, 3] \times [0, 0.2]$.
- **Initial and inflow state**: $(\rho, v, p) = (1.4, (3, 0), 1)$, Mach 3
  ($\gamma = 1.4$, sound speed 1), everywhere at $t = 0$ and at the left end.
- **Boundaries**: an outflow at the right end above the step, slip walls
  (`"wall"`) elsewhere. The exact solution leaves at supersonic speed, and
  the exterior state of the outflow is the interior state. At points where
  a numerical solution turns back there (near the top of the step), that
  state would let mass enter at a rate proportional to the state of the
  cell itself, which then grows without bound, so the exterior state at
  such points is that of a wall. This closure belongs to the example
  (`StepFlow`) and is no standard outflow condition: it suits this problem,
  whose exact solution leaves at supersonic speed, and it reflects any flow
  that turns back (see Results). A subsonic outflow needs a condition of its
  own, a prescribed pressure, say.
- **Final time**: $t = 4$, the time of the figures of Woodward and Colella.
- **Mesh**: squares of side $h = 1/n$ ($n$ a multiple of 5), each split into
  two triangles along its $(1, 1)$ diagonal: 32256 triangles at $n = 80$,
  8064 at $n = 40$.
- **Discretization**: `"DG"` of degree $p$, `SSPRK3`, HLLC and
  `ArtificialViscosity` with its defaults (`--riemann rusanov`,
  `--no-shock-capturing`: the Rusanov flux, no artificial viscosity), as in
  `sod.py`.
- **Positivity limiter** (default; `--no-limiter`: `AdmissibilityCheck`
  instead): `PositivityLimiter` with its check as the stage hook, the time
  step the smaller of `law.time_step` (cfl 0.5) and `limiter.time_step`, and
  a step with a stage value whose cell mean is inadmissible repeated with
  half the time step (three times at most).
- The corner of the step is not treated specially (Woodward and Colella
  modify their scheme near it, against the entropy layer that grows along
  the top of the step).

## Usage

```bash
python forward_step.py --n 20 --degree 1 --t-end 0.5              # CPU
python forward_step.py --n 80 --degree 1 --device cuda
python forward_step.py --n 40 --degree 2 --device cuda --riemann rusanov --no-shock-capturing
python forward_step.py --n 80 --degree 1 --device cuda --no-limiter   # stops in the first step
python forward_step.py --n 80 --degree 1 --device cuda --save step.npz   # the cell means at the end
```

```python
from forward_step import run

out = run(n=80, degree=1, device="cuda")
out["failure"], out["min_density"], out["min_pressure"], out["limited_cells"]
```

## Output

A line every `--progress` (0.5) units of time: the time, the steps, the
time step, the smallest density and pressure over every stage value so far
(at every point the residual evaluates), the cells limited so far (summed
over the calls) and the repeated steps; at the end the same, or the report
of the failure. `--save` writes the cell means of density and pressure and
the centroids of the cells.

## Results

Without the limiter every run stops in its first steps: the flow of the
impulsive start reflects off the face of the step, and a stage value has a
negative pressure in the cells in front of the face:

| $p$ | $h$ | flux, shock capturing | stops in | at | pressure |
|---:|---|---|---|---|---:|
| 1 | 1/80 | HLLC, viscosity | stage 2 of step 1 | interior facet, $x = (0.590, 0.140)$ | −0.92 |
| 1 | 1/80 | Rusanov, none | stage 2 of step 1 | interior facet, $x = (0.590, 0.065)$ | −0.92 |
| 2 | 1/40 | HLLC, viscosity | stage 2 of step 3 | interior facet, $x = (0.588, 0.175)$ | −0.079 |
| 2 | 1/40 | Rusanov, none | stage 2 of step 2 | bottom wall, $x = (0.588, 0)$ | −0.40 |

With the limiter no step is repeated, and three of the four runs reach
$t = 4$ (NVIDIA RTX 4090, `float64`, torch 2.10; the minima over every
point the residual evaluates in every stage value, where the smallest
pressure is the floor of the limiter):

| $p$ | $h$ | flux, shock capturing | reaches | steps | min $\rho$ | min $p$ | cells limited per call | time |
|---:|---|---|---|---:|---:|---:|---:|---:|
| 1 | 1/80 | HLLC, viscosity | $t = 4$ | 74491 | 0.142 | 4.6e-14 | 13 of 32256 | 47 min |
| 2 | 1/40 | HLLC, viscosity | $t = 4$ | 93191 | 0.323 | 3.1e-13 | 5.7 of 8064 | 54 min |
| 1 | 1/80 | Rusanov, none | $t = 3$ | 115926 | 4.6e-14 | 7.45e-15 | 299 of 32256 | 52 min |
| 2 | 1/40 | Rusanov, none | $t = 4$ | 96355 | 2.4e-7 | 4.1e-14 | 72 of 8064 | 39 min |

The run at $p = 1$ with the Rusanov flux is given at $t = 3$: it then slowed
down, and had not reached $t = 3.5$ when it was stopped 30 min later (the
half unit of time before took 13 min). A rerun with diagnostics shows why
(its steps differ, 94337 to $t = 3$, as the steps of this run depend on the
round-off): at points next to the top of the step ($y = 0.2$ to 0.213,
$x = 1.5$ to 2.3) the limiter holds the pressure at its floor, and the
largest velocity there, which it does not bound, grew from 8.2 at
$t = 2.75$ to 103 at $t = 3.2$, so that `limiter.time_step` fell from 7.4e-5 to 5.9e-6 and
`law.time_step` to 2.6e-5. At $h = 1/40$ such an episode (a velocity of 61
at $t = 2.5$) passed by $t = 3$, and that run reached $t = 4$.

With HLLC and the artificial viscosity the density stays above 0.14 at
every point, and the limiter acts in a few cells per call. At $t = 4$ the
flow has the structure of the figures of Woodward and Colella: the bow
shock about 0.3 in front of the step at the bottom wall, a Mach stem on the
top wall with its triple point near $(0.6, 0.75)$, the shock reflected from
there, which reflects again above the top of the step near $x = 1.3$ and at
the top wall near $x = 2.6$, and the expansion around the corner (the
density of the cell means is 0.42 to 6.3 at $p = 1$, 0.82 to 6.2 at
$p = 2$). Along the top of the step the solution is noisy, more at $p = 1$
than at $p = 2$: the corner is not treated.

With the Rusanov flux and no viscosity, the setting of the positivity
property, the limiter keeps every point admissible, but nothing damps the
oscillations. The density at points falls to 4.6e-14 at $p = 1$ (the
floor of the limiter is $10^{-13}$ times the mean of the cell) and to 2.4e-7
at $p = 2$, the limiter acts in many more cells, and the flow is not that of
Woodward and Colella. At $p = 2$ the bow shock stands further out, with its
triple point near $(0.9, 0.9)$, the flow is noisy along the top of the step,
and it turns back at the outflow, where the closure reflects it into a
shock that runs upstream (at $x = 2.95$ at $t = 4$).

The closure of the outflow decides whether the runs get to $t = 4$. With
the interior state outside at every point, the flow turns back at points of
the outflow next to the top of the step: from $t = 0.95$ at $p = 1$ with the
Rusanov flux, and from $t = 2.0$ with HLLC and the viscosity. The density
there then grows about tenfold every 0.05 units of time, to $10^4$ and
more, and the time step collapses. The limiter keeps those states positive
but cannot stop the growth. In the run at $p = 2$ with HLLC and the
viscosity no point turns back, and it is bitwise the same with both
closures.

# Cost of the Admissibility Check and the Positivity Limiter (`admissibility_cost.py`)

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

On triangles the script also times one call of `PositivityLimiter.limit`
and a step with the limiter as the stage hook (`law.time_step`, with its
check, `limiter.time_step` and the `SSPRK3` step, of the smaller of the two
time steps), without and with the check of the limiter
(`PositivityLimiter(law, check=True)`, as in the examples). The limiter
evaluates the state at its points and computes its scaling on every cell,
limited or not, so its cost does not depend on the state; a step calls it
three times (the state at the start of a step is the new state of the step
before, limited already).

| device | cells | shock capturing | one `limit` / `rhs` | step with the limiter | + its check |
|---|---|:---:|---:|---:|---:|
| NVIDIA RTX 4090 | 32768 triangles | no | 0.27–0.38 | +54 to +57 % | +80 to +83 % |
| NVIDIA RTX 4090 | 32768 triangles | yes | 0.18–0.23 | +27 to +33 % | +41 to +48 % |
| AMD EPYC 7H12, 8 threads ² | 8192 triangles | no | 0.46–1.14 | +49 to +103 % | +78 to +140 % |
| AMD EPYC 7H12, 8 threads ² | 8192 triangles | yes | 0.24–0.45 | +29 to +54 % | +40 to +58 % |

² Medians of 30 repetitions. A run with 10 repetitions timed `limit` within
a third of these and the overheads up to 44 points away.

The overheads are relative to the step without any check, $p = 1$ to 3. On
the GPU a call of `limit` costs about a quarter of a residual evaluation
without shock capturing and a fifth with it, and a step with the limiter
about 1.55 times a step without it (1.3 times with shock capturing). On the
CPU the limiter costs relatively more at $p = 2, 3$, up to about one
residual evaluation per call.
