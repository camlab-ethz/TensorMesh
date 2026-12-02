# Compressible Navier–Stokes (DG): Couette Flow and the Taylor–Green Vortex

Two examples of the viscous terms of the experimental `tensormesh.dg`
subpackage: `CompressibleNavierStokes` (constant viscosity and heat
conduction, discretised by the second scheme of Bassi and Rebay, BR2) on
periodic meshes (`Mesh.make_periodic`). Couette flow has an exact solution and
measures the order of accuracy with walls; the Taylor–Green vortex is the
transitional benchmark of the high-order CFD workshops.

## Couette flow (`couette.py`)

### Problem setup

- **PDE:** compressible Navier–Stokes equations of an ideal gas, $\gamma = 1.4$,
  $\mathrm{Pr} = 0.72$, $R = 1$, constant $\mu$, state $(\rho, \rho v_1, \rho v_2, E)$
- **Exact solution:** the steady flow between two isothermal walls at $T_w$,
  the lower one at rest and the upper one moving at $U_w$:
  $v_1 = U_w y / H$, $v_2 = 0$, $p = p_c$,
  $T = T_w + \frac{\mathrm{Pr}\,U_w^2}{2 c_p} \frac{y}{H}\left(1 - \frac{y}{H}\right)$,
  $\rho = p_c / (R T)$
- **Parameters:** $H = 1$, $p_c = T_w = 1$, wall Mach number
  $M_w = U_w / \sqrt{\gamma R T_w} = 0.4$, Reynolds number
  $\mathrm{Re} = \rho U_w H / \mu = 3$; the diffusive time is
  $\tau_d = H^2 / \mu = 6.34$
- **Geometry:** the strip $[0, 3/n] \times [0, 1]$ of $3 \times n$ squares
  split into two triangles each, built from connectivity, periodic in $x$
  (`mesh.make_periodic([3 / n, 0])`)
- **Boundary conditions:** `CompressibleNavierStokes.wall(temperature=1)` at
  $y = 0$ and `CompressibleNavierStokes.wall(velocity=[U_w, 0], temperature=1)`
  at $y = 1$
- **Discretization:** `"DG"` of degree $p$, HLLC, the default BR2 penalty
  $D + 2$, default quadrature orders
- **Time stepping:** `SSPRK3` with `law.time_step(u, t, cfl=0.5)` from the
  projected exact solution to $t = 0.25\,\tau_d$, the last step shortened

### Usage

```bash
python couette.py                  # CPU
python couette.py --device cuda
```

```python
from couette import run

out = run(n=4, degree=2)                              # {"error": tensor [4], "steps", "n_dofs", "t_end"}
out = run(n=2, degree=1, t_end=0.0)                   # the projection error, no step
out = run(n=2, degree=1, perturbation=0.1, t_end=3.17)  # v_1 perturbed by 0.1 U_w sin(pi y / H)
```

### Output

`main()` prints the `L2` errors of the four conserved variables at
$t = 0.25\,\tau_d$ and the observed orders. Measured on the CPU (`float64`,
8 threads):

| $p$ | $n$ | DOFs | steps | time | $\rho$ | $\rho v_1$ | $\rho v_2$ | $E$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 36 | 789 | 17 s | 5.26e-04 | 2.89e-04 | 1.18e-04 | 3.17e-03 |
| 1 | 4 | 72 | 2945 | 60 s | 9.83e-05 | 5.94e-05 | 1.14e-05 | 5.85e-04 |
| 2 | 2 | 72 | 2948 | 60 s | 1.41e-05 | 4.23e-05 | 1.95e-06 | 3.82e-05 |
| 2 | 4 | 144 | 11354 | 240 s | 1.73e-06 | 3.72e-06 | 2.38e-07 | 4.56e-06 |

The orders of the norm of the four errors are 2.44 for $p = 1$ and 3.26 for
$p = 2$ (expected $p + 1$). The meshes are tiny, but the runs are not cheap:
the step is set by the diffusive bound, which shrinks like
$h^2 / ((p + 1)^2 (p + 2)^2)$, so halving $h$ or raising $p$ by one makes
about four times as many steps.

Relaxation ($p = 1$, $n = 2$): with $v_1$ perturbed by
$0.1\,U_w \sin(\pi y / H)$ at the exact density and pressure, the error is
4.22e-02 at $t = 0$ (the projected exact solution: 2.05e-03). At
$t = 0.5\,\tau_d$ it is 3.25e-03, against 3.23e-03 for the unperturbed run,
which is the error of the scheme at this resolution: the errors of the two
runs differ by 3e-05, so the perturbation has decayed (the slowest mode of a
velocity perturbation decays like $e^{-\pi^2 t / \tau_d}$, by a factor of
about 140 over $0.5\,\tau_d$).

## Taylor–Green vortex (`taylor_green.py`)

### Problem setup

- **PDE:** compressible Navier–Stokes equations, $\gamma = 1.4$,
  $\mathrm{Pr} = 0.71$, zero bulk viscosity, $\mu = 1 / \mathrm{Re}$,
  $\mathrm{Re} = 1600$, gas constant 1
- **Initial state:** in the periodic box $[-\pi, \pi]^3$,
  $v = (\sin x \cos y \cos z, -\cos x \sin y \cos z, 0)$,
  $p = p_0 + \frac{1}{16}(\cos 2x + \cos 2y)(\cos 2z + 2)$, uniform
  temperature $T_0 = p_0 = 1 / (\gamma M_0^2)$ with $M_0 = 0.1$,
  $\rho = p / T_0$ (the case of the high-order CFD workshops)
- **Geometry:** $n^3$ cubes, six tetrahedra each, built from connectivity,
  periodic in the three directions
- **Discretization:** `"DG"` of degree $p$, HLLC, BR2 penalty $D + 2 = 5$
- **Time stepping:** `SSPRK3` with `law.time_step(u, t, cfl=0.5)` to $t = 20$
- **Diagnostics:** the kinetic energy $E_k = \frac{1}{|\Omega|}\int \rho |v|^2 / 2$
  and the dissipation rate $\varepsilon = \frac{1}{|\Omega|}\int \tau : \nabla v
  = \frac{2\mu}{|\Omega|}\int S^d : S^d$, with $\nabla v$ from
  `law.lifted_gradient` (the broken gradient alone underestimates it),
  recorded every `every` steps

### Usage

```bash
python taylor_green.py --n 8 --degree 2 --device cuda
```

```python
from taylor_green import run

out = run(n=16, degree=2, device="cuda", every=50)    # {"t", "kinetic_energy", "dissipation", "steps", "n_dofs"}
```

### Output

Three runs at $p = 2$ on one GH200 GPU (`float64`, diagnostics every 50 steps):

| $n$ | tetrahedra | DOFs | $\approx$ DOFs$^{1/3}$ | steps | time |
|---:|---:|---:|---:|---:|---:|
| 8 | 3072 | 30720 | 31 | 20038 | 22 min |
| 16 | 24576 | 245760 | 63 | 40549 | 43 min |
| 20 | 48000 | 480000 | 78 | 51142 | 61 min |

At these sizes a step costs 64 to 71 ms whatever the mesh (one GPU,
launch-bound); $n = 16$ is the largest of these meshes that ran within an hour.

| $t$ | $E_k$, $n = 8$ | $\varepsilon$, $n = 8$ | $E_k$, $n = 16$ | $\varepsilon$, $n = 16$ | $E_k$, $n = 20$ | $\varepsilon$, $n = 20$ |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.12499 | 0.00047 | 0.12500 | 0.00047 | 0.12500 | 0.00047 |
| 2 | 0.12369 | 0.00074 | 0.12394 | 0.00071 | 0.12395 | 0.00071 |
| 4 | 0.11760 | 0.00180 | 0.12090 | 0.00198 | 0.12121 | 0.00200 |
| 6 | 0.09643 | 0.00271 | 0.10690 | 0.00398 | 0.10954 | 0.00426 |
| 8 | 0.07421 | 0.00233 | 0.08678 | 0.00477 | 0.09002 | 0.00571 |
| 10 | 0.05713 | 0.00186 | 0.06362 | 0.00408 | 0.06731 | 0.00507 |
| 12 | 0.04485 | 0.00158 | 0.04744 | 0.00308 | 0.04927 | 0.00385 |
| 16 | 0.02882 | 0.00091 | 0.02849 | 0.00175 | 0.02915 | 0.00211 |
| 20 | 0.02066 | 0.00065 | 0.01890 | 0.00106 | 0.01938 | 0.00117 |

What these resolutions show:

- The start is exact to the accuracy of the projection: $E_k(0) = 0.125$, and
  $\varepsilon(0)$ equals the exact $3\mu/4 = 4.6875 \cdot 10^{-4}$ to 0.3 %
  ($n = 8$), 0.02 % ($n = 16$) and 0.007 % ($n = 20$), which needs the lifted
  gradient. Up to $t \approx 3$ the three runs agree to within 1 %.
- The transition is under-resolved. The dissipation rate $\varepsilon$ of the
  resolved scales peaks at 0.0027 ($t = 6.1$), 0.0048 ($t = 7.9$) and 0.0057
  ($t = 8.1$), while the kinetic energy falls at up to about 0.012 per unit time
  (centred differences of $E_k$ over two time units: 0.0123 at $t \approx 6$,
  0.0119 and 0.0118 at $t \approx 8$): the difference is dissipated by the
  numerical (HLLC) fluxes. The reference, a 512³ pseudo-spectral solution,
  peaks at about 0.0127 to 0.013 near $t = 9$ (read off the figure of the
  workshop's case description; its data file has no licence and is not part
  of the repository).
- With resolution, the peak of $\varepsilon$ grows and moves towards
  $t \approx 9$, as the workshop describes for its coarse grids: 64³ DOFs is a
  smoke test, 128³ shows the right shape of the curve and 256³ is needed to
  overlay the reference. On tetrahedra at $p = 2$ that is
  $n \approx 33$ and $n \approx 65$ (60 $n^3$ DOFs), beyond one GPU-hour here.
