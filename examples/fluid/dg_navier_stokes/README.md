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

out = run(n=4, degree=2)                              # {"error": tensor [4] per unit area, "steps", "n_dofs", "t_end"}
out = run(n=2, degree=1, t_end=0.0)                   # the projection error, no step
out = run(n=2, degree=1, perturbation=0.1, t_end=3.17)  # v_1 perturbed by 0.1 U_w sin(pi y / H)
```

### Output

`main()` prints the `L2` errors of the four conserved variables at
$t = 0.25\,\tau_d$ per unit area, $\|u_h - u\|_{L^2(\Omega_n)} / \sqrt{|\Omega_n|}$
(the root mean square over the strip: its area $3H/n$ halves with each
refinement, and the plain norm would add $1/2$ to every observed order), and
the observed orders. Measured on the CPU (`float64`, 72 threads):

| $p$ | $n$ | DOFs | steps | time | $\rho$ | $\rho v_1$ | $\rho v_2$ | $E$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 36 | 789 | 15 s | 4.29e-04 | 2.36e-04 | 9.65e-05 | 2.59e-03 |
| 1 | 4 | 72 | 2945 | 55 s | 1.14e-04 | 6.86e-05 | 1.32e-05 | 6.76e-04 |
| 2 | 2 | 72 | 2948 | 55 s | 1.15e-05 | 3.46e-05 | 1.59e-06 | 3.12e-05 |
| 2 | 4 | 144 | 11354 | 221 s | 1.99e-06 | 4.29e-06 | 2.75e-07 | 5.26e-06 |

The orders of the norm of the four errors are 1.94 for $p = 1$ and 2.76 for
$p = 2$ (expected $p + 1$); per component 1.92, 1.78, 2.87, 1.94 and 2.53,
3.01, 2.53, 2.57 on these two coarse meshes (two and four cells across the
channel). The meshes are tiny, but the runs are not cheap: the step is set by
the diffusive bound, which shrinks like $h^2 / ((p + 1)^2 (p + 2)^2)$, so
halving $h$ or raising $p$ by one makes about four times as many steps.

Relaxation ($p = 1$, $n = 2$): $v_1$ perturbed by $0.1\,U_w \sin(\pi y / H)$
at the exact density and pressure. The difference of the states of the
perturbed and the unperturbed run, $\|u_\text{pert} - u_\text{unpert}\|$ per
unit area, falls from 3.44e-02 at $t = 0$ to 1.08e-04 at $t = 0.5\,\tau_d$
(1579 steps), a factor of 318, more than the factor
$e^{\pi^2 / 2} \approx 140$ of the slowest mode of the continuous problem.
Both runs end at the error of the scheme at this resolution: from 3.44e-02 to
2.66e-03 (perturbed) and from 1.67e-03 to 2.64e-03 (unperturbed), per unit
area.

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
- **Time stepping:** `SSPRK3` with `law.time_step(u, t, cfl=0.5)` to $t = 20$;
  the last step ends at $t = 20$ and absorbs a remainder shorter than a tenth
  of a step, so no sliver of a step enters a derivative of the history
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

The last two columns are the reference: the 512³ pseudo-spectral solution of
the first high-order CFD workshop (incompressible; its dissipation rate is
$-dE_k/dt$), read from the file `spectral_Re1600_512.gdiag` of
<https://cfd.ku.edu/hiocfd/data.tgz> at the same times (19.99 for 20). The
data have no licence: only these numbers are quoted, the file is not part of
the repository.

| $t$ | $E_k$, $n = 8$ | $\varepsilon$, $n = 8$ | $E_k$, $n = 16$ | $\varepsilon$, $n = 16$ | $E_k$, $n = 20$ | $\varepsilon$, $n = 20$ | $E_k$, ref. | $-dE_k/dt$, ref. |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.12499 | 0.00047 | 0.12500 | 0.00047 | 0.12500 | 0.00047 | 0.12500 | 0.00047 |
| 2 | 0.12369 | 0.00074 | 0.12394 | 0.00071 | 0.12395 | 0.00071 | 0.12392 | 0.00071 |
| 4 | 0.11760 | 0.00180 | 0.12090 | 0.00198 | 0.12121 | 0.00200 | 0.12151 | 0.00207 |
| 6 | 0.09643 | 0.00271 | 0.10690 | 0.00398 | 0.10954 | 0.00426 | 0.11358 | 0.00553 |
| 8 | 0.07421 | 0.00233 | 0.08678 | 0.00477 | 0.09002 | 0.00571 | 0.09829 | 0.01037 |
| 10 | 0.05713 | 0.00186 | 0.06362 | 0.00408 | 0.06731 | 0.00507 | 0.07448 | 0.01127 |
| 12 | 0.04485 | 0.00158 | 0.04744 | 0.00308 | 0.04927 | 0.00385 | 0.05444 | 0.00836 |
| 16 | 0.02882 | 0.00091 | 0.02849 | 0.00175 | 0.02915 | 0.00211 | 0.03251 | 0.00362 |
| 20 | 0.02066 | 0.00065 | 0.01890 | 0.00106 | 0.01938 | 0.00117 | 0.02157 | 0.00187 |

What these resolutions show:

- The start is exact to the accuracy of the projection: $E_k(0) = 0.125$, and
  $\varepsilon(0)$ equals the exact $3\mu/4 = 4.6875 \cdot 10^{-4}$ to 0.3 %
  ($n = 8$), 0.02 % ($n = 16$) and 0.007 % ($n = 20$), which needs the lifted
  gradient. Up to $t \approx 3$ the kinetic energies of the three runs agree
  to within 1 %, and those of $n = 16$ and 20 stay within 0.5 % of the
  reference up to $t = 4$.
- The transition is under-resolved. The dissipation rate $\varepsilon$ of the
  resolved scales peaks at 0.0027 ($t = 6.1$), 0.0048 ($t = 7.9$) and 0.0057
  ($t = 8.1$), while the kinetic energy falls at up to about 0.012 per unit time
  (centred differences of $E_k$ over two time units: 0.0123 at $t \approx 6$,
  0.0119 and 0.0118 at $t \approx 8$): the difference is dissipated by the
  numerical (HLLC) fluxes. The reference dissipation rate peaks at 0.01286 at
  $t = 8.97$ (in the data file; the workshop's case description shows the same
  curve in a figure).
- With resolution, the peak of $\varepsilon$ grows and moves towards
  $t \approx 9$, as the workshop describes for its coarse grids: 64³ DOFs is a
  smoke test, 128³ shows the right shape of the curve and 256³ is needed to
  overlay the reference. On tetrahedra at $p = 2$ that is
  $n \approx 33$ and $n \approx 65$ (60 $n^3$ DOFs), beyond one GPU-hour here.

## BR2 on distorted curved cells (`curved_cells.py`)

The viscous terms (the second scheme of Bassi and Rebay, BR2) are symmetric
and negative semi-definite on straight cells for a penalty above the number
of facets. On curved cells the physical gradient of a mapped polynomial is no
longer a polynomial, it is not in the lifting space, and neither property
holds. This study measures how far the stable time step falls with the
distortion of the cells, and calibrates the warning of
`ConservationLaw.scaled_jacobian` (`min det J / max det J` per cell).

### Problem setup

- **PDE:** the heat equation $\partial_t u = \Delta u$ with homogeneous
  Dirichlet data (`LinearAdvection` with a zero velocity, `diffusion=1`,
  `inflow=0`), `"DG"` of degree $p = 1$ to 4, the default penalty $D + 2$ and
  rules
- **Cells:** quadratic triangles (`triangle6`) mapped from the reference
  triangle by `A`: $x = r + a\,r(1 - r - s)$; `B`: $x = r - b\,r(1 - r)$;
  `bulge`: the edge opposite the right angle moved by $c$ at its midpoint;
  `shear`: $x = r + d s^2$ ($\det J = 1$); as one cell (every facet on the
  boundary) and as the reference triangle refined into 16 cells and mapped
  (`patch`), and `random`: the unit square as $4 \times 4$ squares of two
  triangles whose edge nodes are moved by $\delta h$ in random directions
- **Measured:** the eigenvalues of the semidiscrete operator (`rhs` applied
  to the unit vectors), the spectral radius of one `SSPRK3` step at
  `law.time_step(u)` (`cfl = 0.5`) and the largest stable `cfl` of `SSPRK3`
  (a scan of $|R(\mathrm{cfl}\,\Delta t_1 \lambda)| \le 1$), at the default
  penalty, at twice the penalty and with both quadrature orders raised by 6

### Usage

```bash
python curved_cells.py                     # every family, p = 1 to 4
python curved_cells.py --families A B --degrees 3
python curved_cells.py --penalties         # the penalty on the single cell B, b = 0.99
```

### Output

The largest stable `cfl` of `SSPRK3` at the default penalty (`time_step`
uses 0.5), for some of the cases (`float64`, CPU):

| family | value | mesh | smallest scaled Jacobian | p = 1 | p = 2 | p = 3 | p = 4 |
|---|---:|---|---:|---:|---:|---:|---:|
| A | 0 | cell | 1.000 | 1.320 | 1.465 | 1.590 | 1.625 |
| A | 0.5 | cell | 0.333 | 1.040 | 0.920 | 0.820 | 0.750 |
| A | 0.7 | cell | 0.176 | 0.890 | 0.660 | 0.515 | 0.430 |
| A | 0.85 | cell | 0.081 | 0.780 | 0.480 | 0.315 | 0.230 |
| A | 0.8 | patch | 0.333 | 0.905 | 0.770 | 0.670 | 0.605 |
| A | 0.85 | patch | 0.261 | 0.840 | 0.665 | 0.550 | 0.480 |
| A | 0.95 | patch | 0.095 | 0.665 | 0.400 | 0.265 | 0.195 |
| B | 0.8 | cell | 0.111 | 0.890 | 0.645 | 0.500 | 0.420 |
| B | 0.9 | patch | 0.182 | 0.575 | 0.445 | 0.375 | 0.330 |
| B | 0.99 | cell | 0.005 | none (Re λ > 0) | none (Re λ > 0) | none (Re λ > 0) | none (Re λ > 0) |
| B | 0.99 | patch | 0.020 | none (Re λ > 0) | none (Re λ > 0) | 0.085 | 0.050 |
| bulge | −0.3 | cell | 0.151 | 0.690 | 0.440 | 0.350 | 0.290 |
| bulge | 0.5 | cell | 0.414 | 1.300 | 1.300 | 1.290 | 1.260 |
| shear | 4 | patch | 1.000 | 0.765 | 0.795 | 0.805 | 0.805 |
| random | 0.05 | square | 0.432 | 1.665 | 1.645 | 1.710 | 1.685 |
| random | 0.1 | square | 0.077 | 1.245 | 0.855 | 0.650 | 0.525 |
| random | 0.125 | square | −0.061 (folded) | 0.735 | none (Re λ > 0) | 0.035 | 0.010 |

What the 332 cases with unfolded cells show:

- Every mesh whose smallest scaled Jacobian is at least 0.3 has a stable
  `cfl` of at least 0.605 (`A`, `a = 0.8`, patch, $p = 4$): the default
  step is stable with a margin of 1.2 or more. Below, 45 cases are unstable
  at the default step, the first at 0.26 (`A`, `a = 0.85`, patch, $p = 4$:
  0.48), and the stable `cfl` falls faster with the distortion the higher
  the degree. A law with viscous terms therefore warns when a cell is below
  `distortion_warning = 0.3`.
- On the most distorted cells (`B`, `b = 0.99`) the operator has eigenvalues
  with a positive real part at the default penalty, so that no step is
  stable: on the single cell (0.005) for $p = 1$ to 4, on the patch (0.02)
  for $p = 1, 2$. At $p = 3, 4$ the patch is stable below `cfl` 0.085 and
  0.05.
- Twice the penalty lowers the stable `cfl` by up to 14 %, and both
  quadrature orders raised by 6 change it by −2 % to +6 %: neither brings an
  unstable default step back, and on the most distorted cells they give a
  stable step in some cases only (0.085 to 0.345).
- Larger penalties do stabilise the single cell `B`, `b = 0.99` (0.005;
  `--penalties`, $\eta$ = 4, 6, 8, 12, 16, 24, 32, 48, 64), at a price in
  step size. Its eigenvalues are in the left half-plane from $\eta = 12$ at
  $p = 1, 3$ and from 8 at $p = 2, 4$, and its operator dissipates the
  $L^2$ energy (the symmetric part of the operator in the inner product of
  the mass matrix is negative definite) from $\eta = 12, 16, 32, 24$ at
  $p = 1$ to 4. The largest stable step of `SSPRK3` at the smallest such
  penalty, relative to the step on the undistorted cell at the default
  penalty and to the step of `time_step` (`cfl = 0.5`) at that penalty:

  | $p$ | $\eta$: Re λ < 0 | step / undistorted | step / `time_step` | $\eta$: $L^2$ decay | step / undistorted | step / `time_step` |
  |---:|---:|---:|---:|---:|---:|---:|
  | 1 | 12 | 0.073 | 1.34 | 12 | 0.073 | 1.34 |
  | 2 | 8 | 0.047 | 0.64 | 16 | 0.022 | 0.61 |
  | 3 | 12 | 0.014 | 0.30 | 32 | 0.005 | 0.28 |
  | 4 | 8 | 0.011 | 0.17 | 24 | 0.003 | 0.16 |

  Beyond, the stable step falls like $1 / \eta$. A penalty that grows with
  the distortion would trade the growing modes for a step 14 to 300 times
  shorter than on the undistorted cell, and at $p \ge 2$ the step of
  `time_step` would still be unstable, so it is not implemented: the law
  warns instead.
- The scaled Jacobian does not see every distortion: the shear keeps
  $\det J = 1$, yet its stable `cfl` falls to 0.765 at `d = 4`; and the
  random square at 0.077 is still stable at $p = 4$ (0.525).
