# Implicit-explicit time stepping (DG): advection–diffusion

With BR2 diffusion the explicit step of `law.time_step` is bounded by the
diffusive limit, which shrinks like `h²` and faster with the degree, so a
diffusion-dominated or finely resolved run takes far more explicit steps than
the convective CFL condition alone would need. The implicit-explicit (IMEX)
Runge–Kutta schemes of `tensormesh.ode` treat the convective terms explicitly
(`law.convective_rhs`) and the diffusive terms implicitly
(`tensormesh.dg.ImplicitDiffusion`), and step at the convective bound
`law.convective_time_step`:

```python
import tensormesh.dg
from tensormesh.ode import ARS232

diffusion = tensormesh.dg.ImplicitDiffusion(law)          # M and the BR2 operator, assembled once
stepper = ARS232(lambda t, u: law.convective_rhs(u, t), diffusion)
dt = float(law.convective_time_step(u, cfl=0.5))
for i in range(steps):
    u = stepper.step(i * dt, u, dt)                       # one factorisation of M - γ dt A for every step
```

The scripts here measure the schemes on the experimental `tensormesh.dg`
subpackage.

| scheme | order | implicit part | explicit part | per step |
|---|---:|---|---|---|
| `ARS232` (Ascher, Ruuth, Spiteri 1997) | 2 | SDIRK, L-stable, stiffly accurate | not SSP; the stability polynomial of SSPRK3 | 3 `f_E`, 2 solves |
| `ARK324L2SA` (Kennedy, Carpenter 2003) | 3 | ESDIRK, L-stable, stiffly accurate, stage order 2 | not SSP | 4 `f_E`, 1 `f_I`, 3 solves |
| `ARS222` (Ascher, Ruuth, Spiteri 1997) | 2 | SDIRK, L-stable, stiffly accurate; the new state is the last solve | not SSP; no stability on the imaginary axis | 2 `f_E`, 2 solves |

## Problem setup

- **PDE:** `∂_t u + a·∇u = ν Δu` on the unit square, `a = (1, 0.5)`
- **Exact solution:** the travelling, decaying wave
  `u(x, t) = exp(−ν|k|² t) sin(k·(x − a t))`, `k = 2π (1, 1)`, without a source
- **Boundary conditions:** periodic (`Mesh.make_periodic`), or the wave itself
  as time-dependent Dirichlet data (`LinearAdvection(inflow=...)`: the inflow
  state of the upwind flux and the Dirichlet data of BR2)
- **Geometry:** `structured_box`, `n × n` squares of two triangles each
- **Discretization:** `"DG"` of degree `p`, upwind flux, BR2 with the default
  penalty, default quadrature orders, `float64`
- **References:** the exact wave (temporal and spatial error), and the exact
  solution of the semidiscrete system, the matrix exponential of the operator
  (`rhs` probed with the unit vectors), augmented by two rows for the boundary
  data (the temporal error alone; `common.py`)

## Scripts

| script | measures |
|---|---|
| `convergence.py` | temporal orders, periodic and with time-dependent Dirichlet data |
| `stiff.py` | steps far above the explicit diffusive limit, against SSPRK3 |
| `cost.py` | the wall time to reach a fixed error, against SSPRK3 at its own step |
| `conservation.py` | the integral of the solution on the periodic square |
| `explicit_fingerprint.py` | digests of the explicit paths, to compare two commits |
| `distorted_cells.py` | the two distorted `triangle6` cells of `../dg_navier_stokes/curved_cells.py` |
| `common.py` | the exact wave, the laws, the time loops and the semidiscrete reference |

```bash
python convergence.py
python stiff.py
python cost.py --device cuda
python conservation.py
python distorted_cells.py
PYTHONPATH=<checkout> python explicit_fingerprint.py > digests.txt
```

## Results

Measured with PyTorch 2.10 (CUDA 12.8 build) and torch-sla 0.4.2, `float64`:
CPU runs on an AMD EPYC 7H12 with 16 threads (SuperLU through SciPy), GPU runs
on an NVIDIA GeForce RTX 4090 (cuDSS; host CPU AMD EPYC 9554). The GPU gives
the same errors as the CPU to the printed digits.

### Temporal order (`convergence.py`)

`n = 8`, `p = 5`, `ν = 0.05`, `t_end = 0.5`: 2688 DOFs, spatial error
`3.7e-7`, explicit step (`law.time_step`) `1.78e-5`, convective bound
(`law.convective_time_step`, `cfl = 0.5`) `7.80e-4`. The temporal error is the
error against the exact solution of the semidiscrete system (the spatial error
is not in it), the observed order in brackets.

Periodic:

| steps | dt / explicit step | dt / convective bound | ARS222 | ARS232 | ARK324L2SA |
|---:|---:|---:|---|---|---|
| 8 | 3507 | 80.2 | 3.24e-2 | 2.8e+3 (unstable) | 2.40e-3 |
| 16 | 1754 | 40.1 | 7.81e-3 (2.05) | 3.3e+8 (unstable) | 3.10e-4 (2.95) |
| 32 | 877 | 20.0 | 1.93e-3 (2.02) | 5.8e+13 (unstable) | 3.95e-5 (2.97) |
| 64 | 438 | 10.0 | 4.79e-4 (2.01) | 2.3e+14 (unstable) | 5.00e-6 (2.98) |
| 128 | 219 | 5.01 | 1.19e-4 (2.01) | 3.77e-5 | 6.29e-7 (2.99) |
| 256 | 110 | 2.51 | 2.98e-5 (2.00) | 2.98e-6 | 7.89e-8 (3.00) |
| 512 | 54.8 | 1.25 | 7.43e-6 (2.00) | 7.63e-7 (1.97) | 9.88e-9 (3.00) |
| 1024 | 27.4 | 0.63 | 1.86e-6 (2.00) | 1.93e-7 (1.98) | 1.24e-9 (3.00) |
| 2048 | 13.7 | 0.31 | 4.64e-7 (2.00) | 4.85e-8 (1.99) | 1.54e-10 (3.00) |

The wave itself as time-dependent Dirichlet data:

| steps | dt / explicit step | dt / convective bound | ARS222 | ARS232 | ARK324L2SA |
|---:|---:|---:|---|---|---|
| 8 | 3507 | 80.2 | 2.02e-2 | 1.2e+6 (unstable) | 5.56e-3 |
| 16 | 1754 | 40.1 | 5.01e-3 (2.01) | 5.8e+10 (unstable) | 6.64e-4 (3.07) |
| 32 | 877 | 20.0 | 1.24e-3 (2.01) | 6.7e+15 (unstable) | 1.17e-4 (2.50) |
| 64 | 438 | 10.0 | 3.09e-4 (2.01) | 1.6e+13 (unstable) | 2.29e-5 (2.36) |
| 128 | 219 | 5.01 | 7.70e-5 (2.01) | 6.60e-6 | 4.77e-6 (2.26) |
| 256 | 110 | 2.51 | 1.92e-5 (2.00) | 1.73e-6 (1.93) | 1.02e-6 (2.22) |
| 512 | 54.8 | 1.25 | 4.80e-6 (2.00) | 4.42e-7 (1.97) | 2.18e-7 (2.23) |
| 1024 | 27.4 | 0.63 | 1.20e-6 (2.00) | 1.12e-7 (1.99) | 4.43e-8 (2.30) |
| 2048 | 13.7 | 0.31 | 3.00e-7 (2.00) | 2.80e-8 (1.99) | 8.46e-9 (2.39) |

- ARS222 and ARS232 converge at order 2, periodic and with Dirichlet data.
- ARK324L2SA converges at order 3 on the periodic square. With time-dependent
  Dirichlet data its order falls to between 2.2 and 2.5 at these steps, all far
  above the explicit diffusive limit: order reduction, as expected of a scheme
  of stage order 2 in the stiff regime (Carpenter, Gottlieb, Abarbanel and Don,
  SIAM J. Sci. Comput. 16, 1995). In the second, mildly stiff case of the
  script (`n = 4`, `p = 2`, 192 DOFs, `dt` from 16 down to 0.13 explicit steps)
  it recovers order 2.97 with Dirichlet data as the step falls (2.54 at the
  largest step); ARS222 and ARS232 give 2.00 there in both settings.
- ARS232 is unstable at 10 and more convective bounds (`cfl ≥ 5`). Where the
  diffusion damps a mode completely, its step keeps the explicit increment
  `−δ dt f_E(u₀)`: on `u' = λ_E u + λ_I u` the amplification factor tends to
  `−δ z_E` (`|δ| = 0.943`, `z_E = dt λ_E`) as `z_I → −∞`, so such a mode
  needs `|z_E| < 1.06`. With the spectral radius of `dt L_E` at `cfl = 1` on
  periodic meshes (0.71, 0.63, 0.55, 0.53, 0.49 for `p = 1, …, 5`) this
  scalar bound gives `cfl` below about 1.5, 1.7, 1.9, 2.0, 2.1; here ARS232
  was still stable at `cfl = 2.5` (128 steps). The amplification factors of
  ARS222 and ARK324L2SA tend to 0 instead, and both are stable at 80
  convective bounds.
- The total error against the exact wave reaches the spatial error, `3.7e-7`,
  at 256 steps with ARK324L2SA and at 2048 steps with ARS232 (periodic);
  ARS222 is at `5.9e-7` at 2048 steps.

### Far above the explicit diffusive limit (`stiff.py`)

Every IMEX scheme at the convective bound (`cfl = 0.5`), against SSPRK3 at its
own step (`law.time_step`, `cfl = 0.5`) and at the IMEX step; errors against
the exact wave, periodic:

| `n`, `p`, `ν` | DOFs | explicit step | IMEX step | ratio | SSPRK3 error | ARS222 | ARS232 | ARK324L2SA | SSPRK3 at the IMEX step |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 16, 3, 0.05 | 5120 | 1.96e-5 | 8.13e-4 | 41.4 | 2.33e-5 | 1.023 × | 1.000 × | 1.000 × | `max\|u\|` = 2.0e+7 after 4 of 123 steps |
| 32, 2, 0.05 | 12288 | 1.37e-5 | 6.80e-4 | 49.7 | 6.33e-5 | 1.003 × | 1.000 × | 1.000 × | `max\|u\|` = 7.3e+9 after 4 of 147 steps |
| 8, 4, 0.5 | 1920 | 3.56e-6 | 1.09e-3 | 305 | 6.02e-6 | 3.29 × | 2.74 × | 1.004 × | `max\|u\|` = 3.9e+6 after 2 of 46 steps |

The IMEX errors are given as multiples of the SSPRK3 error: at 41 to 50 times
the explicit step all three schemes match it; at 305 times it ARK324L2SA still
does, the second-order schemes are within a factor 3.3.

### Wall time to a fixed error (`cost.py`)

`t_end = 0.1`, periodic. SSPRK3 runs at its own step; every IMEX scheme takes
the largest step of the ladder `s₀ · 1.25ᵏ` (`s₀` steps of the convective
bound) whose error is at most 1.1 times the SSPRK3 error. The IMEX time
includes the assembly of `ImplicitDiffusion` (0.04 to 0.3 s, 7 colours) and
the factorisation. The table gives the speed-up, the SSPRK3 time over the
IMEX time (below 1: IMEX is slower).

| `ν` | `n` | `p` | DOFs | IMEX step / explicit step | SSPRK3 steps | CPU: SSPRK3 | ARS222 | ARS232 | ARK324L2SA | GPU: SSPRK3 | ARS222 | ARS232 | ARK324L2SA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.001 | 16 | 1 | 1536 | 1.2 | 46 | 1.16 s | 2.11 | 1.89 | 1.14 | 0.50 s | 1.21 | 1.07 | **0.65** |
| 0.001 | 16 | 3 | 5120 | 1.8 | 222 | 3.78 s | 1.20 | 1.10 | **0.62** | 2.27 s | 1.66 | 1.47 | **0.87** |
| 0.001 | 32 | 1 | 6144 | 1.5 | 110 | 2.23 s | 1.22 | 1.12 | **0.68** | 1.13 s | 1.37 | 1.21 | **0.70** |
| 0.001 | 32 | 3 | 20480 | 2.6 ¹ | 643 | 19.5 s | **0.70** | 1.00 | **0.64** | 6.62 s | 1.48 | 2.04 | 1.22 |
| 0.01 | 16 | 1 | 1536 | 3.4 | 127 | 2.90 s | 4.63 | 4.54 | 2.75 | 1.38 s | 3.33 | 2.94 | 1.79 |
| 0.01 | 16 | 3 | 5120 | 9.1 | 1117 | 20.7 s | 6.22 | 5.66 | 3.37 | 11.6 s | 8.12 | 7.41 | 4.40 |
| 0.01 | 32 | 1 | 6144 | 5.8 | 432 | 9.56 s | 4.94 | 4.67 | 2.84 | 4.48 s | 5.35 | 4.74 | 2.85 |
| 0.01 | 32 | 3 | 20480 | 17.2 ¹ | 4224 | 134 s | 3.97 | 4.78 | 3.99 | 44.0 s | 9.75 | 13.4 | 8.01 |
| 0.05 | 16 | 1 | 1536 | 13.1 | 485 | 7.14 s | 12.4 | 11.1 | 6.70 | 5.03 s | 12.1 | 10.7 | 6.51 |
| 0.05 | 16 | 3 | 5120 | 41.4 | 5096 | 95.0 s | 28.0 | 25.6 | 16.1 | 53.1 s | 38.3 | 33.7 | 20.1 |
| 0.05 | 32 | 1 | 6144 | 25.2 | 1864 | 39.8 s | 20.5 | 18.3 | 11.3 | 19.4 s | 23.2 | 20.5 | 12.3 |
| 0.05 | 32 | 3 | 20480 | 82.2 ¹ | 20139 | 630 s | 17.1 | 29.5 | 14.0 | 210 s | 46.5 | 64.0 | 37.7 |

¹ ARS222 needs 384 instead of 245 steps there (its step is 0.64 times the
others'); every other run takes the convective bound.

Where IMEX does not pay off: when the explicit step is close to the convective
bound. At `ν = 0.001` the explicit step is only 1.2 to 2.6 times smaller, and
ARK324L2SA (four explicit evaluations and three solves a step) is slower than
SSPRK3 in six of the eight runs; ARS222 is slower on the CPU at `n = 32`,
`p = 3`, where it needs more steps, and ARS232 only breaks even there. On the
CPU a step of ARS232 costs about 1.6 SSPRK3 steps at `n = 16`, `p = 3` and 2.6
to 3.6 at `n = 32`, `p = 3` (the direct solves grow faster with the mesh than
the residual), a step of ARK324L2SA 2.5 to 2.8 and 4 to 6; on the GPU 1.2 to
1.3 and 2.0 to 2.1. The second-order schemes pay off once the diffusive limit
is a few times below the convective one, and the gain grows with that ratio:
17 to 64 times at `ν = 0.05` on the larger mesh. ARK324L2SA needs a larger
ratio, or a tight accuracy target (the `ν = 0.5`, `p = 4` case above).

### Conservation (`conservation.py`)

`n = 16`, `p = 3`, `ν = 0.01`, periodic, 400 steps at the convective bound
(9.1 explicit steps): the largest relative change of `∫ u` over all steps is
`9.99e-15` (45 machine epsilons) for every scheme on the CPU and 45 to 46 ε
on the GPU; SSPRK3 at its own step (3658 steps) gives 46 to 47 ε. The solves
are direct (SuperLU, cuDSS), so the integral is kept to round-off.

### Unhooked explicit paths (`explicit_fingerprint.py`)

All 56 digests (`rhs`, `residual`, `time_step` at two `cfl`, and three steps
of `ExplicitEuler`, `SSPRK3`, `RK4` and Heun's tableau on six laws) are
identical between `dev` and this branch, in two runs each, on an AMD EPYC 7H12,
an AMD EPYC 7763 and an Apple M4: the explicit paths are bitwise unchanged.

### Distorted `triangle6` cells (`distorted_cells.py`)

The heat equation, `p = 3`, one cell; spectral radius of one step at
multiples of `law.time_step` (ARS222 and ARS232 coincide without
convection):

| cell (scaled Jacobian, largest `Re λ` of `L`) | scheme | 1 | 10 | 100 | 1e3 | 1e4 | 1e5 |
|---|---|---:|---:|---:|---:|---:|---:|
| straight (1.000, −53.8) | SSPRK3 | 0.986 | 57.4 | 7.9e+4 | 8.1e+7 | 8.2e+10 | inf |
| | ARS222/232 | 0.986 | 0.871 | 0.216 | 0.185 | 0.0326 | 0.00347 |
| | ARK324L2SA | 0.986 | 0.871 | 0.236 | 0.116 | 0.0196 | 0.00206 |
| `A` (0.081, −61.8) | SSPRK3 | **5.37** | 9.5e+3 | 1.0e+7 | 1.0e+10 | inf | inf |
| | ARS222/232 | 0.984 | 0.853 | 0.203 | 0.175 | 0.0287 | 0.00302 |
| | ARK324L2SA | 0.984 | 0.853 | 0.183 | 0.109 | 0.0172 | 0.0018 |
| `B` (0.005, **+2.6e+4**) | SSPRK3 | **50.2** | 6.9e+4 | 7.2e+7 | 7.2e+10 | inf | inf |
| | ARS222/232 | **94.3** | 0.694 | 0.191 | 0.104 | 0.013 | 0.00133 |
| | ARK324L2SA | **106** | 0.695 | 0.12 | 0.0632 | 0.00773 | 0.000789 |

- On `A` the operator is stable but its spectrum reaches beyond the estimate
  of `time_step`, so SSPRK3 is unstable at its own step; the implicit
  treatment is stable at every step.
- On `B` the semidiscrete system itself grows (eigenvalue `+2.6e4`). Near
  `dt* = 1/(γλ)` (1.18 `time_step` for ARS222/ARS232, 0.79 for ARK324L2SA) the
  stage matrix `M − γ dt A` is singular: at `0.999 dt*` its condition number
  is `2.3e5` and the spectral radius of a step `2.4e6` (ARS) and `9.5e8`
  (ARK). From a random state to `t = 100 time_step` the exact semidiscrete
  solution grows by `3.0e125`; with 1000 steps the IMEX schemes follow it
  (`7.9e125`, `2.4e125`), with 100 steps they overflow, with 10 steps or one
  they return `1e-2` to `1e-1`. Large steps damp the growing mode because the
  amplification factor of an L-stable scheme tends to 0 at infinity in every
  direction, which hides the instability of the discretization and does not
  remove it: implicit treatment is no cure for such cells, and the law keeps
  warning about them.
