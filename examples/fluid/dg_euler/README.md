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
