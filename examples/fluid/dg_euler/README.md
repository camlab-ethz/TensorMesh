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
```

```python
from isentropic_vortex import run

out = run(n=32, degree=2, t_end=1.0)     # {"error": tensor [4], "steps": int, "n_dofs": int}
```

## Output

For degrees 1 to 3 on two meshes, the `L2` errors of the four conserved
variables at `t_end` and the observed orders, which approach `degree + 1`.
