# Lid-Driven Cavity

Steady-state incompressible Navier-Stokes in a cavity with a moving lid,
in 2D (`cavity.py`) and 3D (`cavity_3d.py`). Both scripts share the same
dimension-generic `NavierStokesAssembler`.

## Problem Setup

- **PDE:** steady incompressible Navier-Stokes, $\rho(\mathbf{u}\cdot\nabla)\mathbf{u} = -\nabla p + \mu\,\Delta\mathbf{u}$, $\nabla\cdot\mathbf{u}=0$
- **Geometry:** unit square $[0,1]^2$ (triangular mesh) / unit cube $[0,1]^3$ (tetrahedral mesh)
- **Boundary Conditions:**
  - Top ($y=1$): moving lid, $u_x=1$, other velocity components $0$. The nodes the lid shares with the side walls (the two top corners in 2D, the four top edges in 3D) belong to the walls and keep $\mathbf{u}=\mathbf{0}$
  - All other walls/faces: no-slip ($\mathbf{u}=\mathbf{0}$)
  - One node: $p=0$ (pressure pin to fix the constant null space)
- **Parameters:** Re=100 (default), $\rho=1.0$, $\mu=1/\mathrm{Re}$
- **Discretization:** Taylor-Hood P2-P1 (quadratic velocity, linear pressure), inf-sup stable, so no stabilization terms
- **Solver:** Picard linearization (the previous velocity iterate `w` carries the convection term)

## Scripts

| Script | Domain | Velocity / pressure nodes | Output |
| --- | --- | --- | --- |
| `cavity.py` | 2D unit square | all points of the order-2 mesh / its vertices | `cavity_results.png` (speed + pressure) |
| `cavity_3d.py` | 3D unit cube | vertices and edge midpoints of the linear mesh / its vertices | `cavity_3d.vtu` (ParaView) + `cavity_3d.png` (z=0.5 slice) |

The weak form never hard-codes the dimension (`gradu` is `[2, 2]` in 2D and
`[3, 3]` in 3D), so the two scripts differ only in the mesh, the number of
velocity components, the way the velocity nodes are located, and the output.

## Usage

```bash
python cavity.py        # 2D, writes cavity_results.png
python cavity_3d.py     # 3D, writes cavity_3d.vtu + cavity_3d.png
```

## Output

- `cavity_results.png`: 2D speed magnitude and pressure contour plots
- `cavity_3d.vtu`: full 3D volumetric fields (open in ParaView)
- `cavity_3d.png`: speed + pressure on the $z=0.5$ mid-plane slice (via PyVista)

## Accuracy

At Re = 100 the 2D solution converges to the spectral benchmark of Botella
and Peyret (*Computers & Fluids* 27, 1998). The table gives the minimum of
$u_x$ on the vertical centreline $x=0.5$ and the extrema of $u_y$ on the
horizontal centreline $y=0.5$, with their positions, evaluated from the P2
velocity after Picard iteration to a relative change below $10^{-10}$:

| Mesh | min $u_x$ (at $y$) | max $u_y$ (at $x$) | min $u_y$ (at $x$) |
| --- | --- | --- | --- |
| `n_grid=30` (default) | −0.214051 (0.4581) | 0.179584 (0.2370) | −0.253804 (0.8103) |
| `n_grid=60` | −0.214045 (0.4581) | 0.179575 (0.2370) | −0.253805 (0.8105) |
| `n_grid=120` | −0.214042 (0.4581) | 0.179573 (0.2370) | −0.253803 (0.8104) |
| Botella & Peyret | −0.2140424 (0.4581) | 0.1795728 (0.2370) | −0.2538030 (0.8104) |

`python cavity.py` stops after 8 Picard iterations (relative change below
`tol=1e-4`) with −0.214037, 0.179579 and −0.253803, less than $10^{-5}$ from
the reference.

The lid leaves out the top corners because a lid velocity there carries
fluid through the side walls in the two corner elements, a flux of $h/6$
through each wall for boundary edges of length $h$. With the corners on
the lid, min $u_x$ is −0.2013, −0.2076 and −0.2108 on the three meshes
above: 6 % off on the default mesh and still 1.5 % off at `n_grid=120`.
In 3D the same holds for the top edges at $x=0$ and $x=1$: at the default
`chara_length=0.1` the centreline extrema through the cube centre change by
10–14 % when the top edges are left out of the lid.
