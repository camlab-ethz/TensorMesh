# Inverse Design & Identification

Differentiable-FEM inverse problems and design. Every gradient here comes
from PyTorch `autograd` through the FEM solve (the adjoint backward of
`SparseMatrix.solve`) — no hand-coded sensitivity equations.

For the theory (adjoint cost, what is differentiable, wiring a network in)
see the [Differentiability user guide](../../docs/source/user_guide/differentiability.rst);
this folder is the runnable companion to the gallery's *Inverse Design &
Identification* chapter.

## Scripts

| Script | Description |
|--------|-------------|
| [`layered_darcy.py`](layered_darcy.py) | Infer one layer's permeability from a measured outlet flow using Newton's method |
| `coefficient_identification.py` | Recover a spatially varying diffusion coefficient $\kappa(x)$ from one observed solution (gradients through the matrix entries) |
| `thermal_topology.py` | Thermal-compliance topology optimization with the built-in `OCOptimizer` (Optimality Criteria) |
| `compliance_topology.py` | Structural cantilever compliance minimization (SIMP + MMA), set up to match a JAX-FEM reference |
| `mma_optimizer.py` | Helper: a small Method-of-Moving-Asymptotes optimizer used by `compliance_topology.py` |

## Problem Setup

- **Layered Darcy flow** across a unit square with sealed horizontal walls and pressures 1 on the left and 0 on the right. The right half has permeability 1. Find the left permeability $k=e^\theta$ from $Q=4/3$ at the outlet.
- **Coefficient identification:** $-\nabla\cdot(\kappa(x)\,\nabla u) = f$ on $[0,1]^2$, $u = 0$ on $\partial\Omega$; recover $\kappa$ by Adam on $\kappa = 1 + \tanh\theta$, minimizing $\lVert u_\theta - u_\text{obs}\rVert^2$.
- **Thermal topology:** minimize $J = b^T u$ s.t. $K(\rho)u = b$ and a volume cap, SIMP conductivity $\kappa(\rho) = \kappa_\text{min} + (1-\kappa_\text{min})\rho^p$, per-element density $\rho$.
- **Structural topology:** minimize compliance $\mathbf{u}^T\mathbf{K}(\rho)\mathbf{u}$ on a $60\times30$ plane-stress cantilever, left edge fixed, bottom-right loaded; SIMP penalty $p=3$, volume fraction $0.5$.

## Usage

```bash
python layered_darcy.py                 # CPU, float64, core install only
python layered_darcy.py --check         # print each measurement and its bound
python coefficient_identification.py    # ~1 min CPU; --device cuda, --n-iter, --chara-length
python thermal_topology.py              # a few seconds; --device cuda, --n-iter, --vf
python compliance_topology.py           # cantilever; --device, --vf, --max-iters, --nx, --ny
```

`coefficient_identification.py`, `thermal_topology.py` and
`compliance_topology.py` use `matplotlib` for plots. The last also uses
`tqdm` for its progress bar. TensorMesh installs both packages by default.
To write the ParaView time series, install `h5py` with
`pip install "tensormesh-fem[vtkhdf]"`.

## Output

`layered_darcy.py` prints the recovered $k=2$ and the number of Newton steps
from $\theta=0$. Each step differentiates the predicted outlet flow through
a mixed solve with Raviart–Thomas fluxes and piecewise constant pressure.
One flow measurement cannot identify an arbitrary permeability field.

The two resistances add to $1/(2k)+1/2$, giving the reference flow
$Q=2/(1+e^{-\theta})$. The mesh follows the interface, so the constant flux
and cell means of the pressure are exact up to round-off. `--check` also
checks two layers parallel to the flow. With $k=2$ below $y=1/2$ and
$k=1$ above, $p=1-x$ and $Q=3/2$.

Finally, the script doubles the permeability in just one triangle of an
otherwise uniform square. It tests the flux equation with the requested
cell permeabilities, checks the derivative in that triangle by centered
differences and compares $\partial Q/\partial\log k_i$ with
$\int_i |u|^2/k_i$ in every cell.

- `coefficient_id_loss.png`, `coefficient_id_fields.png`: optimisation history and true/recovered/error $\kappa$ fields
- `thermal_topology.png`: density-evolution snapshots and convergence
- `output/`: `compliance_topology.py` writes its convergence plot, animation, and `vtk/tensormesh/history.vtkhdf` (density and displacement every 5 iterations, one file that ParaView opens as a time series) here
