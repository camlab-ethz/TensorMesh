# Stabilized Nodal Magnetostatic Example

This example solves a three-dimensional magnetostatic problem with the
stabilized nodal Lagrange scheme from Badia and Codina, "A Nodal-based
Finite Element Approximation of the Maxwell Problem Suitable for Singular
Solutions", SIAM Journal on Numerical Analysis, 2012.

The physical setup is a smooth vertical current channel passing through the
middle of the unit cube. This makes the expected magnetic response easy to
recognize: away from the boundary, the magnetic field should mainly circle
around the current line.

## Magnetostatic Model

In magnetostatics, Ampere's law is

$$
\nabla\times\mathbf H=\mathbf J,
$$

with

$$
\nabla\cdot\mathbf B=0,
\qquad
\mathbf B=\mu\mathbf H.
$$

The code solves the equivalent magnetic vector potential formulation. Let

$$
\mathbf B=\nabla\times\mathbf A,
\qquad
\mathbf H=\nu\mathbf B,
$$

where \(\nu=1/\mu\) is the reluctivity. In this compact demo, the constant
coefficient is absorbed into the nondimensional scaling, so Ampere's law
becomes

$$
\nabla\times(\nabla\times\mathbf A)=\mathbf J.
$$

The scalar unknown \(p\) is a Lagrange multiplier used to impose the Coulomb
gauge condition

$$
\nabla\cdot\mathbf A=0.
$$

Thus the example solves

$$
\nabla\times(\nabla\times\mathbf A)-\nabla p=\mathbf J
\quad \text{in } \Omega,
$$

$$
\nabla\cdot\mathbf A=0
\quad \text{in } \Omega.
$$

After solving for \(\mathbf A\), the exported magnetic field is
\(\operatorname{curl}\mathbf A=\nabla\times\mathbf A\).

## Geometry and Boundary Conditions

The domain is the unit cube:

$$
\Omega=(0,1)^3.
$$

The code applies the homogeneous tangential vector-potential condition

$$
\mathbf n\times\mathbf A=0,
\qquad
p=0
\quad \text{on } \partial\Omega.
$$

On the axis-aligned cube, this means the two tangential components are fixed
on each face. For example, on \(x=0\) and \(x=1\), the constrained components
are \(A_y\) and \(A_z\). On edges and corners, the constraints from the
adjacent faces are combined.

## Current Source

The source is a smooth approximation of a straight current channel in the
\(z\)-direction. Let

$$
\rho=\sqrt{(x-x_c)^2+(y-y_c)^2}.
$$

The current density is

$$
\mathbf J(x,y,z)
=
J_0
\exp\!\left(
-\frac{\rho^2}{2\sigma^2}
\right)
\begin{pmatrix}
0\\
0\\
1
\end{pmatrix}.
$$

The current is independent of \(z\), so
\(\nabla\cdot\mathbf J=\partial J_z/\partial z=0\). In free space, such a
current would create an azimuthal magnetic field,

$$
\mathbf H \approx H_\theta\,\mathbf e_\theta,
\qquad
\mathbf e_\theta=
\begin{pmatrix}
-(y-y_c)/\rho\\
(x-x_c)/\rho\\
0
\end{pmatrix},
$$

which is exactly the qualitative behavior this example is meant to make
visible. The finite cube boundary perturbs the ideal circular pattern.

## Discrete Scheme

The script implements the stabilized curl formulation, equation (3.6) in the
paper, using continuous Lagrange finite elements for both unknowns. Find
\((\mathbf A_h,p_h)\in V_h\times Q_h\) such that

$$
a(\mathbf A_h,\mathbf v_h)
+ b(\mathbf v_h,p_h)
+ s_u(\mathbf A_h,\mathbf v_h)
= (\mathbf J,\mathbf v_h)
\qquad \forall \mathbf v_h\in V_h,
$$

$$
-b(\mathbf A_h,q_h) + s_p(p_h,q_h) = 0
\qquad \forall q_h\in Q_h.
$$

The forms are

$$
a(\mathbf A,\mathbf v)
= (\operatorname{curl}\mathbf A,\operatorname{curl}\mathbf v)_\Omega,
$$

$$
b(\mathbf v,p)
= -(\nabla p,\mathbf v)_\Omega,
$$

$$
s_u(\mathbf A,\mathbf v)
= \sum_{K\in\mathcal T_h}
h^2
(\nabla\cdot\mathbf A,\nabla\cdot\mathbf v)_K,
$$

$$
s_p(p,q)
= (\nabla p,\nabla q)_\Omega.
$$

For simplicity, this demo uses a constant stabilization length
\(h^2=\texttt{chara\_length}^2\) for every element.

## Run

```bash
python examples/maxwell/magnetostatic.py
```

To experiment with the mesh size or current source, edit the simple settings
near the top of `main()` in `magnetostatic.py`.

## Output

The script prints the mesh size, the \(L^2\) norm of \(\mathbf A\), the
\(L^2\) norm of \(\operatorname{curl}\mathbf A\), and the maximum nodal
magnitude of \(\operatorname{curl}\mathbf A\). It also writes:

```text
examples/maxwell/magnetostatic_3d.vtu
```

Open the VTU file in ParaView to inspect the two exported point fields:
`A` and `curl_A`.

# Rectangular Waveguide S-parameters

`waveguide_sparams.py` computes the scattering parameters of a WR-90
rectangular waveguide, empty and with a dielectric plug, over a frequency
sweep, compares them with the analytic values and differentiates them with
respect to the permittivity of the plug through the solve. It is the first
full-wave problem of the (experimental) function-space layer
`tensormesh.space`: Nédélec elements of the first kind (`"N1curl"`, the
lowest order by default, degrees 2 to 4 with `degree=`), the ready-made
forms `CurlCurl` and `VectorMass`, and wave ports (`WavePort`,
`rectangular_te`).

## Problem

The guide occupies \(\Omega=(0,a)\times(0,b)\times(0,L)\) with
\(a=22.86\) mm, \(b=10.16\) mm and \(L=50\) mm. The four walls are perfect
conductors; the cross-sections \(z=0\) (port 1) and \(z=L\) (port 2) are
wave ports. Between 8 and 10 GHz only the \(\mathrm{TE}_{10}\) mode
propagates (cut-off \(c/(2a)=6.56\) GHz, the next mode at 13.1 GHz), with
the transverse profile and propagation constant

$$
\mathbf e=-\frac1a\sin\frac{\pi x}{a}\,\hat{\mathbf y},
\qquad
\beta_1=\sqrt{k_0^2-(\pi/a)^2},
\qquad
k_0=\frac{2\pi f}{c}.
$$

The plug has \(\varepsilon_r=1.5\) between \(z_1=10\) mm and \(z_2=30\) mm,
off-centre so that \(S_{11}\) depends on its position. Inside it the
\(\mathrm{TE}_{20}\) mode stays below cut-off up to 10.7 GHz.

## Weak form and ports

With the time convention \(e^{+i\omega t}\) (a passive lossy material has
\(\operatorname{Im}\varepsilon_r<0\)), find \(\mathbf E\in H(\mathrm{curl})\)
with \(\mathbf n\times\mathbf E=0\) on the walls such that, for every test
function \(\mathbf F\),

$$
\int_\Omega \operatorname{curl}\mathbf E\cdot\operatorname{curl}\mathbf F
-k_0^2\int_\Omega\varepsilon_r\,\mathbf E\cdot\mathbf F
+\gamma\oint_{\Gamma_1\cup\Gamma_2}(\mathbf n\times\mathbf E)\cdot(\mathbf n\times\mathbf F)
=2\gamma\oint_{\Gamma_1}(\mathbf n\times\mathbf e)\cdot(\mathbf n\times\mathbf F),
\qquad \gamma=i\beta_1 .
$$

The port term is the exact boundary condition of the \(\mathrm{TE}_{10}\)
mode: near port 1 the field \(\mathbf E=(e^{-i\beta_1 z}+r\,e^{+i\beta_1 z})\,\mathbf e\)
satisfies \(\mathbf n\times\operatorname{curl}\mathbf E=\gamma\mathbf E_t-2\gamma\mathbf e\),
and the right-hand side is the incident wave of amplitude 1. On the mesh
that right-hand side launches the discrete mode \(P_h\mathbf e\): with the
port operator \(T=\oint(\mathbf n\times\mathbf E)\cdot(\mathbf n\times\mathbf F)\),
the port vector \(c=\oint(\mathbf n\times\mathbf e)\cdot(\mathbf n\times\mathbf F)\)
and \(F\) the port's DOFs that are not on the PEC walls, the source drives
the system exactly as the discrete trace \(P_h\mathbf e=T_{FF}^{-1}c_F\)
would, the projection of the profile onto the tangential traces of the
space that vanish on the walls, of norm
\(m_P=c_F^{\mathsf T}T_{FF}^{-1}c_F\le m=\oint|\mathbf n\times\mathbf e|^2\)
(`WavePort.norm` and `WavePort.profile_norm`). The modal amplitude on a
port, \(t=(E_F\cdot c_F)/m_P\) (`WavePort.amplitude`), is \(1+r\) on
port 1, so with the same \(\gamma\) at both ports

$$
S_{11}=t_1-1,
\qquad
S_{21}=\sqrt{m_{P,2}/m_{P,1}}\;t_2=\frac{E_F\cdot c_{F,2}}{\sqrt{m_{P,1}\,m_{P,2}}},
$$

at the port planes, which stays passive and reciprocal when the two ports
are meshed differently. On the structured guide of `box_mesh` the two ports
have the same \(m_P\), so \(S_{21}=t_2\). In code:

```python
vol = TimeHarmonicMaxwell.from_spaces({"E": FunctionSpace(mesh, "N1curl", degree)})   # degree 1 to 4
S = vol(func=CurlCurl.forward, scalar_data={"nu": 1.0})          # assembled once per sweep
M = vol(func=VectorMass.forward, element_data={"c": eps_cells})  # on the row and column tensors of S
mode, kc = rectangular_te(1, 0, corner=(0, 0, 0), u=(a, 0, 0), v=(0, b, 0))
port1 = WavePort(vol, "port1", mode, dirichlet="pec")            # the side set of the Condenser below
port2 = WavePort(vol, "port2", mode, dirichlet="pec")
T = port1.operator(like=S) + port2.operator(like=S)
condenser = Condenser(vol.layout.boundary_mask("E", selector="pec"))   # one for the whole sweep
for f in freqs:
    k0 = 2 * math.pi * f / 299_792_458.0
    gamma = 1j * math.sqrt(k0 ** 2 - kc ** 2)
    A_, b_ = condenser(S - k0 ** 2 * M + gamma * T, port1.source(gamma))
    E = condenser.recover(A_.solve(b_, method="lu"))
    S11 = port1.amplitude(E) - 1
    S21 = torch.sqrt(port2.norm / port1.norm) * port2.amplitude(E)   # = port2.amplitude(E) here
```

Without `dirichlet=` the port infers its Dirichlet DOFs from the profile,
as the edges of its rim on which the tangential component of the profile
vanishes; for \(\mathrm{TE}_{10}\) on the PEC walls that is the same set.
The port condition is exact for the one mode whose \(\gamma\) it uses;
another mode reaching the port is reflected (totally, if it is evanescent),
so a discontinuity that converts modes must sit far enough from the ports.
On a discrete mesh the port term absorbs the whole tangential trace, so
without loss

$$
1-|S_{11}|^2-|S_{21}|^2
=\frac{\|\mathbf E_{t,1}-t_1P_h\mathbf e\|_T^2+\|\mathbf E_{t,2}-t_2P_h\mathbf e\|_T^2}{m_{P,1}}\ \ge 0 ,
$$

with \(P_h\mathbf e\) the discrete mode of each port: only the part of the
port traces that is not the launched discrete mode is lost, and it vanishes
under refinement.

## Mesh

`box_mesh(a, b, L, n, planes)` splits a grid of \(n\) cells along \(a\)
(cell size \(h=a/n\)) into six tetrahedra per cell (Kuhn subdivision along
the same diagonal in every cell, so the mesh is conforming), with grid
planes at the faces of the plug, and registers the side sets `"port1"`,
`"port2"` and `"pec"`. It is built by `tensormesh.mesh.structured_box`
(which also takes a cell size, grid planes on every axis and box-shaped
cutouts for steps, irises and posts), whose side sets `"zmin"`, `"zmax"` and
the four walls it renames. `solve_sweep` gives the cells between the plug
planes the permittivity \(\varepsilon_r\) and refuses a plug whose planes cut
cells.

## Analytic reference

`analytic(a, L, freqs, eps_r, plug)` evaluates, with
\(\beta_2=\sqrt{\varepsilon_r k_0^2-(\pi/a)^2}\) on the branch
\(\operatorname{Im}\beta_2\le0\), \(\Gamma=(\beta_1-\beta_2)/(\beta_1+\beta_2)\),
\(P=e^{-i\beta_2 d}\) and \(d=z_2-z_1\),

$$
S_{11}=\frac{\Gamma(1-P^2)}{1-\Gamma^2P^2}\,e^{-2i\beta_1 z_1},
\qquad
S_{21}=\frac{P(1-\Gamma^2)}{1-\Gamma^2P^2}\,e^{-i\beta_1(L-d)},
$$

and \(S_{11}=0\), \(S_{21}=e^{-i\beta_1 L}\) for the empty guide. For a real
\(\varepsilon_r\), \(|S_{11}|^2+|S_{21}|^2=1\). The code evaluates the
algebraically equal form with \(D=(\beta_1+\beta_2)^2-(\beta_1-\beta_2)^2P^2\),
\(S_{11}=(1-\varepsilon_r)k_0^2(1-P^2)e^{-2i\beta_1z_1}/D\) and
\(S_{21}=4\beta_1\beta_2P\,e^{-i\beta_1(L-d)}/D\), which has no pole where
\(\beta_2\to-\beta_1\) (a gain medium with \(\operatorname{Re}\varepsilon_r=1\)
and a tiny \(\operatorname{Im}\varepsilon_r>0\), which the branch rule maps
there).

## Run

```bash
python examples/maxwell/waveguide_sparams.py                    # n = 10, 9 frequencies, degree 1
python examples/maxwell/waveguide_sparams.py --n 16 --n-freq 21 --plot sparams.png
python examples/maxwell/waveguide_sparams.py --n 6 --degree 2   # Nédélec elements of degree 2
```

`main(n, n_freq, plot, degree)` prints, for both cases, the degree, the
number of DOFs of the space, the computed and analytic \(S_{11}\),
\(S_{21}\), their differences and the power sum, writes a figure of
\(|S_{11}|\), \(|S_{21}|\) and the errors to `plot` when one is given
(matplotlib, Agg backend; nothing is written otherwise), and returns the
frequencies and the computed and analytic values as tensors. `degree` (also
of `solve_sweep`) is an integer from 1 to 4; the quadrature orders stay the
defaults of the assembler and of `WavePort`, `2 · degree`, except for the
cells at degree 2: the order-4 rule of the tetrahedron has a negative weight,
so the assembler takes the order-5 rule there. Both integrate the
constant-coefficient products of this example exactly, and the S-parameters
agree to 5e-14.

## Accuracy

Errors at the three frequencies 8, 9 and 10 GHz (the largest of the three),
on the 50 mm guide, for the empty guide and the plug \(\varepsilon_r=1.5\),
with the lost power \(1-|S_{11}|^2-|S_{21}|^2\) of the empty guide (CPU,
float64; measured with `solve_sweep` and `analytic`):

| `n` | DOFs (empty) | empty \(\lvert S_{11}\rvert\) | empty \(\lvert S_{21}-e^{-i\beta_1L}\rvert\) | plug \(\lvert\Delta S_{11}\rvert\) | plug \(\lvert\Delta S_{21}\rvert\) | lost power |
|---:|---:|---:|---:|---:|---:|---:|
| 6 | 2,065 | 1.4e-2 | 7.4e-3 | 2.6e-2 | 9.1e-3 | 1.2e-3 |
| 12 | 12,469 | 4.5e-3 | 1.1e-2 | 7.0e-3 | 1.4e-2 | 1.1e-4 |
| 24 | 102,435 | 1.0e-3 | 1.1e-3 | 1.3e-3 | 1.7e-3 | 6.5e-6 |

From `n = 12` to `24` every error decreases at second order or faster:
\(|S_{11}|\) at a rate of 2.2, the \(S_{21}\) errors at 3.0 to 3.4 and the
lost power at 4.0. Between `n = 6` and `12` the \(S_{21}\) error of the 50 mm
guide grows: what is left of it is the phase error of the volume
discretisation, which changes sign there (on a 12 mm guide it is 3.1e-3 and
2.4e-3 at `n = 6` and `12`). The magnitude error \(1-|S_{21}|\) of the empty
guide is 6.9e-4, 6.4e-5 and 3.8e-6.

The lost power is the part of the port traces that is not the launched
discrete mode, which the port term absorbs (see above); it falls at fourth
order. Before the read-out was normalised by \(m_P\), the amplitudes were
divided by the analytic norm \(m=\oint|\mathbf n\times\mathbf e|^2\), which
biased every amplitude by \(\delta=1-m_P/m\), of second order (2.0e-2,
6.1e-3 and 1.4e-3 at `n = 6`, `12` and `24`): the empty guide then showed a
lost power of about \(2\delta\) (4.1e-2, 1.2e-2 and 2.8e-3) and
\(1-|S_{21}|\approx\delta\) (2.1e-2, 6.1e-3 and 1.4e-3) whatever its length.
That was an error of the read-out, not power absorbed by the ports: the new
read-out of the same solutions removes 97 to 99.8 % of that loss, and the
\(S_{21}\) errors at `n = 24` drop from 1.8e-3 and 2.0e-3 to 1.1e-3 and
1.7e-3. \(|S_{11}|\) of the empty guide at 8, 9 and 10 GHz at `n = 24` goes
from 1.7e-3, 1.4e-3 and 3.9e-4 to 2.8e-4, 7.0e-5 and 1.0e-3; the old value at
10 GHz was smaller by an accidental cancellation with \(-\delta\). With a
lossy plug, \(\varepsilon_r=1.5-0.2i\), the power sum
\(|S_{11}|^2+|S_{21}|^2\) (analytic 0.466 to 0.474) is reproduced within
7.9e-3, 2.5e-3 and 4.4e-4 at `n = 6`, `12` and `24` (3.4e-2, 1.1e-2 and
2.4e-3 with the old read-out).

### Degree 2

`degree=2` (`--degree 2`) puts Nédélec elements of degree 2 on the same
meshes; the volume assembly and the ports then use their default quadrature
orders, 5 on the cells (15 points) and 4 on the ports. The same errors (8, 9
and 10 GHz, the largest of the three, CPU, float64):

| `n` | DOFs (empty) | empty \(\lvert S_{11}\rvert\) | empty \(\lvert S_{21}-e^{-i\beta_1L}\rvert\) | plug \(\lvert\Delta S_{11}\rvert\) | plug \(\lvert\Delta S_{21}\rvert\) | lost power |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 1,130 | 1.9e-3 | 2.9e-3 | 2.3e-3 | 2.8e-3 | 2.9e-3 |
| 6 | 10,286 | 6.2e-5 | 1.7e-3 | 6.0e-4 | 2.4e-3 | 5.7e-5 |
| 12 | 64,386 | 4.2e-6 | 7.9e-5 | 3.1e-5 | 1.2e-4 | 3.8e-6 |

From `n = 6` to `12` every error decreases at fourth order (3.9 to 4.4);
from `n = 3` to `6` the \(S_{21}\) errors decrease by factors of 1.7 and 1.2
only. Here the normalisation by the analytic norm explained only part of the
old lost power (35, 51 and 55 % of 4.5e-3, 1.2e-4 and 8.4e-6 at `n = 3`, `6`
and `12`, with \(\delta\) = 7.8e-4, 3.0e-5 and 2.3e-6): the rest, also of
fourth order, is genuine absorption of the non-mode part of the port traces
by the port term. On the same meshes degree 1 is less accurate, by factors
of 4 to 230 at `n = 6` and 28 to 1,100 at `n = 12` (at `n = 3`, 251 DOFs,
degree 1 gives 9.0e-2, 6.9e-1, 1.8e-1, 9.6e-1 and 6.8e-3), and degree 2 at
`n = 3` with 1,130 DOFs has S-parameter errors within a factor of 3 of those
of degree 1 at `n = 24` with 102,435 DOFs (its lost power is 450 times
larger). On a 30 mm guide (`a = 20` mm, `b = 10` mm, empty, 9, 11 and 13 GHz,
the larger of the \(S_{11}\) and \(S_{21}\) errors), refining from `n = 2` to
`4` reduces the error from 0.97 to 9.7e-2 at degree 1 and from 7.4e-2 to
7.0e-3 at degree 2.

## Gradient with respect to the permittivity

The S-parameters are differentiable in \(\varepsilon_r\) (real or complex)
through assembly, condensation and the LU solve, whose adjoint is one more
sparse solve with the conjugate transpose:

```python
eps = torch.tensor(1.5 - 0.1j, dtype=torch.complex128, requires_grad=True)
S11, S21 = solve_sweep(mesh, a, b, L, freqs, eps_r=eps, plug=(10e-3, 30e-3))
(S21.abs() ** 2).sum().backward()          # eps.grad = ∂/∂Re ε + i ∂/∂Im ε
```

`solve_sweep(..., device="cuda")` assembles on the GPU and moves the matrix
values and the right-hand side to the CPU for the solve by plain tensor
moves, which keeps the gradient.

## Cost

The direct solve dominates. Measured on one Grace CPU (72 cores, float64,
the plug geometry, `n = 24` the empty guide of the same size;
`solve(method="lu")`, which calls SciPy's sequential SuperLU):

| `n` | DOFs | cells | assembly of `S`, `M`, ports (first call) | LU solve per frequency | peak memory |
|---:|---:|---:|---|---:|---:|
| 19 | 48,615 | 38,304 | 0.05 s, 0.01 s, 0.02 s | 16 s | 1.8 GB |
| 24 | 102,435 | 82,368 | below 0.2 s | 96 s | |
| 30 | 187,113 | 152,100 | 0.19 s, 0.08 s, 0.03 s | 339 s | 11.6 GB |
| 36 | 328,522 | 269,568 | 0.39 s, 0.07 s, 0.04 s | not finished in 10 min | |

The solve time grows like \(N^{2.3}\), so the direct solve stops being
practical for a sweep between \(2\cdot10^5\) and \(3\cdot10^5\) DOFs (about
20 minutes per frequency projected at `n = 36`). The fill-reducing ordering
matters: on the same matrix at `n = 19`, SuperLU with
`permc_spec="MMD_AT_PLUS_A"` factors in 6.3 s instead of 15.8 s (COLAMD, the
default of the call above). Larger problems need a parallel direct solver
or a preconditioned iterative solver for the indefinite Maxwell system.

Assembly is cheap on either device. On one GH200 GPU the first assembly of
`S` (index tensors and bilinearity probe included) takes 0.04 s at `n = 19`,
0.19 s at `n = 30` and 0.63 s at `n = 48` (765,813 DOFs, 635,040 cells,
5.0 GB of GPU memory), a repeated one 1 to 12 ms, both ports 0.02 to 0.04 s,
and moving the values of the system matrix to the CPU 2 ms at `n = 48`.
`solve_sweep(..., device="cuda")` agrees with the CPU to 2e-15, gradients
included. A port's norm \(m_P\) costs one sparse LU of its face matrix on the
CPU, with its check for positive definiteness: about 2 ms at `n = 24` (757
free DOFs), and at degree 4 on a port of 2,016 facets (36,012 free DOFs)
0.16 s of a construction of 0.25 s.

Above degree 1 the system is larger and denser on the same mesh: at degree 2
and `n = 12` (64,386 DOFs) one LU solve takes about 40 s. The volume
assembly materialises \(Q\,n_b^2\) values per tetrahedron for every executed
pair of fields (at degree 2 \(Q = 15\) and \(n_b = 20\), about 48 kB in
float64; at degree 3 \(Q = 24\), \(n_b = 45\), about 390 kB), so pass
`batch_size` to `solve_sweep` on meshes beyond about \(10^5\) tetrahedra at
degree 2 and \(10^4\) at degree 3. Curl-curl plus mass on a unit-cube mesh of
\(10^5\) tetrahedra, on one RTX PRO 6000 Blackwell GPU with chunks of 20,000
cells at degree 2 and 2,000 at degree 3, takes 1.9 s and 8.9 s for the first
assembly (index tensors and bilinearity probe included) and 0.095 s and
0.58 s for a repeated one (the fastest of three further calls). The peak of
the GPU memory allocated by PyTorch is 6.2 GB and 9.8 GB; the peak resident
memory of the process on the host is 5.2 GB and 22 GB, of which about 1 GB
is reached in the setup and the rest in the first assembly, which builds
the index tensors on the CPU. At degree 2 on \(10^6\) tetrahedra (6.4
million DOFs, 2.8e8 non-zeros) the assembly takes 16.1 s and 0.90 s, with
15.2 GB of allocated GPU memory and 39 GB of host memory (2 GB after the
setup). With the order-4 rule (\(Q = 11\)) the repeated degree-2 assembly
takes 0.068 s and 0.64 s with 4.9 GB and 13.9 GB of allocated GPU memory. In
these runs the 15 points of the order-5 rule took about 40 % more time in
the repeated assembly and 28 % and 10 % more allocated GPU memory (from the
unrounded peaks); the first assembly took 1 to 7 % longer at \(10^5\)
tetrahedra, where two runs of the same case differed by up to 6 %, and
about 2 % longer at \(10^6\). [`assembly_cost.py`](assembly_cost.py)
measures these figures; they are for float64, PyTorch 2.10 with CUDA 12.8 and
16 threads of an AMD EPYC 9654 CPU.

# Continuous S-parameters of Numerical Port Modes

`port_mode_phase.py` follows the S-parameters of numerical port modes
(`port_modes`, experimental) along a parameter sweep and a frequency sweep,
once with the default modes and once with the modes of every point aligned
to those of the previous point, `port_modes(..., reference=previous)`.

## Problem

`port_modes` computes the modes of a port as eigenvectors \(x_k\), each
fixed up to a factor; by default its largest transverse DOF is 1. The
S-parameters use \(x_k/\sqrt{N_k}\) with \(N_k=x_k^\top r_k\), so the factor
changes them only by signs \(\sigma_k=\pm1\), \(S_{lk}\to\sigma_l\sigma_k
S_{lk}\). Those signs are not continuous: where the largest DOF of a mode
ties in magnitude with another DOF of the opposite sign (mirror images in a
symmetric cross-section), an arbitrarily small change of a parameter flips
the mode. Where two modes cross in \(\operatorname{Re}\beta^2\), the listing
swaps them, and with them two rows and columns of S. No normalisation
computed from the modes at one point alone avoids this everywhere: a real
eigenvector carried around a degeneracy in a plane of two parameters comes
back with the opposite sign (G. Herzberg and H. C. Longuet-Higgins, Discuss.
Faraday Soc. 35, 77–82, 1963). A sweep, though, is a path. Given the modes
of the previous point as `reference=`, `port_modes` keeps the reference's
order (the modes matched by their overlap in the inner product of the port
operator) and scales every simple mode to \(|N_k|=1\) with the sign that
follows the reference.

The guide is \([0,2]\times[0,1]\times[0,0.5]\) (`structured_box`,
\(4\times2\times2\) cells) with perfectly conducting side walls,
\(\mu=1\), five modes on each of the ports \(z=0\) and \(z=0.5\), and the
zero remainder of `MultiModeWavePort`; the permittivity is set per cell, by
its centroid:

| sweep | \(\varepsilon\) | swept |
|---|---|---|
| parameter | \(1+\delta\,((x-1)+0.4\,(y-0.5))\) where \(z<0.25\), 1 elsewhere | \(\delta\) from \(+10^{-7}\) to \(-10^{-7}\) at \(k_0=4.75\) |
| frequency | 4 where \(\lvert x-1\rvert<0.5\), 1 elsewhere | \(k_0\) from 2.9 to 4.5 |

At \(\delta=0\) the guide is empty and its cross-section is symmetric under
the half-turn \((x,y)\mapsto(2-x,1-y)\), which maps every DOF of a port to
one of the same magnitude: the default signs of modes 2, 4 and 5 of the port
\(z=0\) differ between \(\delta>0\) and \(\delta<0\). The load of the
frequency sweep keeps that symmetry, so the largest DOFs tie at every
\(k_0\) and the default signs follow the round-off of the eigensolver; at
degree 1, modes 2 and 3 (of opposite symmetry) cross near \(k_0=3.6\). All
ten modes propagate at every point of both sweeps.

## Run

```bash
python examples/maxwell/port_mode_phase.py      # degrees 1 and 2, four refinements, one step at up to 257 points
python examples/maxwell/port_mode_phase.py --degrees 1 --delta-points 41 --freq-points 65 --refinements 2
```

`main(degrees, delta_points, freq_points, refinements, halvings)` runs each
sweep at `delta_points` (`freq_points`) points and again with the step
halved, `refinements − 1` times, and prints, for the default and the aligned
modes, the largest change of S between neighbouring points, the number of
steps where an entry changes sign (it turns by more than about 150 degrees
in one step, from a modulus of at least 0.01) and the number of steps where
the default listing changes order. Then it sweeps one step of the finest
sweep on its own, at 3, 5, 9, ..., \(2^{\text{halvings}}+1\) points: with
the default modes the step of the largest sign change, with the aligned
modes the step of the largest change. It also checks, at every point, that
the aligned S is the default one up to signs and the order (the same
\(|S|\)), with the same reciprocity \(\max|S-S^\top|\) and unitarity
\(\max|S^{\mathsf H}S-I|\).

## Output

With the defaults, about ten minutes on one core of an AMD EPYC 7763
(float64, torch 2.10). The largest change of S between neighbouring points,
then the number of steps where an entry changes sign:

| sweep, degree | points | default | aligned |
|---|---|---|---|
| \(\delta\), 1 | 21, 41, 81, 161 | 1.985 at each; 1 | 2.70e-7, 1.35e-7, 6.75e-8, 3.37e-8; 0 |
| \(\delta\), 2 | 21, 41, 81, 161 | 2.000 at each; 1 | 4.69e-5, 2.34e-5, 1.17e-5, 5.86e-6; 0 |
| \(k_0\), 1 | 33, 65, 129, 257 | 1.02, 1.21, 1.27, 1.30; 25, 42, 93, 189 | 0.794, 0.776, 0.560, 0.472; 5, 2, 1, 0 |
| \(k_0\), 2 | 33, 65, 129, 257 | 0.107, 0.135, 0.148, 0.452; 23, 46, 88, 189 | 0.107, 0.135, 0.148, 0.452; 2, 3, 3, 2 |

At degree 1 the default listing changes order once in the frequency sweep
(modes 2 and 3 cross); the aligned listing keeps it. One step of the finest
sweep, swept on its own at 3, 5, 9, ..., 257 points (largest change of S):

| sweep, degree | default, at its largest sign change | aligned, at its largest change |
|---|---|---|
| \(\delta\), 1 | 1.985 at each | 1.69e-8, halving to 1.32e-10 |
| \(\delta\), 2 | 2.000 at each | 2.93e-6, halving to 2.34e-8 |
| \(k_0\), 1 | 1.29 to 1.32 | 0.353, halving to 3.25e-3 |
| \(k_0\), 2 | 0.39 to 0.56 | 0.50, 0.62, 0.83, 0.73, then halving from 0.433 to 0.0622 |

A jump of the default S stays however small the step. The aligned S changes
by the step times its derivative. In the frequency sweep that derivative is
large in places: the modes beyond the five listed see the zero remainder,
so those that propagate are trapped between the ports, and S varies fast
near their resonances and where one of them reaches its cut-off. The largest
aligned steps lie at the cut-off of the seventh mode near \(k_0=3.247\)
(degree 1) and at a resonance near \(k_0=3.93\) (degree 2). Those entries do
not depend on the signs, so the default sweep has the same largest change
at degree 2, and there an entry can turn by more than 150 degrees in a step
of the aligned sweep too. Zoomed in, the change halves once the step
resolves the feature. At every point, \(|S|\) of the aligned modes equals
that of the default ones (reordered) to 3e-12, and both are symmetric and
unitary to 2.1e-10.

# Discrete de Rham Complex

`derham_complex.py` and `derham_timing.py` check and time the matrices of the
discrete derivatives of `tensormesh.space.derham`: the gradient \(G\)
(`"Lagrange"` \(k\) → `"N1curl"` \(k\)), the curl \(C\) (`"N1curl"` \(k\) →
`"RT"` \(k\) in 3-D, → `"DG"` \(k-1\) in 2-D), the rotated gradient \(R\)
(2-D, `"Lagrange"` \(k\) → `"RT"` \(k\)) and the divergence \(D\) (`"RT"` \(k\)
→ `"DG"` \(k-1\)), for \(k = 1, \dots, 4\). These are the discrete gradient
and curl that auxiliary-space preconditioners for H(curl) and H(div) problems
take (Hiptmair and Xu, SIAM J. Numer. Anal. 45, 2007; Kolev and Vassilevski,
J. Comput. Math. 27, 2009).

## What is checked

* **complex**: \(\|CG\|_2 / (\|C\|_2 \|G\|_2)\) and \(\|DC\|_2 / (\|D\|_2
  \|C\|_2)\) (2-D: \(CG\) and \(DR\)) on unstructured meshes of the unit cube
  and square, without and with essential conditions on the boundary;
* **exact**: the derivative of a random discrete function against the function
  of the mapped DOFs at the quadrature points;
* **betti**: the dimensions of the cohomology, \(\dim\ker d_i -
  \operatorname{rank} d_{i-1}\), on a cube, a cube with a through-hole and a
  cube with a cavity (a square and a square with a hole in 2-D), without and
  with essential conditions on the whole boundary, which must be the Betti
  numbers of the domain and those of the domain relative to its boundary
  (for spaces of matching degrees on meshes whose points all belong to
  cells: an unused mesh point gives a `"Lagrange"` DOF of the mesh order and
  a zero column of \(G\));
* **commuting**: \(\|d\,I u - I\,du\|_{L^2} / \|du\|_{L^2}\) for smooth
  fields on uniform refinements. Between the Nédélec and Raviart–Thomas
  moments the interpolants commute, so the curl (3-D) and the divergence
  against the \(L^2\) projection onto `"DG"` agree up to the quadrature error
  of the moments; the nodal `"Lagrange"` and `"DG"` interpolants commute only
  with polynomials of their degree, so the gradient (\(k \ge 2\)), the 2-D
  curl and the divergence against the nodal interpolant differ by an
  interpolation error;
* **weak**: \(\max|B - MA| / \max|B|\) for the weak derivatives \(B\)
  assembled from forms (\(\int w\cdot\nabla u\), \(\int q\cdot\nabla\times
  w\), \(\int v\,\nabla\cdot q\), …) and the mass matrices \(M\) of the
  targets.

## Run

```bash
python derham_complex.py                                  # all checks, k = 1..4
python derham_complex.py --checks complex betti --degrees 1 2
python derham_timing.py --n 8 16 32 --degrees 1 2 3 4     # CPU
python derham_timing.py --device cuda --n 8 16 32 --json timing.json
```

The Betti numbers at \(k = 4\) on the 3-D domains need dense singular value
decompositions of matrices with up to about 8,600 rows (about a minute each).

## Results

All checks at \(k = 1, \dots, 4\) on one CPU node (float64, PyTorch 2.10):

* **complex**: at most 2.2e-14 in 3-D (387 tetrahedra) and 8.4e-15 in 2-D
  (120 triangles), with and without essential conditions, and 0 at
  \(k = 1\), where the matrices are the incidence matrices of the mesh (the
  divergence scaled by \(1/|K|\)).
* **exact**: at most 2.1e-13 (the gradient at \(k = 4\) in 3-D), the others
  at most 3.3e-14.
* **betti**: the dimensions are the Betti numbers at every degree, on every
  domain, without and with conditions on the whole boundary:

  | domain | without conditions | with conditions |
  |---|---|---|
  | square | 1, 0, 0 | 0, 0, 1 |
  | square with a hole | 1, 1, 0 | 0, 1, 1 |
  | cube | 1, 0, 0, 0 | 0, 0, 0, 1 |
  | cube with a through-hole | 1, 1, 0, 0 | 0, 0, 1, 1 |
  | cube with a cavity | 1, 0, 1, 0 | 0, 1, 0, 1 |

* **commuting** (uniform meshes with `n` = 2, 4, 8 cells per side): the 3-D
  curl and the divergence against the \(L^2\) projection commute to the
  quadrature error of the moments, at most 1.2e-10 at `n = 8` (\(k = 4\);
  below 2e-12 for \(k \le 3\)), falling at rates of about 6 to 9 until
  round-off. The gradient commutes at \(k = 1\) up to the quadrature error of
  the edge moments of the interpolant of the gradient (1e-15 for this field;
  a rapidly varying one differs by more) and for \(k = 2, 3,
  4\) differs from the interpolant of the gradient by an interpolation error,
  2.5e-5, 1.1e-5 and 3.6e-7 at `n = 8`, at rates 3, 3 and 4 (the same rates
  in 2-D). The divergence and the 2-D curl against the nodal `"DG"`
  interpolant converge at rates 2, 2, 3 and 4.
* **weak**: at most 1.2e-13.

Assembly time and memory with `derham_timing.py` on the unit cube with `n` =
8, 16 and 32 cells per side (3,072, 24,576 and 196,608 tetrahedra), float64,
PyTorch 2.10: CPU on one AMD EPYC 7H12 node (16 threads, a node shared with
other jobs, so that repeated runs differ by up to about 20 %), GPU on one
NVIDIA GeForce RTX 4090 (24 GB). Each map runs in a fresh process. *First*
is the time of the first call, assembly plus the tabulation of the reference
blocks of the degree (cached afterwards); *median* is the median of the
calls after it (seven on the CPU, three on the GPU). Storage is that of the
result, 24 bytes per non-zero (values and two int64 indices); the peak is
the memory of the first call above what was in use before it, result
included.

| `n` | cells | \(k\) | map | non-zeros | CPU first [s] | CPU median [s] | GPU first [s] | GPU median [s] | storage [MiB] | CPU peak [MiB] | GPU peak [MiB] |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 3,072 | 1 | G | 8,368 | 0.029 | 0.003 | 0.022 | 0.001 | 0.2 | 3.1 | 0.6 |
| 8 | 3,072 | 1 | C | 19,584 | 0.016 | 0.003 | 0.010 | 0.001 | 0.4 | 4.0 | 1.3 |
| 8 | 3,072 | 1 | D | 12,288 | 0.009 | 0.003 | 0.112 | 0.001 | 0.3 | 5.1 | 9.2 |
| 8 | 3,072 | 2 | G | 73,144 | 0.059 | 0.006 | 0.028 | 0.002 | 1.7 | 9.2 | 4.3 |
| 8 | 3,072 | 2 | C | 135,168 | 0.052 | 0.008 | 0.016 | 0.001 | 3.1 | 17 | 7.8 |
| 8 | 3,072 | 2 | D | 129,024 | 0.028 | 0.005 | 0.073 | 0.001 | 3.0 | 17 | 16 |
| 8 | 3,072 | 3 | G | 426,608 | 0.106 | 0.018 | 0.035 | 0.002 | 9.8 | 32 | 24 |
| 8 | 3,072 | 3 | C | 589,824 | 0.104 | 0.018 | 0.028 | 0.001 | 14 | 38 | 33 |
| 8 | 3,072 | 3 | D | 798,720 | 0.063 | 0.016 | 0.064 | 0.001 | 18 | 43 | 52 |
| 8 | 3,072 | 4 | G | 1,732,352 | 0.260 | 0.043 | 0.065 | 0.003 | 40 | 122 | 96 |
| 8 | 3,072 | 4 | C | 1,991,040 | 0.291 | 0.039 | 0.074 | 0.002 | 46 | 112 | 111 |
| 8 | 3,072 | 4 | D | 3,237,888 | 0.449 | 0.076 | 0.092 | 0.002 | 74 | 159 | 184 |
| 16 | 24,576 | 1 | G | 62,048 | 0.021 | 0.006 | 0.008 | 0.002 | 1.4 | 2.8 | 4.4 |
| 16 | 24,576 | 1 | C | 152,064 | 0.020 | 0.009 | 0.007 | 0.002 | 3.5 | 13 | 9.9 |
| 16 | 24,576 | 1 | D | 98,304 | 0.017 | 0.010 | 0.053 | 0.001 | 2.2 | 12 | 17 |
| 16 | 24,576 | 2 | G | 560,624 | 0.072 | 0.024 | 0.020 | 0.004 | 13 | 36 | 33 |
| 16 | 24,576 | 2 | C | 1,056,768 | 0.081 | 0.028 | 0.018 | 0.003 | 24 | 59 | 61 |
| 16 | 24,576 | 2 | D | 1,032,192 | 0.052 | 0.028 | 0.057 | 0.002 | 24 | 66 | 67 |
| 16 | 24,576 | 3 | G | 3,323,872 | 0.183 | 0.081 | 0.046 | 0.005 | 76 | 188 | 186 |
| 16 | 24,576 | 3 | C | 4,644,864 | 0.220 | 0.116 | 0.033 | 0.005 | 106 | 218 | 261 |
| 16 | 24,576 | 3 | D | 6,389,760 | 0.199 | 0.159 | 0.068 | 0.005 | 146 | 308 | 360 |
| 16 | 24,576 | 4 | G | 13,621,504 | 0.557 | 0.322 | 0.079 | 0.012 | 312 | 653 | 739 |
| 16 | 24,576 | 4 | C | 15,754,752 | 0.555 | 0.401 | 0.087 | 0.012 | 361 | 763 | 862 |
| 16 | 24,576 | 4 | D | 25,903,104 | 0.827 | 0.675 | 0.105 | 0.016 | 593 | 1,199 | 1,414 |
| 32 | 196,608 | 1 | G | 477,376 | 0.037 | 0.018 | 0.014 | 0.004 | 11 | 3.1 | 34 |
| 32 | 196,608 | 1 | C | 1,198,080 | 0.053 | 0.035 | 0.016 | 0.005 | 27 | 67 | 78 |
| 32 | 196,608 | 1 | D | 786,432 | 0.041 | 0.032 | 0.049 | 0.004 | 18 | 65 | 77 |
| 32 | 196,608 | 2 | G | 4,388,320 | 0.183 | 0.131 | 0.034 | 0.011 | 100 | 213 | 259 |
| 32 | 196,608 | 2 | C | 8,355,840 | 0.290 | 0.228 | 0.034 | 0.013 | 191 | 454 | 486 |
| 32 | 196,608 | 2 | D | 8,257,536 | 0.243 | 0.219 | 0.057 | 0.010 | 189 | 436 | 488 |
| 32 | 196,608 | 3 | G | 26,237,888 | 0.732 | 0.587 | 0.063 | 0.029 | 601 | 1,224 | 1,444 |
| 32 | 196,608 | 3 | C | 36,864,000 | 1.069 | 0.997 | 0.065 | 0.034 | 844 | 1,696 | 2,055 |
| 32 | 196,608 | 3 | D | 51,118,080 | 1.299 | 1.149 | 0.089 | 0.037 | 1,170 | 2,403 | 2,816 |
| 32 | 196,608 | 4 | G | 108,027,392 | 2.794 | 2.471 | 0.147 | 0.073 | 2,473 | 4,945 | 5,855 |
| 32 | 196,608 | 4 | C | 125,343,744 | 3.325 | 3.157 | 0.170 | 0.088 | 2,869 | 5,747 | 6,858 |
| 32 | 196,608 | 4 | D | 207,224,832 | 5.117 | 4.769 | 0.205 | 0.127 | 4,743 | 9,544 | 11,248 |

The cost is that of gathers over the non-zeros and one sort of them by row
and column: at `n = 32` and \(k = 4\) the warm assembly runs at about 40 to
44 million non-zeros per second on the CPU and 1.4 to 1.6 billion per second
on the GPU in these runs. At `n = 32` and \(k \ge 2\) the peak is 2.0 to 2.4
(CPU) and 2.4 to 2.6 (GPU) times the storage, most of it the sort; on the
smaller meshes fixed costs weigh more. On the GPU the first call of the
divergence, the only one of the three maps in 3-D that computes Jacobian
determinants, takes 0.02 to 0.09 s longer than those of the other two at the
same `n` and \(k\). The CPU peak is the growth of the
high-water mark of the resident set size, which misses allocations served
from memory the process already holds (the gradient at \(k = 1\), `n = 32`).

# Auxiliary-Space Preconditioners

`auxiliary_study.py` measures the auxiliary-space preconditioners `AMS` and
`ADS` of `tensormesh.space` (experimental; Hiptmair and Xu, SIAM J. Numer.
Anal. 45, 2007; Kolev and Vassilevski, J. Comput. Math. 27, 2009, and SIAM J.
Sci. Comput. 34, 2012) on the matrices of the coercive forms

```text
AMS:  (α curl u, curl v) + (β u, v)   on "N1curl" k
ADS:  (α div u, div v) + (β u, v)     on "RT" k
```

on unstructured tetrahedral meshes of the unit cube (`Mesh.gen_cube` with
the characteristic lengths \(h\) = 0.4, 0.2, 0.1, 0.05 and 0.025), with
\(n \times u = 0\) (\(n \cdot u = 0\)) on the whole boundary. Conjugate
gradients solve \(A x = b\) for a random \(b\) from \(x = 0\) to
\(\|b - A x\|_2 \le 10^{-8} \|b\|_2\) (the recursively updated residual),
preconditioned with

* **aux**: `AMS` / `ADS` with their defaults. A Chebyshev smoother of degree
  2 in \(D_{\ell_1}^{-1} A\) before and after the corrections, which come
  from the discrete gradient \(G\) (curl \(C\) for ADS) and the three
  components \(\Pi_c\) of the interpolation \(\Pi\) of vector `"Lagrange"`
  fields of the same degree, taken one after another and back
  (\(G, \Pi_0, \Pi_1, \Pi_2, \Pi_1, \Pi_0, G\)). Each auxiliary problem gets
  one V-cycle of `solver="auto"`: NVIDIA AmgX on the GPU (PMIS coarsening,
  distance-two interpolation, l1-Jacobi smoothing, set up on the GPU) and,
  on the CPU, a V-cycle over the hierarchy of PyAMG's classical AMG
  (Ruge–Stüben coarsening with its second pass and classical interpolation,
  set up by PyAMG) with one l1-Jacobi sweep before and after the coarse-grid
  correction on every level and the inverse of the coarsest matrix computed
  once in the setup, a fixed symmetric positive definite map (`amg_solver`).
  In ADS, \(C^\top A C\) gets an AMS cycle without the
  gradient correction, which takes its three components in turn as well
  (\(C, \Pi_0, \Pi_1, \Pi_2, \Pi_1, \Pi_0, C\) outside, \(\Pi_0, \Pi_1,
  \Pi_2, \Pi_1, \Pi_0\) inside);
* **exact**: the same cycle with exact auxiliary solves (`solver="direct"`:
  cuDSS on the GPU, SuperLU on the CPU), which separates the preconditioner
  from the multigrid of its auxiliary problems;
* **Jacobi**: the diagonal of \(A\);

and are compared with a sparse direct solve (`SparseTensor.factorize`:
cuDSS on the GPU, SciPy's SuperLU on the CPU). The coefficients are

* \(\alpha = 1\) and \(\beta\) = 1, 1e-2, 1e-4 and 1e-6 (1, 1e-3 and 1e-6 for
  ADS);
* **α-jump**: \(\alpha = 10^6\) on the cells whose centroid lies in the inner
  cube \((1/4, 3/4)^3\), 1 elsewhere, \(\beta = 1\);
* **β-jump**: \(\beta = 1\) in the inner cube and \(10^{-6}\) elsewhere,
  \(\alpha = 1\) (a conductor in air).

At \(h = 0.4\) no centroid lies in the inner cube: there the jump cases are
\(\beta = 1\) and \(\beta = 10^{-6}\).

GPU: one NVIDIA GeForce RTX 4090 (24 GB) with an AMD EPYC 9554 host; CPU: one
AMD EPYC 7H12 node, 16 threads (a node shared with other jobs). float64,
PyTorch 2.10, torch-sla 0.4.2, PyAMG 5.3, cuDSS 0.7 and AmgX 2.5 through
torch-amgx 0.1.0a14. Each mesh, degree, case and method runs in a fresh
process.

## Run

```bash
python auxiliary_study.py --family N1curl --device cuda --h 0.4 0.2 0.1 0.05 0.025 --degrees 1 2 --json ams_cuda.json
python auxiliary_study.py --family N1curl --device cpu --h 0.4 0.2 0.1 0.05 0.025 --degrees 1 --json ams_cpu.json
python auxiliary_study.py --family RT --device cuda --h 0.4 0.2 0.1 0.05 0.025 --degrees 1 \
    --cases beta=1 beta=1e-3 beta=1e-6 alpha-jump beta-jump --json ads_cuda.json
python auxiliary_study.py --report ams_cuda.json ams_cpu.json ads_cuda.json      # the tables below
python auxiliary_study.py --spectrum --h 0.4 0.2 0.1 --cases beta=1 alpha-jump beta-jump
```

`--methods` selects among `aux`, `aux-exact`, `jacobi` and `direct`,
`--max-dofs` and `--timeout` bound the runs, and a method that fails (out of
memory, over time) is not run again on finer meshes of the degree, one that
does not converge in `--maxiter` (20,000) iterations not on finer meshes of
the degree and case. In the tables, `nc` marks no convergence, `oom` a run
out of memory, `t/o` one over the time limit (1,800 s) and `-` a run that
was not made. The variants of the cycle and of the auxiliary solver compared
below are options of the same script, which `--report` leaves out of its
tables:

```bash
python auxiliary_study.py --device cuda --h 0.025 --methods aux aux-exact --summed         # Π in one step
python auxiliary_study.py --device cuda --h 0.025 --methods aux aux-exact --smoother l1_jacobi --sweeps 1
python auxiliary_study.py --device cpu --h 0.05 0.025 --methods aux --aux-solver amg --aux-options '{"CF": "RS"}'
python auxiliary_study.py --device cpu --h 0.05 0.025 --methods aux --aux-solver amg \
    --aux-options '{"method": "smoothed_aggregation"}'
python auxiliary_study.py --device cpu --h 0.05 0.025 --methods aux --aux-solver amg \
    --aux-options '{"interpolation": "direct"}'
python auxiliary_study.py --family RT --device cuda --h 0.2 0.1 0.05 --degrees 2 --methods aux-exact \
    --vector block                                                                     # Π as one map
```

## Iteration counts

Each cell gives the iterations of aux / exact / Jacobi.

### H(curl): AMS on the GPU (aux: AmgX)

"N1curl" k = 1

| h | DOFs | β = 1 | β = 1e-2 | β = 1e-4 | β = 1e-6 | α-jump | β-jump |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.4 | 108 | 10 / 10 / 42 | 11 / 11 / 48 | 11 / 11 / 54 | 11 / 11 / 59 | 10 / 10 / 42 | 11 / 11 / 59 |
| 0.2 | 548 | 11 / 11 / 203 | 11 / 11 / 361 | 11 / 11 / 527 | 11 / 11 / 708 | 24 / 24 / 1990 | 11 / 11 / 1184 |
| 0.1 | 4268 | 11 / 11 / 444 | 11 / 11 / 819 | 11 / 11 / 1180 | 11 / 11 / 1673 | 26 / 26 / 15173 | 12 / 12 / 13783 |
| 0.05 | 38114 | 13 / 12 / 953 | 14 / 12 / 1800 | 15 / 12 / 2587 | 16 / 12 / 3495 | 20 / 17 / nc | 16 / 12 / nc |
| 0.025 | 317111 | 13 / 11 / 1858 | 14 / 11 / 3474 | 15 / 11 / 5055 | 15 / 11 / 6738 | 20 / 18 / - | 15 / 11 / - |

"N1curl" k = 2

| h | DOFs | β = 1 | β = 1e-2 | β = 1e-4 | β = 1e-6 | α-jump | β-jump |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.4 | 796 | 11 / 11 / 395 | 11 / 11 / 769 | 11 / 11 / 1119 | 11 / 11 / 1554 | 11 / 11 / 395 | 11 / 11 / 1545 |
| 0.2 | 3548 | 15 / 12 / 1289 | 16 / 12 / 2957 | 16 / 12 / 4671 | 16 / 12 / 6666 | 21 / 17 / nc | 17 / 12 / nc |
| 0.1 | 25442 | 17 / 12 / 2976 | 17 / 12 / 6948 | 17 / 12 / 10822 | 17 / 12 / 15054 | 24 / 18 / - | 21 / 12 / - |
| 0.05 | 216372 | 18 / 13 / 6436 | 18 / 13 / 15261 | 18 / 13 / nc | 18 / 13 / nc | 26 / 19 / - | 18 / 13 / - |
| 0.025 | 1763012 | 19 / - / 12976 | 19 / - / nc | 19 / - / - | 19 / - / - | 28 / - / - | 19 / - / - |

"N1curl" k = 3

| h | DOFs | β = 1 | β = 1e-6 | α-jump | β-jump |
|---:|---:|---:|---:|---:|---:|
| 0.4 | 2616 | 17 / 15 / 1337 | 17 / 15 / 7079 | 17 / 15 / 1336 | 17 / 15 / 7038 |
| 0.2 | 11136 | 23 / 16 / 3749 | 24 / 16 / nc | 26 / 19 / nc | 24 / 16 / nc |
| 0.1 | 77304 | 25 / 17 / 8125 | 25 / 17 / - | 29 / 22 / - | 32 / 17 / - |
| 0.05 | 644118 | 27 / 18 / 17090 | 27 / 18 / nc | 34 / 23 / nc | 34 / 18 / nc |

"N1curl" k = 4

| h | DOFs | β = 1 | β = 1e-6 | α-jump | β-jump |
|---:|---:|---:|---:|---:|---:|
| 0.4 | 6120 | 30 / 18 / 2698 | 35 / 18 / 15919 | 30 / 18 / 2699 | 35 / 18 / 15629 |
| 0.2 | 25448 | 42 / 21 / 7425 | 43 / 21 / nc | 43 / 24 / nc | 43 / 21 / nc |
| 0.1 | 173636 | 42 / 22 / 15318 | 42 / 22 / - | 43 / 29 / - | 53 / 22 / - |
| 0.05 |  | oom / oom / oom | - / - / - | - / - / - | - / - / - |

With exact auxiliary solves the counts are level under refinement and in
\(\beta\) at every degree: 10 to 12 at \(k = 1\) and 11 to 13 at \(k = 2\)
for \(\beta\) from 1 to \(10^{-6}\) and the β-jump, 15 to 18 at \(k = 3\)
and 18 to 22 at \(k = 4\). The α-jump takes more, 17 to 26 at \(k = 1\) (the
most on the meshes of \(h = 0.2\) and 0.1, which resolve the inner cube by a
few cells), 17 to 19 at \(k = 2\), 19 to 23 at \(k = 3\) and 24 to 29 at
\(k = 4\). With AmgX V-cycles the counts follow those of exact solves at
\(k = 1\), 13 to 16 against 11 or 12 on the two finest meshes (20 at the
α-jump), so that the multigrid of the nodal problems costs a few iterations
at most. At \(k \ge 2\) they are higher and still rise slowly. On the
finest mesh with exact solves they are 18 against 13 at \(k = 2\) (19 at
\(h = 0.025\)), 27 against 18 at \(k = 3\) and 42 against 22 at \(k = 4\),
and at the α-jump 26, 34 and 43 against 19, 23 and 29. A classical V-cycle
reduces the error of the high-degree `"Lagrange"` matrices (not M-matrices,
with couplings across each cell) less than at degree 1. Jacobi takes about
twice the iterations per halving of \(h\) (1,858 at \(k = 1\), \(\beta = 1\),
317,111 DOFs), more at small \(\beta\) and high degree, and does not converge
in 20,000 iterations at the jumps on the finer meshes (`nc`). At \(k = 4\),
\(h = 0.05\) (1,430,696 DOFs, about 190 million non-zeros) every method runs
out of the 24 GB of the GPU, Jacobi included.

### H(div): ADS on the GPU (aux: AmgX)

"RT" k = 1

| h | DOFs | β = 1 | β = 1e-3 | β = 1e-6 | α-jump | β-jump |
|---:|---:|---:|---:|---:|---:|---:|
| 0.4 | 290 | 17 / 17 / 169 | 18 / 18 / 376 | 19 / 19 / 624 | 17 / 17 / 169 | 19 / 19 / 624 |
| 0.2 | 1226 | 13 / 13 / 337 | 14 / 14 / 856 | 16 / 16 / 1417 | 23 / 23 / 6093 | 18 / 18 / 5068 |
| 0.1 | 8453 | 14 / 14 / 751 | 15 / 15 / 1895 | 15 / 15 / 3310 | 18 / 16 / nc | 19 / 19 / nc |
| 0.05 | 70072 | 14 / 13 / 1594 | 15 / 14 / 4354 | 16 / 15 / 7045 | 17 / 17 / - | 16 / 17 / - |
| 0.025 | 564395 | 14 / 13 / 3236 | 15 / 14 / 8725 | 16 / 15 / 14595 | 17 / 17 / - | 14 / 14 / - |

"RT" k = 2

| h | DOFs | β = 1 | β = 1e-6 | α-jump | β-jump |
|---:|---:|---:|---:|---:|---:|
| 0.4 | 1422 | 11 / 11 / 758 | 13 / 13 / 4618 | 11 / 11 / 758 | 13 / 13 / 4618 |
| 0.2 | 5814 | 13 / 11 / 1598 | 15 / 13 / 10185 | 13 / 12 / nc | 16 / 13 / nc |
| 0.1 | 39141 | 12 / 11 / 3489 | 15 / 13 / nc | 24 / 23 / - | 17 / 13 / - |
| 0.05 | 319560 | 13 / 12 / 7522 | 16 / 14 / - | 31 / 30 / - | 18 / 14 / - |
| 0.025 | 2556456 | oom / - / - | - / - / - | - / - / - | - / - / - |

ADS is level at \(k = 1\) under refinement, in \(\beta\) and at both jumps:
13 to 19 iterations with AmgX and with exact solves from 290 to 564,395
DOFs, except 23 at the α-jump on the mesh of \(h = 0.2\), which resolves the
inner cube by a few cells. At \(k = 2\) it is level for \(\beta\) from 1 to
\(10^{-6}\) and at the β-jump (11 to 18), but at the α-jump the counts rise
with the refinement, 13, 24 and 31 at \(h = 0.2\), 0.1 and 0.05, with exact
solves as well (12, 23 and 30). The rise comes from taking the three
components of \(\Pi\) one after another, which is a block Gauss–Seidel sweep
over the components of the vector auxiliary problem \(\Pi^\top A \Pi\);
where \(\alpha = 10^6\), the div-div form couples those components strongly.
With \(\Pi\) as one map and the vector problem solved exactly
(`vector="block"`, which needs `solver="direct"` or a callable) the counts
stay level: 10, 10 and 11 at the α-jump, 10, 10 and 11 at \(\beta = 1\) and
13, 12 and 11 at the β-jump (cuDSS on the GPU); for AMS at \(k = 2\) the
block form takes 11 to 15 against 12 to 19 for the components. On 319,560
DOFs the block form took 3.2 + 0.4 s against 4.0 + 1.2 s for the components
at the α-jump, and 3.2 + 0.4 s against 4.0 + 0.5 s at \(\beta = 1\), but 2.4
times the memory (7.2 against 3.0 GiB), the factorization of the vector
matrix; with SuperLU on the CPU it took 2.5 times the setup (7.6 against 3.1
s at \(\beta = 1\) on 39,141 DOFs). The components stay the default
(`vector="components"`) of `AMS` and `ADS` with every auxiliary solver: the
AMG solvers (`"auto"`, `"amg"`, `"amgx"`) take scalar matrices only, a
default that depended on the solver would make the exact solves run another
cycle than the multigrid they are compared with, and the block form needs
more memory, which is what limits direct solves. On the mesh of
\(h = 0.025\) (2,556,456 DOFs) the setup of ADS runs out of the memory of
the GPU (see [Time and memory](#time-and-memory)).

### On the CPU (aux: AMG cycle on PyAMG's hierarchy)

"N1curl" k = 1

| h | DOFs | β = 1 | β = 1e-2 | β = 1e-4 | β = 1e-6 | α-jump | β-jump |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.4 | 108 | 10 / 10 / 42 | 11 / 11 / 48 | 11 / 11 / 54 | 11 / 11 / 59 | 10 / 10 / 42 | 11 / 11 / 59 |
| 0.2 | 548 | 11 / 11 / 203 | 11 / 11 / 362 | 11 / 11 / 532 | 11 / 11 / 703 | 24 / 24 / 2008 | 11 / 11 / 1203 |
| 0.1 | 4268 | 12 / 11 / 444 | 13 / 11 / 819 | 13 / 11 / 1243 | 14 / 11 / 1587 | 39 / 26 / 15225 | 20 / 12 / 13819 |
| 0.05 | 38114 | 13 / 12 / 953 | 13 / 12 / 1798 | 14 / 12 / 2601 | 15 / 12 / 3483 | 25 / 17 / nc | 22 / 12 / nc |
| 0.025 | 317111 | 13 / 11 / 1859 | 14 / 11 / 3474 | 15 / 11 / 5048 | 15 / 11 / 6762 | 26 / 18 / - | 25 / 11 / - |

"N1curl" k = 2

| h | DOFs | β = 1 | β = 1e-2 | β = 1e-4 | β = 1e-6 | α-jump | β-jump |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.4 | 796 | 12 / 11 / 395 | - / - / 769 | - / - / 1122 | 14 / 11 / 1545 | 12 / 11 / 395 | 14 / 11 / 1545 |
| 0.2 | 3548 | 13 / 12 / 1288 | - / - / 3016 | - / - / 4686 | 14 / 12 / 6522 | 26 / 17 / nc | 27 / 12 / nc |
| 0.1 | 25442 | 15 / 12 / 2907 | - / - / 6951 | - / - / 10860 | 14 / 12 / 15133 | 28 / 18 / - | 25 / 12 / - |
| 0.05 | 216372 | 16 / 13 / 6372 | - / - / 15280 | - / - / nc | 16 / 13 / nc | 34 / 19 / - | 29 / 13 / - |
| 0.025 | 1763012 | 19 / - / 12980 | - / - / nc | - / - / - | 22 / - / - | 35 / - / - | 37 / - / - |

"N1curl" k = 3

| h | DOFs | β = 1 | β = 1e-6 | α-jump | β-jump |
|---:|---:|---:|---:|---:|---:|
| 0.4 | 2616 | 17 / - / 1337 | 20 / - / 7052 | 17 / - / 1337 | 20 / - / 7052 |
| 0.2 | 11136 | 18 / - / 3745 | 22 / - / nc | 30 / - / nc | 41 / - / nc |
| 0.1 | 77304 | 20 / - / 8123 | 24 / - / - | 42 / - / - | 38 / - / - |
| 0.05 | 644118 | 24 / - / 17090 | 30 / - / - | 42 / - / - | 64 / - / - |

"RT" k = 1

| h | DOFs | β = 1 | β = 1e-3 | β = 1e-6 | α-jump | β-jump |
|---:|---:|---:|---:|---:|---:|---:|
| 0.4 | 290 | 17 / 17 / 169 | 18 / 18 / 373 | 19 / 19 / 623 | 17 / 17 / 169 | 19 / 19 / 623 |
| 0.2 | 1226 | 13 / 13 / 337 | 14 / 14 / 902 | 16 / 16 / 1414 | 23 / 23 / 6084 | 18 / 18 / 5074 |
| 0.1 | 8453 | 14 / 14 / 751 | 15 / 15 / 1915 | 16 / 15 / 3198 | 23 / 16 / nc | 27 / 18 / nc |
| 0.05 | 70072 | 14 / 13 / 1616 | 15 / 14 / 4176 | 16 / 15 / 7055 | 20 / 17 / - | 18 / 17 / - |
| 0.025 | 564395 | 15 / - / 3237 | 16 / - / 8406 | 17 / - / 14624 | 20 / - / - | 20 / - / - |

"RT" k = 2

| h | DOFs | β = 1 | β = 1e-6 | α-jump | β-jump |
|---:|---:|---:|---:|---:|---:|
| 0.4 | 1422 | 13 / 11 / 759 | 15 / 13 / 4735 | 13 / 11 / 759 | 15 / 13 / 4735 |
| 0.2 | 5814 | 13 / 11 / 1598 | 15 / 13 / 10311 | 19 / 12 / nc | 19 / 13 / nc |
| 0.1 | 39141 | 13 / 11 / 3444 | 16 / 13 / nc | 26 / 23 / - | 19 / 13 / - |
| 0.05 | 319560 | 17 / 12 / 7437 | 20 / 14 / - | 31 / 30 / - | 27 / 14 / - |
| 0.025 | 2556456 | 28 / - / - | 31 / - / - | 39 / - / - | 35 / - / - |

With the AMG cycle on the CPU the counts are level at \(k = 1\) for
\(\beta\) from 1 to \(10^{-6}\): 10 to 15 for AMS up to 317,111 DOFs and 13
to 17 for ADS up to 564,395 DOFs (17 to 19 on the coarsest mesh). At
\(k \ge 2\) they rise on the finest meshes, while those with exact solves
stay level as far as they were run: at \(\beta = 1\) from 12 to 19 for AMS
at \(k = 2\) (1,763,012 DOFs), from 17 to 24 at \(k = 3\) (644,118 DOFs) and
from 13 to 28 for ADS at \(k = 2\) (2,556,456 DOFs). At the jumps they rise
more: at \(k = 1\) to 26 (α-jump) and 25 (β-jump) against 18 and 11 with
exact solves, at \(k = 2\) on 1,763,012 DOFs to 35 and 37 (AmgX on the GPU:
28 and 19), and at \(k = 3\) on 644,118 DOFs to 42 and 64 against 23 and 18
with exact solves on the GPU.

For AMS at \(\beta = 1\) these counts are close to those of AmgX on the GPU
(19 against 19 at \(k = 2\) on 1,763,012 DOFs, 24 against 27 at \(k = 3\) on
644,118 DOFs), whose V-cycles of the high-degree `"Lagrange"` matrices cost
iterations as well (above). At the jumps the cycle is not what fails, apart
from the α-jump of ADS at \(k = 2\) (above): the exact solves keep the
counts level, and AmgX's V-cycles on the GPU nearly so. Classical AMG with
PyAMG's classical interpolation leaves near-null modes of auxiliary problems
with jumps almost uncorrected. At the β-jump the auxiliary problem of the
gradient, \(G^\top A G\), is a Poisson problem with the coefficient 1 on the
conductor and \(10^{-6}\) in the air, whose lowest mode is constant on the
conductor and decays in the air. On the mesh of \(h = 0.1\) at \(k = 1\)
(408 nodal DOFs), the V-cycle \(B\) leaves one eigenvalue of
\(B\,G^\top A G\) at \(6 \cdot 10^{-5}\), on this mode, and all others in
\([0.39, 1]\). That holds with the first pass of the splitting alone
(\(5 \cdot 10^{-6}\)), with two l1-Jacobi sweeps (\(7 \cdot 10^{-5}\)) and
with PyAMG's own V-cycle and Gauss–Seidel smoothing (\(8 \cdot 10^{-5}\))
as well. With direct interpolation (`amg_solver(interpolation="direct")`)
the smallest eigenvalue is 0.40, and AMS takes 14 iterations there against
20 (22 against 25 on 317,111 DOFs, 27 against 29 at \(k = 2\) on 216,372
DOFs), but at \(\beta = 1\) ADS at \(k = 2\) takes 33 against 17 on
319,560 DOFs and AMS at \(k = 3\) 79 against 24 on 644,118 DOFs, so
classical interpolation stays the default. Where the cycle
leaves such a mode, the counts are sensitive to rounding: repeated solves
are bitwise identical, as the cycle is a fixed map (the inverse of the
coarsest matrix is computed once, in the setup), but the β-jump at
\(k = 2\) on 216,372 DOFs took 29 iterations with 2 to 16 threads and 39
with one, as the number of threads changes the rounding of the parallel sums
(direct interpolation: 27 with any number of threads; \(\beta = 1\): 16
with any number). Where PyAMG
falls short, `solver="direct"` (exact auxiliary solves, while their
factorizations fit) or a callable that wraps another algebraic multigrid
can be passed.

PyAMG's own default, the first pass of the Ruge–Stüben splitting alone
(`CF="RS"`), lets the counts grow under refinement even at \(\beta = 1\):
10, 11, 13, 18 and 29 at \(k = 1\) from \(h = 0.4\) to 0.025 (55 at the
β-jump on the finest mesh), 62 at \(k = 2\) on 1,763,012 DOFs, 77 at
\(k = 3\) on 644,118 DOFs, 30 for ADS at \(k = 1\) on 564,395 DOFs and 86 at
\(k = 2\) on 2,556,456 DOFs. The second pass, which gives every pair of
strongly connected fine points a common coarse point, is therefore the
default of `amg_solver`; on the finest meshes of degrees 1 to 3 it took 0.7
to 1.2 times as long for setup and solve together and 1.1 to 1.6 times the
memory of the first pass. Smoothed aggregation (PyAMG's
`smoothed_aggregation_solver`, in the same cycle) takes 18, 30 and 55
iterations at \(h = 0.1\), 0.05 and 0.025 (106 at the β-jump) for AMS at
\(k = 1\), and 15 and 24 at \(h = 0.1\) and 0.05 for ADS.

The AMG cycles of `amg_solver` and `amgx_solver` delegate to `torch_sla.amg`
(torch-sla 0.5.0 and later): on the CPU (`backend="pyamg"`), PyAMG builds the
hierarchy and torch-sla runs a symmetric V-cycle with l1-Jacobi smoothing
(default weight \(4/3\), convergent in energy norm for every symmetric
positive definite matrix at every polynomial degree) and a coarsest-level
inverse computed once at setup (with a scaled eigendecomposition
pseudo-inverse for singular coarsest matrices such as pure Neumann
conditions). On the GPU (`backend="amgx"`), `amgx_solver` uses
`torch_sla.multigrid.AMGX_CONFIG` and does not keep hierarchies in
`SOLVER_CACHE`; calling `free()` (or using a `with` block) on `AMS` or `ADS`
releases the auxiliary hierarchies and factorizations immediately. The CPU
and GPU tables above were measured with torch-sla 0.4.2; with torch-sla
0.5.0's default l1-Jacobi weight \(4/3\) (against \(1\) before), CPU
iteration counts on the meshes up to \(h = 0.1\) are equal or 1 to 22
iterations lower.

### Spectrum and residuals

With exact auxiliary solves the spectrum of \(BA\) (`--spectrum`, dense, up
to 6,000 DOFs) lies in \((0, 1]\): the middle step of the symmetric cycle is
then an \(A\)-orthogonal projection, so \(I - BA\) is positive semidefinite
in the \(A\) inner product whatever the (symmetric) smoother, and
\(\lambda_{\max}(BA) \le 1\) holds exactly. The computed largest
eigenvalues exceed 1 by up to 0.005; that excess is round-off, amplified by
the condition number of \(A\) (above \(10^9\) at \(\beta = 10^{-6}\) and at
the jumps; at \(\beta = 1\), with \(\kappa(A) \approx 2 \cdot 10^3\), the
largest eigenvalue is 1 to six digits), and l1-Jacobi smoothing in place of
the Chebyshev smoother leaves it as large (1.00048 against 1.00060 for
`"N1curl"` 2 at \(\beta = 10^{-6}\), \(h = 0.4\)). A smoother that does not
reduce the error would show as an eigenvalue below 0 instead. The condition
number of \(BA\) does not grow:

| \(\kappa(BA)\), exact solves | h | β = 1 | β = 1e-6 | α-jump | β-jump |
|---|---:|---:|---:|---:|---:|
| "N1curl" k = 1 | 0.4, 0.2, 0.1 | 2.0, 2.1, 2.2 | 2.1, 2.1, 2.2 | 2.0, 8.4, 8.3 | 2.1, 2.1, 2.2 |
| "N1curl" k = 2 | 0.4, 0.2 | 1.9, 2.1 | | 1.9, 3.7 | 1.9, 2.1 |
| "RT" k = 1 | 0.4, 0.2 | 4.4, 2.8 | 4.6, 2.8 | 4.4, 6.5 | 4.6, 4.5 |

At the α-jump the smallest eigenvalues form a cluster (0.12 to 0.15 at
\(k = 1\), \(h = 0.1\)), not a few outliers.

The iterations stop on the recursively updated residual. At
\(\beta = 10^{-6}\) and at the jumps the true relative residual
\(\|b - Ax\|_2 / \|b\|_2\) ends at up to \(6 \cdot 10^{-5}\) with AMS and
ADS (\(1.4 \cdot 10^{-4}\) with Jacobi), and the direct solve leaves up to
\(3 \cdot 10^{-6}\) at the α-jump: these matrices are so ill conditioned
(gradients scaled by \(\beta = 10^{-6}\), curls by \(\alpha = 10^6\)) that
the round-off of a product with \(A\) reaches that level. At
\(\beta = 10^{-4}\) the AMS solves end below \(3 \cdot 10^{-7}\), at
\(\beta \ge 10^{-3}\) below \(10^{-8}\).

## Order of the corrections and the smoother

The cycle takes the corrections of the three components \(\Pi_c\) one after
another (hypre's AMS cycle `"013454310"`). Summing them in one step
(`--summed`, hypre's `"01(3+4+5)10"`) saves two of the seven auxiliary
solves of an AMS cycle (six of the fifteen of an ADS cycle, whose inner AMS
cycles sum as well), but a sum of corrections can enlarge the error where
corrections in turn cannot. On the GPU on the finest meshes, iterations in
turn → summed, with AmgX / with exact solves:

| family | k | DOFs | β = 1 | β = 1e-6 | α-jump | β-jump |
|---|---:|---:|---|---|---|---|
| N1curl | 1 | 317,111 | 13 → 16 / 11 → 17 | 15 → 19 / 11 → 16 | 20 → 34 / 18 → 32 | 15 → 19 / 11 → 17 |
| N1curl | 2 | 216,372 | 18 → 23 / 13 → 19 | 18 → 29 / 13 → 19 | 26 → 48 / 19 → 34 | 18 → 29 / 13 → 19 |
| N1curl | 3 | 644,118 | 27 → 33 / 18 → 27 | 27 → 42 / 18 → 27 | 34 → 57 / 23 → 37 | 34 → 49 / 18 → 26 |
| RT | 1 | 564,395 | 14 → 21 / 13 → 29 | 16 → 23 / 15 → 40 | 17 → 31 / 17 → 37 | 14 → 29 / 14 → 53 |
| RT | 2 | 319,560 | 13 → 19 / 12 → 36 | 16 → 23 / 14 → 55 | 31 → 55 / 30 → 62 | 18 → 42 / 14 → 64 |

Summed, AMS takes 1.2 to 1.9 times and ADS 1.4 to 4.6 times as many
iterations, the most with exact solves and at the jumps. The saved solves
do not make up for that: with AmgX the iterations took 0.85 to 1.43 times
as long (at most 15 % less, at smooth coefficients), with exact solves 1.03
to 2.8 times as long.

The smoother, against one and two l1-Jacobi sweeps before and after the
corrections (`--smoother l1_jacobi --sweeps 1`; one sweep is hypre's
default), on the GPU on the finest meshes: iterations with AmgX / with exact
solves and the time of the iterations with AmgX.

| family | k | DOFs | case | Chebyshev, degree 2 | l1-Jacobi, 1 sweep | l1-Jacobi, 2 sweeps |
|---|---:|---:|---|---|---|---|
| N1curl | 1 | 317,111 | β = 1 | 13 / 11, 0.068 s | 23 / 22, 0.125 s | 17 / 16, 0.102 s |
| N1curl | 1 | 317,111 | β-jump | 15 / 11, 0.078 s | 26 / 22, 0.138 s | 20 / 16, 0.116 s |
| N1curl | 2 | 216,372 | β = 1 | 18 / 13, 0.115 s | 26 / 24, 0.175 s | - |
| N1curl | 2 | 216,372 | β-jump | 18 / 13, 0.116 s | 31 / 24, 0.201 s | - |
| RT | 1 | 564,395 | β = 1 | 14 / 13, 0.162 s | 25 / 24, 0.287 s | - |
| RT | 1 | 564,395 | β-jump | 14 / 14, 0.163 s | 27 / 26, 0.311 s | - |

The Chebyshev smoother takes 0.5 to 0.7 times the iterations and the time
of one sweep, and fewer of both than two sweeps, which take as many products
with \(A\).

## Time and memory

At \(\beta = 1\) on the meshes with at least 30,000 DOFs, each cell gives
the iterations, the setup and solve times and the peak memory of a single
solve. Setup is the preconditioner (the maps, the auxiliary matrices and the
multigrid hierarchies) or the factorization; solve is the iteration or the
triangular solves; the peak is the memory of setup and solve above what the
process held once \(A\) and \(b\) were assembled. On the GPU it is the
larger of the memory in use on the device, sampled every 2 ms (which
includes cuDSS and AmgX), and PyTorch's own peak (which the sampling can
miss when it is short). On the CPU it is the growth of the high-water mark
of the resident set size, which misses allocations served from memory the
process already holds (Jacobi on 70,072 DOFs).

| family | k | h | DOFs | device | aux | aux-exact | jacobi | direct |
|---|---:|---:|---:|---|---|---|---|---|
| N1curl | 1 | 0.05 | 38114 | CPU | 13: 1.02 + 0.29 s, 72 MiB | 12: 1.11 + 0.32 s, 84 MiB | 953: 0.05 + 0.57 s, 23 MiB | 21.75 + 0.07 s, 786 MiB |
| N1curl | 1 | 0.05 | 38114 | GPU | 13: 0.30 + 0.04 s, 488 MiB | 12: 0.58 + 0.09 s, 168 MiB | 953: 0.03 + 0.13 s, 36 MiB | 0.61 + 0.01 s, 190 MiB |
| N1curl | 1 | 0.025 | 317111 | CPU | 13: 6.59 + 1.53 s, 619 MiB | 11: 90.39 + 11.40 s, 3576 MiB | 1859: 0.29 + 11.25 s, 309 MiB | t/o |
| N1curl | 1 | 0.025 | 317111 | GPU | 13: 0.36 + 0.07 s, 1122 MiB | 11: 1.97 + 0.19 s, 1200 MiB | 1858: 0.02 + 0.37 s, 314 MiB | 3.97 + 0.03 s, 2152 MiB |
| N1curl | 2 | 0.05 | 216372 | CPU | 16: 14.29 + 4.37 s, 785 MiB | 13: 120.90 + 15.40 s, 4657 MiB | 6372: 0.52 + 54.01 s, 540 MiB | 1274.07 + 1.22 s, 16895 MiB |
| N1curl | 2 | 0.05 | 216372 | GPU | 18: 0.51 + 0.12 s, 1524 MiB | 13: 2.60 + 0.24 s, 1656 MiB | 6436: 0.03 + 1.58 s, 540 MiB | 1.80 + 0.02 s, 1412 MiB |
| N1curl | 2 | 0.025 | 1763012 | CPU | 19: 114.30 + 84.60 s, 9829 MiB | - | 12980: 4.36 + 1029.51 s, 4556 MiB | - |
| N1curl | 2 | 0.025 | 1763012 | GPU | 19: 2.75 + 0.58 s, 9456 MiB | - | 12976: 0.10 + 19.29 s, 5130 MiB | oom |
| N1curl | 3 | 0.1 | 77304 | CPU | 20: 8.65 + 2.38 s, 712 MiB | - | 8123: 0.34 + 31.34 s, 311 MiB | 81.59 + 0.34 s, 2389 MiB |
| N1curl | 3 | 0.1 | 77304 | GPU | 25: 0.51 + 0.14 s, 2288 MiB | 17: 1.24 + 0.17 s, 2288 MiB | 8125: 0.04 + 1.63 s, 355 MiB | 0.64 + 0.01 s, 446 MiB |
| N1curl | 3 | 0.05 | 644118 | CPU | 24: 73.55 + 31.49 s, 5904 MiB | - | 17090: 2.96 + 796.28 s, 3173 MiB | - |
| N1curl | 3 | 0.05 | 644118 | GPU | 27: 3.02 + 0.64 s, 6002 MiB | 18: 9.54 + 1.01 s, 6540 MiB | 17090: 0.07 + 16.76 s, 3174 MiB | 4.94 + 0.04 s, 7294 MiB |
| N1curl | 4 | 0.1 | 173636 | GPU | 42: 2.08 + 0.59 s, 3228 MiB | 22: 3.05 + 0.43 s, 3228 MiB | 15318: 0.04 + 7.25 s, 1375 MiB | 0.82 + 0.02 s, 1302 MiB |
| RT | 1 | 0.05 | 70072 | CPU | 14: 2.78 + 0.59 s, 121 MiB | 13: 2.19 + 0.78 s, 302 MiB | 1616: 0.03 + 1.73 s, 0 MiB | 19.40 + 0.08 s, 929 MiB |
| RT | 1 | 0.05 | 70072 | GPU | 14: 0.42 + 0.09 s, 654 MiB | 13: 1.05 + 0.21 s, 308 MiB | 1594: 0.03 + 0.22 s, 29 MiB | 0.66 + 0.01 s, 154 MiB |
| RT | 1 | 0.025 | 564395 | CPU | 15: 13.28 + 3.98 s, 1420 MiB | - | 3237: 0.38 + 18.76 s, 208 MiB | t/o |
| RT | 1 | 0.025 | 564395 | GPU | 14: 0.73 + 0.16 s, 2084 MiB | 13: 3.06 + 0.45 s, 2516 MiB | 3236: 0.02 + 0.58 s, 240 MiB | 4.24 + 0.02 s, 1354 MiB |
| RT | 2 | 0.1 | 39141 | CPU | 13: 2.66 + 0.54 s, 181 MiB | 11: 3.07 + 0.72 s, 382 MiB | 3444: 0.07 + 2.25 s, 39 MiB | 3.82 + 0.03 s, 230 MiB |
| RT | 2 | 0.1 | 39141 | GPU | 12: 0.58 + 0.09 s, 704 MiB | 11: 1.01 + 0.16 s, 388 MiB | 3489: 0.03 + 0.43 s, 52 MiB | 0.43 + 0.01 s, 108 MiB |
| RT | 2 | 0.05 | 319560 | CPU | 17: 18.23 + 6.94 s, 1974 MiB | 12: 185.78 + 30.87 s, 7913 MiB | 7437: 0.58 + 42.33 s, 435 MiB | 607.70 + 0.71 s, 7495 MiB |
| RT | 2 | 0.05 | 319560 | GPU | 13: 0.86 + 0.19 s, 3088 MiB | 12: 3.96 + 0.47 s, 3122 MiB | 7522: 0.04 + 1.66 s, 434 MiB | 1.09 + 0.02 s, 790 MiB |
| RT | 2 | 0.025 | 2556456 | CPU | 28: 176.01 + 112.24 s, 19029 MiB | - | - | t/o |
| RT | 2 | 0.025 | 2556456 | GPU | oom | - | - | 12.34 + 0.05 s, 11834 MiB |

**GPU against the direct solve.** cuDSS factors every matrix that fits in
0.4 to 12 s. On the finest mesh where both run, one solve takes:

| family | k | DOFs | AMS or ADS | cuDSS |
|---|---:|---:|---|---|
| N1curl | 1 | 317,111 | 0.43 s, 1.1 GiB | 4.0 s, 2.1 GiB |
| N1curl | 2 | 216,372 | 0.63 s, 1.5 GiB | 1.8 s, 1.4 GiB |
| N1curl | 3 | 644,118 | 3.7 s, 5.9 GiB | 5.0 s, 7.1 GiB |
| N1curl | 4 | 173,636 | 2.7 s, 3.2 GiB | 0.84 s, 1.3 GiB |
| RT | 1 | 564,395 | 0.89 s, 2.0 GiB | 4.3 s, 1.3 GiB |
| RT | 2 | 319,560 | 1.05 s, 3.0 GiB | 1.1 s, 0.8 GiB |

AMS and ADS are faster at \(k = 1\) and for `"N1curl"` 2 and 3, about as
fast for `"RT"` 2, and slower at \(k = 4\). Once factored, every
further right-hand side costs cuDSS only its triangular solves (0.01 to
0.05 s), so with many right-hand sides the direct solve wins wherever it
fits in memory.

The factorization stops fitting first for `"N1curl"` 2. At 1,763,012 DOFs
cuDSS cannot allocate its factors on the 24 GB card, while AMS solves the
system in 3.3 s within 9.2 GiB (Jacobi takes 19.4 s and 12,976 iterations).
For `"RT"` 2 the limit runs the other way. At 2,556,456 DOFs cuDSS still
factors the matrix (12.4 s, 11.6 GiB), but the setup of ADS runs out of
memory: besides its own auxiliary problems it sets up AMS for
\(C^\top A C\), a matrix of the size of the `"N1curl"` 2 matrix of the mesh
(1,763,012 rows), for which AMS alone takes 9.2 GiB. On the CPU, ADS solves
this system in 288 s within 18.6 GiB, where SuperLU does not finish in 1,800
s.

At \(k \ge 2\) on the larger meshes, most of the setup of AMS is the
Galerkin products of the auxiliary matrices: in the torch-sla 0.4.2
measurements above, 1.8 of 2.8 s at 1,763,012 DOFs (\(k = 2\)) and 2.3 of
3.0 s at 644,118 DOFs (\(k = 3\)). TensorMesh now delegates these products
to `torch_sla.galerkin_product`, which on a GPU coalesces operands once,
takes rows of \(P^\top\) in blocks of a bounded number of intermediate
products (cuSPARSE holds them all at once), and splits any block that runs
out of memory or cuSPARSE resources (GPU timings with
`torch_sla.galerkin_product` have not yet been re-measured). AmgX sets up
its four hierarchies in 0.1 to 0.4 s. With exact auxiliary solves, the
factorizations of the auxiliary problems take most of the setup instead.
PyTorch hands its cached blocks back before AmgX and cuDSS allocate their
own memory.

**CPU against the direct solve.** SciPy's SuperLU (torch-sla's
factorization on the CPU) takes 21.8 s and 786 MiB for `"N1curl"` 1 at
38,114 DOFs, where AMS takes 1.3 s, and does not finish in 1,800 s at
317,111 DOFs, where AMS takes 8.1 s and 619 MiB. For `"N1curl"` 2 at
216,372 DOFs it takes 1,275 s and 16.5 GiB against 18.7 s and 0.8 GiB, and
for `"RT"` 2 at 319,560 DOFs 608 s and 7.3 GiB against 25.2 s and 1.9 GiB.
Only on the smallest of these meshes, for `"RT"` 2 at 39,141 DOFs, is it as
fast as ADS. AMS and ADS also solve on the CPU what does not fit on the GPU:
`"N1curl"` 2 at 1,763,012 DOFs in 199 s within 9.6 GiB, and `"RT"` 2 at
2,556,456 DOFs in 288 s within 18.6 GiB. Most of their setup is PyAMG's hierarchies and the Galerkin products, which
the CPU takes whole (`torch_sla.galerkin_product` is 1.2 to 1.7× faster on
the CPU than the previous implementation up to \(h = 0.1\); the 0.4.2 CPU
tables above reflect the previous blocked-on-GPU / whole-on-CPU product).
With exact auxiliary solves SuperLU's factorizations of the auxiliary
problems take most of the setup (87 of 90 s at 317,111 DOFs for
`"N1curl"` 1 in the 0.4.2 runs).

**Against Jacobi.** At \(k = 1\) and \(\beta = 1\), one solve with Jacobi
takes about as long as one with AMS or ADS, setup included (GPU: 0.39
against 0.43 s at 317,111 DOFs, 0.59 against 0.89 s for `"RT"` at 564,395
DOFs; CPU: 11.5 against 8.1 s and 19.1 against 17.3 s): its iterations are
cheap, and the setup is most of the time of AMS and ADS. At
\(\beta = 10^{-6}\) on the same meshes Jacobi takes 2.7 to 5.4 times as long
(1.29 against 0.42 s on the GPU and 39.4 against 8.2 s on the CPU for
`"N1curl"` 1). At \(k \ge 2\) it takes 1.6 to 7.6 times as long already at
\(\beta = 1\) on the finest meshes where both ran (19.4 against 3.3 s on the
GPU for `"N1curl"` 2 at 1,763,012 DOFs) and is faster only on the smallest,
for `"RT"` 2 at 39,141 DOFs. At the jumps it does not converge on the finer
meshes. A further right-hand side costs AMS only its iterations (0.07 s
against 0.37 s for Jacobi at 317,111 DOFs on the GPU).

## What is differentiable

`AMS.solve` and `ADS.solve` delegate to `torch_sla.solve(...,
backend="pytorch", method="cg", preconditioner=self)` and are differentiable
(including second derivatives via `create_graph=True`) with respect to the
right-hand side and the values of the matrix given to the constructor: the
backward pass solves \(A \lambda = \partial L / \partial x\) with the same
preconditioned conjugate gradients (\(A\) is symmetric) and returns
\(\partial L / \partial b = \lambda\) and \(\partial L / \partial a_{ij} =
-\lambda_i x_j\) on the pattern of \(A\), so gradients reach everything the
values depend on through the assembly (the coefficients \(\alpha\) and
\(\beta\), the mesh points). The adjoint solve runs for \(\partial L /
\partial x\) scaled to norm 1, to the relative tolerance `rtol` of the
forward solve (`atol` only where `rtol` is 0, passed via `adjoint_rtol`),
and scales \(\lambda\) back, so the gradients do not depend on the scale of
the loss: an absolute tolerance would stop the iteration before its first
step, and return zero gradients, once \(\|\partial L / \partial x\|_2 \le\)
`atol`. They are as accurate as the two solves. An adjoint solve that does
not converge in `maxiter` iterations warns, as the forward solve does, and
the report of `return_info=True` gains `adjoint_iterations`,
`adjoint_converged` and `adjoint_breakdown` after the backward pass.
Not differentiable: the preconditioner, a fixed linear map built without a
graph (it changes how fast the iteration converges, not the solution), and
the iteration counts. After an in-place change of the values (an optimizer
step) `solve` uses the new values with the old preconditioner; build a new
one when the values have changed much.

## Degrees above one

The gradient and the interpolation come from the nodal spaces of the same
degree \(k\) as the edge or face space: `"Lagrange"` \(k\) for \(G\) (its
range is the kernel of the curl in `"N1curl"` \(k\) up to the harmonic
fields of a domain with holes, which the point smoother cannot reduce when
\(\beta\) is small) and vector `"Lagrange"` \(k\) for \(\Pi\), as in MFEM's
high-order AMS, so that the auxiliary spaces carry every smooth field of the
degree and the point smoother only has to reduce what varies on the scale of
a cell. With exact auxiliary solves the counts stay level under refinement
and in \(\beta\) at every degree; with V-cycles of AMG they rise slowly at
\(k \ge 2\) (tables above). At a fixed mesh they grow with \(k\): the point
smoother does not resolve the oscillations inside a cell of high degree, and
the auxiliary problems themselves (scalar `"Lagrange"` \(k\)) are harder for
algebraic multigrid. Removing the dependence on \(k\) would need a smoother
on patches (vertex stars) or a first step to degree 1 inside the cell
(\(p\)-multigrid), which this implementation does not have.

## Not covered: \(\beta = 0\) and the time-harmonic Maxwell equations

* **\(\beta = 0\)** (magnetostatics: the curl-curl operator alone). \(A\)
  is then singular, with the gradients \(G\) (and, on a domain that is not
  simply connected, the harmonic fields) as its kernel. Conjugate gradients
  converge for a consistent right-hand side (\(G^\top b = 0\), a
  divergence-free source) with a preconditioner that is positive definite
  on the range, but the auxiliary matrix \(G^\top A G\) vanishes, so the
  gradient correction must be left out (`AMS(..., gradient=False)` does
  that, as inside ADS), and round-off lets the iterates drift in the kernel.
  With the gradient correction, `AMS` raises `ValueError` when a diagonal
  entry of \(G^\top A G\) comes out zero or negative, which the round-off of
  a vanishing product mostly gives, and warns when its diagonal is no larger
  than that round-off (it can come out positive on structured meshes,
  depending on how the machine rounds the assembly); `ADS` does the same for
  \(C^\top A C\), where \(\beta = 0\) makes the inner AMS matrix vanish (for
  `"RT"` 1 on a 3 × 3 × 3 box, 111 of its 117 diagonal entries come out
  exactly zero on x86-64 and all of them positive on Apple silicon).
  It would need a projection of \(b\) and of the result onto the complement
  of the gradients (a Poisson solve with \(G\)) or a gauge (a mixed form with
  a Lagrange multiplier, solved by MINRES with AMS and a Poisson
  preconditioner in a block-diagonal preconditioner), the harmonic fields
  removed explicitly on domains with holes, and tests of the consistent
  singular systems. Where \(\beta\) vanishes only in part of the domain
  (air with zero conductivity), hypre's AMS also needs the nodes of that part
  (`HYPRE_AMSSetInteriorNodes`).
* **Time-harmonic Maxwell** (\(\beta = -\omega^2 \varepsilon < 0\), complex
  with losses, ports or absorbing layers). \(A\) is indefinite (or complex
  symmetric), so conjugate gradients do not apply and the auxiliary-space
  theory, which needs a coercive form, does not cover it. It would need a
  Krylov method for indefinite or complex symmetric systems (MINRES, GMRES,
  COCG; `solve` runs conjugate gradients only), complex arithmetic in the
  smoother and the auxiliary solvers, and a preconditioner that copes with
  the indefiniteness: AMS of the coercive operator with \(|\beta|\) (or with
  a complex shift) works while the wave number is small against the domain
  and the mesh, with counts that grow with the frequency; beyond that it
  takes domain decomposition (optimized Schwarz, sweeping) or other
  shifted preconditioners.
