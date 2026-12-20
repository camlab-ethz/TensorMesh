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
