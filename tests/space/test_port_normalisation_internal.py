"""White-box tests of the normalisation of ``WavePort`` by the discrete mode it launches (unit 8.0).

* The face solve: the entries of ``T_FF`` that the port assembles from the
  traces of the closure DOFs of its facets equal the port operator on the
  free DOFs; ``norm`` is the dense ``c_Fᵀ T_FF⁻¹ c_F``, ``profile_norm`` is
  ``∮ |n × e|²``, and the read-out vector is ``c`` on the free DOFs only.
* ``_FaceGram`` (the autograd function of the solve) against finite
  differences, with duplicate COO entries, for one profile and for the Gram
  matrix of several; no double backward; precision and device of its
  results. ``_spd_factor`` rejects indefinite and singular matrices (also
  the rank-1 ones of half precision), equilibrates (a diagonal scaling does
  not count against a matrix), and names the reason of a rejection.
* The gradient of ``norm`` and of ``amplitude`` with respect to the points
  (finite differences), on ports with a Dirichlet rim at degrees 1 and 2, and
  that the ``T_FF`` term of it matters.
* The inference of the Dirichlet rim: a PEC guide, a half guide with a
  magnetic wall, a profile that does not vanish on the rim, a normal part
  added to a profile with free rim edges, a float32 profile on a rotated
  float64 port (which ``ε`` of float64 alone would get wrong), the
  threshold ``sqrt(ε) · max|n × e|``, tensor profiles, the rim points on
  curved edges, the number of profile calls.
* The set is frozen at construction; ``update_points`` keeps all three
  quantities when it fails.
* The ``dirichlet`` argument: every accepted form and the errors, in the
  order of the checks; no free DOF; a face matrix that is not positive
  definite, also the singular but consistent one of a facet rule of too low
  an order (order 1 at degree 2), which an unchecked factorisation turns into
  a plausible norm, in double and single precision; a vanishing projection;
  a facet rule with a negative weight, refused.
* Several fields, 2-D ports, a graded 2-D port and stretched 3-D ports (the
  equilibration, the float64 face matrix), an extremely stretched one (the
  message names both causes), ports in single and half precision,
  inference mode, CUDA.
* The energy identity and the reciprocity of the docstring's S-parameter
  formula for two ports of different meshes, norms and coefficients.
"""
import itertools
import math

import meshio
import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

from tensormesh import Mesh
from tensormesh.space import (FunctionSpace, SpaceAssembler, SpaceField, TimeHarmonicMaxwell, WavePort,
                              rectangular_te, tangential)
from tensormesh.space import ports as ports_module

from . import _reference as R

DT = torch.float64
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
A, B = 2.0, 1.0                                  # broad and narrow side of the guides (an integer ratio)


# ---------------------------------------------------------------------------------------------------- #
# meshes and helpers
# ---------------------------------------------------------------------------------------------------- #
def box(nx, ny, nz, a=A, b=B, magnetic=False, rotation=None):
    """Kuhn tetrahedra of [0, a] x [0, b] x [0, nz a / nx] with the side sets port1 (z = 0), port2 (the far end)
    and pec (the four walls; with ``magnetic`` the wall x = a is the side set magnetic instead); the points are
    rotated by ``rotation`` (3 x 3) if given."""
    shape = (nx + 1, ny + 1, nz + 1)
    lengths = (a, b, nz * a / nx)
    axes = [np.linspace(0.0, length, s) for length, s in zip(lengths, shape)]
    grid = np.stack(np.meshgrid(*(np.arange(s) for s in shape), indexing="ij"), -1).reshape(-1, 3)
    points = np.stack([axes[d][grid[:, d]] for d in range(3)], 1)
    base = np.stack(np.meshgrid(*(np.arange(s - 1) for s in shape), indexing="ij"), -1).reshape(-1, 3)
    cells = []
    for order in itertools.permutations(range(3)):
        corner = base.copy()
        ids = [np.ravel_multi_index(corner.T, shape)]
        for axis in order:
            corner[:, axis] += 1
            ids.append(np.ravel_multi_index(corner.T, shape))
        cells.append(np.stack(ids, 1))
    cells = np.stack(cells, 1).reshape(-1, 4)
    top = np.array(shape) - 1
    sides = {"port1": [], "port2": [], "pec": [], "magnetic": []}
    for m in range(4):
        v = grid[cells[:, [q for q in range(4) if q != m]]]
        low, high = (v == 0).all(1), (v == top).all(1)
        chosen = {"port1": low[:, 2], "port2": high[:, 2],
                  "pec": low[:, 0] | low[:, 1] | high[:, 1] | (high[:, 0] & (not magnetic)),
                  "magnetic": high[:, 0] & magnetic}
        for name, sel in chosen.items():
            c = np.nonzero(sel)[0]
            sides[name].append(np.stack([c, np.full_like(c, m)], 1))
    if rotation is not None:
        points = points @ np.asarray(rotation, dtype=float).T
    mesh = Mesh(meshio.Mesh(points=points, cells=[("tetra", cells)]))
    for name, pairs in sides.items():
        pairs = np.concatenate(pairs)
        if len(pairs):
            mesh.register_side_set(name, {"tetra": torch.from_numpy(pairs)})
    return mesh


def te(m=1, n=0, a=A, b=B, rotation=None):
    Q = np.eye(3) if rotation is None else np.asarray(rotation, dtype=float)
    return rectangular_te(m, n, corner=(0.0, 0.0, 0.0), u=tuple(Q @ (a, 0.0, 0.0)), v=tuple(Q @ (0.0, b, 0.0)))[0]


def setup(degree=1, nx=2, ny=1, nz=1, **kwargs):
    mesh = box(nx, ny, nz, **kwargs)
    V = FunctionSpace(mesh, "N1curl", degree)
    return mesh, V, TimeHarmonicMaxwell.from_spaces({"E": V})


def dense(M):
    n = M.shape[0]
    out = torch.zeros(n, n, dtype=M.values.dtype)
    out.index_put_((M.row_indices.cpu(), M.col_indices.cpu()), M.values.detach().cpu(), accumulate=True)
    return out


def projection_norm(port, free):
    """``c_Fᵀ T_FF⁻¹ c_F`` from the dense port operator and the dense solve, ``free`` a bool mask [N]."""
    T = dense(port.operator())
    c = port.vector.detach().cpu().to(DT)
    free = free.cpu()
    return float(c[free] @ torch.linalg.solve(T[free][:, free].to(DT), c[free]))


def closure(vol, facets, field="E"):
    """The DOFs on the closure of ``facets`` (bool [N]) by the library's own boundary_mask."""
    return vol.layout.boundary_mask(field, selector=torch.as_tensor(facets).cpu()).cpu()


def as_double(value):
    """A tensor as it is (detached, on the CPU), a Python number in double precision (not torch's default float32)."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    return torch.tensor(value, dtype=torch.complex128 if isinstance(value, complex) else DT)


def close(a, b, rtol, what=""):
    a, b = as_double(a), as_double(b)
    err = float((a - b).abs().max()) if a.numel() else 0.0
    scale = max(float(b.abs().max()) if b.numel() else 0.0, 1e-300)
    assert err <= rtol * scale, f"{what}: {err:.3e} > {rtol:.1e} x {scale:.3e}"


# ---------------------------------------------------------------------------------------------------- #
# the face solve
# ---------------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("case", ["3d-1", "3d-2", "3d-3", "2d-2", "multi-1"])
def test_face_matrix_is_the_operator_on_the_free_dofs(case):
    kind, degree = case.split("-")
    degree = int(degree)
    if kind == "2d":
        mesh, Q, b0 = R.box_grid(2, (4, 3), (1.0, 0.7), seed=801)
        facets, _, _ = R.guide_facets(mesh, 1.0, axis=0, frame=(Q, b0))
        V = FunctionSpace(mesh, "N1curl", degree)
        vol = TimeHarmonicMaxwell.from_spaces({"E": V})
        port = WavePort(vol, facets, lambda x: torch.sin(3 * x) + 0.5)
        field = "E"
    elif kind == "multi":
        mesh = box(2, 1, 1)
        P1, VE = FunctionSpace(mesh, "Lagrange", 1), FunctionSpace(mesh, "N1curl", degree)

        class Two(SpaceAssembler):
            fields = [SpaceField(trial="p", test="q"), SpaceField(trial="E", test="F")]

        vol = Two.from_spaces({"p": P1, "E": VE})
        port = WavePort(vol, "port1", te(), field="E")
        facets, field = mesh.entities.side_set_facets("port1"), "E"
    else:
        mesh, V, vol = setup(degree)
        port = WavePort(vol, "port1", te())
        facets, field = mesh.entities.side_set_facets("port1"), "E"
    profile, w, nrm = port._profile_stage()[:3]
    values, c_free = port._face_quantities(profile, w, nrm)
    assert values.dtype == DT and c_free.dtype == DT
    values = values.detach().cpu().numpy()
    n_free = int(port._free_ids.numel())
    T_FF = sp.csc_matrix((values, (port._rows.numpy(), port._cols.numpy())), shape=(n_free, n_free)).toarray()
    free = port._free_ids.cpu()
    reference = dense(port.operator())[free][:, free]
    close(torch.from_numpy(T_FF), reference, 1e-13, "T_FF from the closure traces vs operator() on F")
    assert float(reference.abs().max()) > 1e-3
    close(c_free, port.vector.detach().cpu()[free], 1e-13, "c_F from the closure traces vs vector on F")
    assert float(c_free.abs().max()) > 1e-3
    on_port = closure(vol, facets, field)
    assert torch.equal((port._free_mask | port._dirichlet).cpu(), on_port), "P is the closure of the facets"
    assert not bool((port._free_mask & port._dirichlet).any())
    # nothing of the operator lies outside P: the closure DOFs are all the DOFs with a trace
    T = dense(port.operator())
    assert float(T[~on_port].abs().max()) <= 1e-13 * float(T.abs().max())


@pytest.mark.parametrize("degree", [1, 2])
def test_norm_profile_norm_and_read_out(degree):
    mesh, V, vol = setup(degree, nx=4, ny=2)
    mode = te()
    port = WavePort(vol, "port1", mode)
    on_port = closure(vol, mesh.entities.side_set_facets("port1"))
    dirichlet = vol.layout.boundary_mask("E", selector="pec").cpu() & on_port
    assert torch.equal(port.dirichlet.cpu(), dirichlet) and int(dirichlet.sum()) > 0
    free = on_port & ~dirichlet
    close(port.norm, projection_norm(port, free), 1e-12, "norm = c_F T_FF^-1 c_F")
    tangent = tangential(port.normal, mode(port.x))
    close(port.profile_norm, (port.FxW * (tangent * tangent).sum(-1)).sum(), 1e-13, "profile_norm")
    assert 0 < float(port.norm) < float(port.profile_norm)
    # the read-out: c on F only, whatever E is at the Dirichlet DOFs and outside the port
    gen = torch.Generator().manual_seed(11)
    E = torch.randn(V.n_dofs, generator=gen, dtype=DT) + 1j * torch.randn(V.n_dofs, generator=gen, dtype=DT)
    c = port.vector.detach()
    close(port.amplitude(E), (E[free] @ c[free].to(E.dtype)) / port.norm, 1e-13, "amplitude = E_F . c_F / m_P")
    on_d, on_f = complex(E[dirichlet] @ c[dirichlet].to(E.dtype)), complex(E[free] @ c[free].to(E.dtype))
    assert abs(on_d) > 1e-3 * abs(on_f), "control: c does not vanish at the Dirichlet DOFs, so the mask matters"
    assert torch.equal(port._readout == 0, ~free | (c == 0))
    # vector is c itself (the source), also at the Dirichlet DOFs
    assert float(c[dirichlet].abs().max()) > 0


def spd_coo(n, seed, duplicates=True):
    """A random symmetric positive definite matrix as COO (rows, cols, values) with every entry split in two."""
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((n, n))
    M = M @ M.T + n * np.eye(n)
    r, c = np.nonzero(np.ones((n, n)))
    v = M[r, c]
    if duplicates:
        s = rng.uniform(0.2, 0.8, size=v.shape)
        r, c, v = np.concatenate([r, r]), np.concatenate([c, c]), np.concatenate([v * s, v * (1 - s)])
    return M, torch.from_numpy(r.astype(np.int64)), torch.from_numpy(c.astype(np.int64)), torch.from_numpy(v)


def test_face_gram_against_finite_differences():
    M, rows, cols, v = spd_coo(9, seed=3)
    gen = torch.Generator().manual_seed(4)
    v = v.clone().requires_grad_(True)
    b = torch.randn(9, generator=gen, dtype=DT, requires_grad=True)
    C = torch.randn(9, 3, generator=gen, dtype=DT, requires_grad=True)

    def gram(values, rhs):
        return ports_module._FaceGram.apply(values, rhs, rows, cols)
    assert torch.autograd.gradcheck(gram, (v, b), eps=1e-6, atol=1e-8, rtol=1e-6)
    assert torch.autograd.gradcheck(gram, (v, C), eps=1e-6, atol=1e-8, rtol=1e-6)
    m = gram(v, b)
    assert m.dim() == 0 and m.dtype == DT
    close(m, b.detach() @ torch.linalg.solve(torch.from_numpy(M), b.detach()), 1e-13, "c^T T^-1 c")
    G = gram(v, C)
    assert tuple(G.shape) == (3, 3)
    close(G, C.detach().T @ torch.linalg.solve(torch.from_numpy(M), C.detach()), 1e-13, "C^T T^-1 C")
    with pytest.raises(RuntimeError, match="differentiable once"):
        g, = torch.autograd.grad(gram(v, b), b, create_graph=True)
    # float32 in, float32 out (the solve in float64 on the CPU); gradients in the dtypes of the inputs
    v32, b32 = v.detach().float().requires_grad_(True), b.detach().float().requires_grad_(True)
    m32 = gram(v32, b32)
    m32.backward()
    assert m32.dtype == torch.float32 and v32.grad.dtype == torch.float32 and b32.grad.dtype == torch.float32
    close(m32.double(), m.detach(), 1e-5, "float32")
    with torch.inference_mode():
        assert float(gram(v.detach(), b.detach())) == float(m)


def test_spd_factor_rejects_what_is_not_positive_definite():
    factor = ports_module._spd_factor
    M, rows, cols, v = spd_coo(12, seed=5)
    lu = factor(v.numpy(), rows.numpy(), cols.numpy(), 12, 1e-12)
    x = np.arange(12.0)
    close(torch.from_numpy(lu.solve(M @ x)), torch.from_numpy(x), 1e-12, "solve")
    n = 30
    lap = sp.diags([-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1]).tocoo()
    shifted = (lap - 0.5 * sp.eye(n)).tocoo()                                          # indefinite
    neumann = sp.diags([-np.ones(n - 1), np.r_[1, 2 * np.ones(n - 2), 1], -np.ones(n - 1)], [-1, 0, 1]).tocoo()
    zero_row = sp.diags(np.r_[np.ones(n - 1), 0.0]).tocoo()
    for what, A in (("indefinite", shifted), ("singular", neumann), ("a zero pivot", zero_row),
                    ("negative definite", (-lap).tocoo())):
        with pytest.raises(ports_module._NotPositiveDefinite):
            factor(A.data, A.row, A.col, n, n * np.finfo(float).eps)
    asym = lap.copy()
    asym.data = asym.data * (1 + 1e-16 * np.random.default_rng(1).standard_normal(asym.data.shape))
    factor(asym.data, asym.row, asym.col, n, n * np.finfo(float).eps)     # round-off asymmetry is fine


@pytest.mark.parametrize("degree", [1, 2])
def test_norm_gradient_with_respect_to_the_points(degree, monkeypatch):
    mesh, V, vol = setup(degree, nx=2, ny=1, nz=1)
    port = WavePort(vol, "port1", te())
    assert int(port.dirichlet.sum()) > 0, "control: a Dirichlet rim, so F is a proper subset of P"
    gen = torch.Generator().manual_seed(21 + degree)
    p0 = mesh.points.detach().clone().to(DT)
    d = 0.05 * torch.randn(p0.shape, generator=gen, dtype=DT)
    w = torch.randn(V.n_dofs, generator=gen, dtype=DT)
    p = p0.clone().requires_grad_(True)
    port.update_points(p)
    gn, = torch.autograd.grad(port.norm, p, retain_graph=True)
    ga, = torch.autograd.grad(port.amplitude(w), p)
    h = 1e-6

    def at(q):
        port.update_points(q)
        return float(port.norm), float(port.amplitude(w))
    (n1, a1), (n2, a2) = at(p0 + h * d), at(p0 - h * d)
    fd_n, fd_a = (n1 - n2) / (2 * h), (a1 - a2) / (2 * h)
    print(f"[measure] degree {degree}: d norm {float((gn * d).sum())!r} vs {fd_n!r}, d amplitude "
          f"{float((ga * d).sum())!r} vs {fd_a!r}")
    assert abs(fd_n) > 1e-3 and abs(fd_a) > 1e-3
    assert abs(float((gn * d).sum()) - fd_n) <= 1e-6 * abs(fd_n)
    assert abs(float((ga * d).sum()) - fd_a) <= 1e-6 * abs(fd_a)
    # the term -u_F^T dT_FF u_F matters: without it the gradient of the norm is off
    face_quantities = WavePort._face_quantities

    def frozen(self, *args):
        values, c_free = face_quantities(self, *args)
        return values.detach(), c_free
    monkeypatch.setattr(WavePort, "_face_quantities", frozen)
    q = p0.clone().requires_grad_(True)
    port.update_points(q)
    gd, = torch.autograd.grad(port.norm, q)
    assert abs(float((gd * d).sum()) - fd_n) > 1e-3 * abs(fd_n), "control: T_FF depends on the points"


# ---------------------------------------------------------------------------------------------------- #
# the rim
# ---------------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("degree", [1, 2])
def test_inference_on_a_pec_guide(degree):
    mesh, V, vol = setup(degree, nx=4, ny=2)
    mode = te()
    port = WavePort(vol, "port1", mode)
    on_port = closure(vol, mesh.entities.side_set_facets("port1"))
    expected = vol.layout.boundary_mask("E", selector="pec").cpu() & on_port
    assert torch.equal(port.dirichlet.cpu(), expected)
    for given in ("pec", ("pec",), ["pec", "port2"], vol.layout.boundary_mask("E", selector="pec")):
        other = WavePort(vol, "port1", mode, dirichlet=given)
        assert torch.equal(other.dirichlet, port.dirichlet), given
        assert float(other.norm) == float(port.norm)
    full = WavePort(vol, "port1", mode, dirichlet=False)
    assert not bool(full.dirichlet.any())
    close(full.norm, projection_norm(full, closure(vol, mesh.entities.side_set_facets("port1"))), 1e-12, "m_full")
    assert float(full.norm) > float(port.norm)
    x, _, _ = port._rim_geometry(port._rim_edges())
    assert x.shape[1] == 2 * degree + 2, "2k + 2 Gauss points per rim edge"


@pytest.mark.parametrize("degree", [1, 2])
def test_inference_on_a_half_guide(degree):
    """x in [0, A] of a guide of width 2 A: PEC on x = 0, y = 0, y = B, a magnetic (natural) wall at x = A, where
    the profile of TE10 of the full guide is largest and tangential to the wall."""
    mesh, V, vol = setup(degree, nx=4, ny=2, magnetic=True)
    mode = te(a=2 * A)
    port = WavePort(vol, "port1", mode)
    P = closure(vol, mesh.entities.side_set_facets("port1"))
    true = vol.layout.boundary_mask("E", selector="pec").cpu() & P
    assert torch.equal(port.dirichlet.cpu(), true)
    explicit = WavePort(vol, "port1", mode, dirichlet="pec")
    assert float(explicit.norm) == float(port.norm)
    close(port.norm, projection_norm(port, P & ~true), 1e-12, "m_P of the half guide")
    allrim = WavePort(vol, "port1", mode, dirichlet=["pec", "magnetic"])
    error = (float(allrim.norm) - float(port.norm)) / float(port.profile_norm)
    print(f"[measure] half guide, degree {degree}: (m_allrim - m_P) / m = {error:.3e}")
    assert error < -1e-3, "control: constraining the magnetic wall is an O(h) error"


def test_a_profile_that_does_not_vanish_on_the_rim():
    mesh, V, vol = setup(1, nx=4, ny=2)

    def oblique(x):
        return torch.stack([torch.ones_like(x[..., 0]), 0.5 * torch.ones_like(x[..., 0]),
                            torch.zeros_like(x[..., 0])], -1)
    port = WavePort(vol, "port1", oblique)
    assert not bool(port.dirichlet.any())
    assert float(port.norm) == float(WavePort(vol, "port1", oblique, dirichlet=False).norm)
    pec = WavePort(vol, "port1", oblique, dirichlet="pec")
    assert int(pec.dirichlet.sum()) > 0
    assert (float(port.norm) - float(pec.norm)) > 1e-2 * float(port.norm), "control: the rim matters"


def test_the_normal_part_does_not_change_the_inference():
    """TE10 plus a constant x component eta = 10 sqrt(eps) max|n x e|: the rim edges of the walls y = 0, B (along
    x, e . t = eta) are free, those of x = 0, A Dirichlet. A normal part up to 2.5e3 max|n x e| changes nothing,
    since the threshold takes max|n x e|, the tangential part; with max|e| instead it would grow with the normal
    part and make the free edges Dirichlet (control)."""
    mesh, V, vol = setup(1, nx=4, ny=2)
    mode = te()
    top = 1.0 / A                                                         # max |n x e| of TE10
    root_eps = math.sqrt(torch.finfo(DT).eps)
    eta = 10 * root_eps * top
    n0 = torch.tensor([0.0, 0.0, -1.0], dtype=DT)                         # the outward normal of port1
    x_hat = torch.tensor([1.0, 0.0, 0.0], dtype=DT)

    def shifted(x):
        return mode(x) + eta * x_hat.to(x)

    def tilted(x):
        return shifted(x) + (1e3 * top * (1.5 + torch.sin(7 * x[..., :1]))) * n0.to(x)
    p1, p2 = WavePort(vol, "port1", shifted), WavePort(vol, "port1", tilted)
    P = closure(vol, mesh.entities.side_set_facets("port1"))
    pec = vol.layout.boundary_mask("E", selector="pec").cpu() & P
    d1 = p1.dirichlet.cpu()
    assert bool(d1.any()) and bool((pec & ~d1).any()), "control: Dirichlet (x = 0, A) and free (y = 0, B) rim edges"
    assert not bool((d1 & ~pec).any())
    assert torch.equal(p1.dirichlet, p2.dirichlet)
    close(p2.norm, p1.norm, 1e-12, "norm with a normal part")
    close(p2.profile_norm, p1.profile_norm, 1e-12, "profile_norm with a normal part")
    close(p2.vector, p1.vector, 1e-12, "vector with a normal part")
    # control: normalised by max|e|, the normal part included, the free edges would pass the rim test
    largest = float(torch.linalg.vector_norm(tilted(p2.x), dim=-1).max())
    assert root_eps * top < eta <= root_eps * largest


def test_a_float32_profile_on_a_rotated_float64_port():
    """TE10 computed in float32 (at the points rounded to float32) on a rotated float64 port: on the PEC rim its
    tangential component is float32 round-off, which the threshold of the profile's precision (sqrt(eps32) = 3.5e-4
    of max|n x e|) calls zero; with eps of float64 alone (1.5e-8) some PEC rim edges would be free (control)."""
    Q = torch.tensor(R._rotation((1.0, -2.0, 0.5), 0.9), dtype=DT).numpy()
    mesh, V, vol = setup(1, nx=4, ny=2, rotation=Q)
    mode = te(rotation=Q)

    def single(x):
        return mode(x.float())
    P = closure(vol, mesh.entities.side_set_facets("port1"))
    pec = vol.layout.boundary_mask("E", selector="pec").cpu() & P
    p64 = WavePort(vol, "port1", mode)
    p32 = WavePort(vol, "port1", single)
    assert torch.equal(p64.dirichlet.cpu(), pec)
    assert torch.equal(p32.dirichlet.cpu(), pec), "the threshold takes the precision of the profile"
    close(p32.norm, p64.norm, 1e-6, "norm of a float32 profile")
    # control: ||e . t||_L2(edge) / (sqrt(|edge|) max|n x e|) on the rim, the quantity the port compares with sqrt(eps)
    rim = p32._rim_edges()
    x, t, w = p32._rim_geometry(rim)
    along = (single(x).double() * t).sum(-1)
    speed = torch.linalg.vector_norm(t, dim=-1)
    top = torch.linalg.vector_norm(tangential(p32.normal, single(p32.x).double()), dim=-1).max()
    ratio = torch.sqrt((w * along * along / speed).sum(-1) / (w * speed).sum(-1)) / top
    print(f"[measure] float32 TE10 on the rotated PEC rim: ratio up to {float(ratio.max()):.2e} on {len(rim)} edges")
    assert float(ratio.max()) > math.sqrt(torch.finfo(DT).eps), "control: eps of float64 alone frees a PEC edge"
    assert float(ratio.max()) <= math.sqrt(torch.finfo(torch.float32).eps)


@pytest.mark.parametrize("scale, dirichlet", [(0.1, True), (10.0, False)])
def test_the_threshold_of_the_rim_test(scale, dirichlet):
    """TE10 plus a constant x component eta on the walls y = 0 and y = B (their rim edges run along x): the edges
    are Dirichlet when eta <= sqrt(eps) max|n x e| and free above."""
    mesh, V, vol = setup(1, nx=4, ny=2)
    mode = te()
    top = 1.0 / A                                                         # max |n x e| of TE10
    eta = scale * math.sqrt(torch.finfo(DT).eps) * top

    def shifted(x):
        return mode(x) + eta * torch.tensor([1.0, 0.0, 0.0], dtype=x.dtype, device=x.device)
    port = WavePort(vol, "port1", shifted)
    ent = mesh.entities
    bf = ent.boundary_facets.cpu()
    y = mesh.points.detach().cpu()[ent.facets.cpu()[bf]][..., 1]
    walls_y = bf[(y.abs() < 1e-12).all(1) | ((y - B).abs() < 1e-12).all(1)]
    P = closure(vol, ent.side_set_facets("port1"))
    on_y = closure(vol, walls_y) & P
    on_x = vol.layout.boundary_mask("E", selector="pec").cpu() & P & ~on_y
    assert bool(on_y.any()) and bool(on_x.any())
    assert bool(port.dirichlet.cpu()[on_x].all()), "the walls x = 0, A stay Dirichlet (e = 0 there)"
    assert bool(port.dirichlet.cpu()[on_y].all()) == dirichlet and bool(port.dirichlet.cpu()[on_y].any()) == dirichlet


def test_tensor_profiles_and_the_rim():
    mesh, V, vol = setup(1, nx=4, ny=2)
    mode = te()
    callable_port = WavePort(vol, "port1", mode)
    profile = mode(callable_port.x)
    with pytest.raises(ValueError, match="dirichlet"):
        WavePort(vol, "port1", profile)
    for given in ("pec", vol.layout.boundary_mask("E", selector="pec")):
        port = WavePort(vol, "port1", profile, dirichlet=given)
        assert torch.equal(port.dirichlet, callable_port.dirichlet) and float(port.norm) == float(callable_port.norm)
    WavePort(vol, "port1", profile, dirichlet=False)
    closed = WavePort(vol, None, lambda x: torch.sin(x) + 1.0)                 # every boundary facet: no rim
    WavePort(vol, None, (torch.sin(closed.x) + 1.0), dirichlet=None)
    mesh2, Q, b0 = R.box_grid(2, (4, 3), (1.0, 0.7), seed=802)                 # 2-D: no rim
    facets, _, _ = R.guide_facets(mesh2, 1.0, axis=0, frame=(Q, b0))
    vol2 = TimeHarmonicMaxwell.from_spaces({"E": FunctionSpace(mesh2, "N1curl", 1)})
    p2 = WavePort(vol2, facets, lambda x: torch.sin(3 * x) + 0.5)
    WavePort(vol2, facets, torch.sin(3 * p2.x) + 0.5)


def test_rim_points_on_curved_edges():
    mesh = R.fixture("tet10c")
    V = FunctionSpace(mesh, "N1curl", 2)
    vol = TimeHarmonicMaxwell.from_spaces({"E": V})
    port = WavePort(vol, "boundary_part", lambda x: torch.sin(x) + 1.0)
    rim = port._rim_edges()
    ent = mesh.entities
    facets = ent.side_set_facets("boundary_part").cpu().numpy()
    others = np.setdiff1d(ent.boundary_facets.cpu().numpy(), facets)
    fe = ent.face_edges.cpu().numpy()
    expected = sorted(set(fe[facets].reshape(-1).tolist()) & set(fe[others].reshape(-1).tolist()))
    assert rim.tolist() == expected and len(expected) > 10
    x, t, w = port._rim_geometry(rim)
    nodes, weights = np.polynomial.legendre.leggauss(6)
    r = torch.tensor((nodes + 1) / 2, dtype=DT)
    xr, tr = R.edge_curve(mesh.points, R.edge_nodes(mesh)[torch.from_numpy(rim)], r)
    close(x, xr, 1e-13, "rim points on the curved edges")
    close(t, tr, 1e-13, "dx/dr on the curved edges")
    close(w, torch.tensor(weights / 2, dtype=DT), 1e-15, "Gauss weights on [0, 1]")
    chords = (xr - (R.edge_curve(mesh.points, R.edge_nodes(mesh)[torch.from_numpy(rim)][:, :2], r)[0])).abs().max()
    assert float(chords) > 1e-4, "control: the edges are curved"


def test_the_profile_is_called_at_x_and_once_at_the_rim():
    mesh, V, vol = setup(1, nx=2, ny=1)
    mode = te()
    shapes = []

    def counted(x):
        shapes.append(tuple(x.shape))
        return mode(x)
    port = WavePort(vol, "port1", counted)
    rim = port._rim_edges()
    assert shapes == [tuple(port.x.shape), (len(rim), 4, 3)], shapes
    shapes.clear()
    port.update_points(mesh.points.detach() * 1.01)
    assert shapes == [tuple(port.x.shape)], shapes
    shapes.clear()
    WavePort(vol, "port1", counted, dirichlet="pec")
    assert shapes == [tuple(port.x.shape)], "an explicit dirichlet: no rim evaluation"


def test_the_set_is_frozen_at_construction():
    mesh, V, vol = setup(1, nx=4, ny=2)
    mode = te()
    port = WavePort(vol, "port1", mode)
    before = port.dirichlet
    theta = 0.05                                       # rotate about z: the walls leave the zeros of the profile
    rot = torch.tensor([[math.cos(theta), -math.sin(theta), 0.0], [math.sin(theta), math.cos(theta), 0.0],
                        [0.0, 0.0, 1.0]], dtype=DT)
    moved = mesh.points.detach().to(DT) @ rot.T
    port.update_points(moved)
    assert torch.equal(port.dirichlet, before)
    P = closure(vol, mesh.entities.side_set_facets("port1"))
    close(port.norm, projection_norm(port, P & ~before.cpu()), 1e-12, "m_P on the frozen set at the new points")
    vol.update_points(moved)
    fresh = WavePort(vol, "port1", mode)
    assert int(fresh.dirichlet.sum()) < int(before.sum()), "control: inferred at the new points, the set differs"
    # the copy returned by dirichlet does not reach the port
    copy = port.dirichlet
    copy[:] = True
    assert torch.equal(port.dirichlet, before)


def test_update_points_keeps_all_three_on_failure(monkeypatch):
    mesh, V, vol = setup(1, nx=2, ny=1)
    port = WavePort(vol, "port1", te())
    kept = (port.vector, port.norm, port.profile_norm, port._readout)
    face_quantities = WavePort._face_quantities

    def negated(self, *args):                                                   # negative definite
        values, c_free = face_quantities(self, *args)
        return -values, c_free
    monkeypatch.setattr(WavePort, "_face_quantities", negated)
    with pytest.raises(ValueError, match="not positive definite"):
        port.update_points(mesh.points.detach() * 1.2)
    assert all(new is old for new, old in zip((port.vector, port.norm, port.profile_norm, port._readout), kept))
    assert port._asm._evaluators[0].points is mesh.points


# ---------------------------------------------------------------------------------------------------- #
# the dirichlet argument and the errors
# ---------------------------------------------------------------------------------------------------- #
def test_dirichlet_argument_errors_and_order():
    mesh, V, vol = setup(1, nx=2, ny=1)
    mode = te()
    N = V.n_dofs
    for bad in (True, 1, 1.0, np.bool_(True), np.zeros(N, dtype=bool), torch.zeros(N, dtype=torch.long),
                torch.zeros(N, dtype=DT), ["pec", 1], b"pec", {"pec"}, object()):
        with pytest.raises(TypeError):
            WavePort(vol, "port1", mode, dirichlet=bad)
    for bad in (torch.zeros(N + 1, dtype=torch.bool), torch.zeros(N, 1, dtype=torch.bool),
                torch.zeros((), dtype=torch.bool)):
        with pytest.raises(ValueError):
            WavePort(vol, "port1", mode, dirichlet=bad)
    for bad in ("nope", ["pec", "nope"]):
        with pytest.raises(KeyError):
            WavePort(vol, "port1", mode, dirichlet=bad)
    assert not bool(WavePort(vol, "port1", mode, dirichlet=[]).dirichlet.any()), "no names: no Dirichlet DOFs"
    with pytest.raises(ValueError, match="free"):
        WavePort(vol, "port1", mode, dirichlet=torch.ones(N, dtype=torch.bool))
    # the order of the checks: the profile, the argument, the rim, the face solve
    profile = mode(WavePort(vol, "port1", mode).x)
    with pytest.raises(TypeError, match="real floating"):
        WavePort(vol, "port1", profile + 0j, dirichlet=True)
    with pytest.raises(ValueError, match="shape"):
        WavePort(vol, "port1", profile[:, :1], dirichlet=True)
    with pytest.raises(ValueError, match="tangential part"):
        WavePort(vol, "port1", torch.zeros_like(profile), dirichlet=True)
    with pytest.raises(TypeError):
        WavePort(vol, "port1", profile, dirichlet=True)              # the argument before the rim
    with pytest.raises(KeyError):
        WavePort(vol, "port1", profile, dirichlet="nope")
    with pytest.raises(ValueError, match="dirichlet"):
        WavePort(vol, "port1", profile)                              # the rim
    with pytest.raises(ValueError, match="free"):
        WavePort(vol, "port1", profile, dirichlet=torch.ones(N, dtype=torch.bool))   # the face solve


@pytest.mark.parametrize("case", ["negative weight, refused", "under-integrated, free rim"])
def test_a_face_matrix_that_is_not_positive_definite(case):
    """The rule of order 3 (a negative weight) is refused before any face matrix is formed; the rule of order 2 at
    degree 2 gives a singular face matrix: both errors name the order."""
    mesh, V, vol = setup(2, nx=4, ny=2)
    order, dirichlet, reason = (3, None, "has a negative weight") if case.startswith("negative") else \
        (2, False, "not positive definite")
    with pytest.raises(ValueError, match=f"quadrature_order = {order}") as info:
        WavePort(vol, "port1", te(), quadrature_order=order, dirichlet=dirichlet)
    assert reason in str(info.value), str(info.value)
    WavePort(vol, "port1", te(), quadrature_order=4, dirichlet=dirichlet)         # the default: fine


def plain_factor(values, rows, cols, n, rtol):
    """What an unchecked factorisation does: SuperLU's factors whatever the pivots (exact zeros still fail)."""
    A = sp.csc_matrix((values, (rows, cols)), shape=(n, n))
    return spla.splu(A, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))


# a facet rule of too low an order gives a singular but consistent T_FF (c_F lies in its range): an unchecked
# factorisation returns a plausible m_P (measured, job 4092567: m_P / m = 1 to 1e-15 at order 1, degree 2); the
# checks must raise, for ports in double and in single precision (T_FF is assembled in float64 for both, from the
# points cast to float64: round-off pivots of either sign, measured at most 7.4e-16 of the largest in job 4092567,
# against the threshold 3.7e-11). Degree 4 at order 2 (3 points per facet): 6 conditions on the 12 face-interior
# DOFs of each facet, so T_FF is singular whatever the rest (order 3 was used here before, whose rule is refused now)
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("degree, order, dirichlet", [(2, 1, None), (2, 1, False), (3, 2, None), (4, 2, None),
                                                      (3, 5, False)])
def test_a_singular_face_matrix_raises(degree, order, dirichlet, dtype, monkeypatch):
    wg = R.example()
    mesh = wg.box_mesh(wg.WR90_A, wg.WR90_B, wg.WR90_A / 6, 6)
    mode = rectangular_te(1, 0, corner=(0.0, 0.0, 0.0), u=(wg.WR90_A, 0.0, 0.0), v=(0.0, wg.WR90_B, 0.0))[0]
    vol = TimeHarmonicMaxwell.from_spaces({"E": FunctionSpace(mesh, "N1curl", degree)}).to(dtype)
    with pytest.raises(ValueError, match="not positive definite") as info:
        WavePort(vol, "port1", mode, quadrature_order=order, dirichlet=dirichlet)
    assert "too low an order" in str(info.value) and "singular to double precision" in str(info.value)
    # control, an unchecked factorisation: where round-off leaves tiny pivots (the ARM cluster) it returns a
    # plausible m_P without complaint; where the arithmetic reaches an exactly zero pivot (GitHub's x86 runner,
    # py3.11, degree 2, order 1) SuperLU raises its own RuntimeError. Only the port's checks give its ValueError,
    # whichever happens
    with monkeypatch.context() as patch:
        patch.setattr(ports_module, "_spd_factor", plain_factor)
        try:
            port = WavePort(vol, "port1", mode, quadrature_order=order, dirichlet=dirichlet)
        except RuntimeError as error:
            assert "exactly singular" in str(error), str(error)
            ratio = None
        else:
            ratio = float(port.norm) / float(port.profile_norm)
    unchecked = "SuperLU raised: exactly singular" if ratio is None else f"m_P / m = {ratio!r}"
    print(f"[measure] degree {degree}, order {order}, dirichlet {dirichlet}, {dtype}: unchecked {unchecked}")
    assert ratio is None or 0.5 < ratio < 1.5, "control: unchecked, SuperLU raises or returns a plausible m_P"
    WavePort(vol, "port1", mode, dirichlet=dirichlet)                  # the default order 2k: fine


def test_an_exactly_singular_face_matrix_is_the_ports_error(monkeypatch):
    """Matrices that are exactly singular on every platform, so that SuperLU itself raises during the
    factorisation (its RuntimeError, control): [[1, 1], [1, 1]], and the face matrix of a port made to have two
    identical rows (the identity on the free DOFs, but for the block [[1, 1], [1, 1]] of two DOFs on one facet; all
    entries 0 or 1, so every elimination step is exact). The port reports them as it reports every face matrix that
    is not positive definite, with its ValueError and both possible causes; SuperLU's other errors are not turned
    into it."""
    factor = ports_module._spd_factor
    ones = coo([[1.0, 1.0], [1.0, 1.0]])
    with pytest.raises(RuntimeError, match="exactly singular"):
        plain_factor(*ones, 0.0)                                          # control: SuperLU itself raises
    with pytest.raises(ports_module._NotPositiveDefinite, match="exactly singular"):
        factor(*ones, 1e-10)
    mesh, V, vol = setup(1, nx=2, ny=1)
    port = WavePort(vol, "port1", te())
    rows, cols, n = port._rows.numpy(), port._cols.numpy(), int(port._free_ids.numel())
    off = np.flatnonzero(rows != cols)
    i, j = int(rows[off[0]]), int(cols[off[0]])                          # two free DOFs on one facet
    M = np.eye(n)
    M[i, j] = M[j, i] = 1.0
    _, first = np.unique(rows * n + cols, return_index=True)             # one entry per (row, col), the rest 0
    target = np.zeros(len(rows))
    target[first] = M[rows[first], cols[first]]
    with pytest.raises(RuntimeError, match="exactly singular"):
        plain_factor(target, rows, cols, n, 0.0)                          # control: SuperLU itself raises
    face_quantities = WavePort._face_quantities

    def identical_rows(self, *args):
        values, c_free = face_quantities(self, *args)
        return torch.as_tensor(target, dtype=values.dtype, device=values.device), c_free
    with monkeypatch.context() as patch:
        patch.setattr(WavePort, "_face_quantities", identical_rows)
        with pytest.raises(ValueError, match="not positive definite") as info:
            WavePort(vol, "port1", te())
    message = str(info.value)
    assert type(info.value) is ValueError and "exactly singular" in message, message
    assert "too low an order" in message and "singular to double precision" in message, message

    def broken(*args, **kwargs):
        raise RuntimeError("some other SuperLU failure")
    with monkeypatch.context() as patch:
        patch.setattr(ports_module.scipy.sparse.linalg, "splu", broken)
        with pytest.raises(RuntimeError, match="some other SuperLU failure"):
            factor(*coo(np.eye(2)), 1e-10)


def test_spd_factor_rejects_singular_consistent_matrices():
    """Dense singular positive semi-definite matrices of rank n - 1 (every right-hand side T y consistent), in double
    and rounded to single precision: T = Q diag(s^2, 0) Q^T with s in [1, 3], and T = B B^T with a Gaussian B
    [40, 39] (condition about 2.5e4 on its range): all rejected with the tolerance of either precision, while
    T + I is accepted. Their last pivot is the round-off of the zero eigenvalue divided by the square of the null
    vector's last component, which a small component can lift above the pivot test; the inverse iteration catches
    them all."""
    rejected = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        n = 40
        Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        Bq = Q[:, :n - 1] * rng.uniform(1.0, 3.0, n - 1)              # orthonormal columns scaled into [1, 3]
        Bg = rng.standard_normal((n, n - 1))                            # Gaussian: a badly conditioned range
        for T in (Bq @ Bq.T, Bg @ Bg.T):
            r, c = np.nonzero(np.ones((n, n)))
            for dtype, rounding in ((torch.float64, np.float64), (torch.float32, np.float32)):
                values = T[r, c].astype(rounding).astype(np.float64)
                with pytest.raises(ports_module._NotPositiveDefinite):
                    ports_module._spd_factor(values, r, c, n, ports_module._pivot_rtol(dtype))
                rejected += 1
                shifted = (T + np.eye(n))[r, c].astype(rounding).astype(np.float64)
                ports_module._spd_factor(shifted, r, c, n, ports_module._pivot_rtol(dtype))
    assert rejected == 80
    for dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
        assert ports_module._pivot_rtol(dtype) == pytest.approx(torch.finfo(dtype).eps ** (2 / 3)), dtype
    # the rank-1 matrix [[1, 1], [1, 1]] with a few units of round-off of half precision on A_11 is singular to that
    # precision: rejected with its tolerance (eps^(2/3) = 3.9e-2 and 9.8e-3, above eps itself), as it was not with a
    # tolerance clamped at 1e-3
    for dtype, a11 in ((torch.bfloat16, 1 + 2.0 ** -7), (torch.float16, 1 + 3 * 2.0 ** -10)):
        r, c = np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])
        values = np.array([a11, 1.0, 1.0, 1.0])
        with pytest.raises(ports_module._NotPositiveDefinite):
            ports_module._spd_factor(values, r, c, 2, ports_module._pivot_rtol(dtype))
        plain_factor(values, r, c, 2, 1e-3)                                    # control: SuperLU itself is fine
        assert ports_module._pivot_rtol(dtype) > torch.finfo(dtype).eps


def coo(M):
    """(values, rows, cols, n) of a dense matrix, every entry stored (also the zeros)."""
    M = np.asarray(M, dtype=float)
    r, c = np.nonzero(np.ones(M.shape))
    return M[r, c], r, c, M.shape[0]


def test_the_equilibration_of_the_face_factorisation():
    """A diagonal scaling does not count against the matrix (diag(1, 2^35), pivots 2.9e-11 apart, below rtol =
    3.7e-11 unscaled), its solve is the solve of the matrix, and a scaled singular matrix stays singular."""
    factor = ports_module._spd_factor
    rtol = ports_module._pivot_rtol(DT)
    d = 2.0 ** np.arange(36)
    S = np.diag(d)
    lu = factor(*coo(S), rtol)
    b = np.linspace(1.0, 2.0, 36)
    close(torch.from_numpy(lu.solve(b)), torch.from_numpy(b / d), 1e-15, "solve of the scaled factors")
    B = np.stack([b, b[::-1]], 1)
    close(torch.from_numpy(lu.solve(B)), torch.from_numpy(B / d[:, None]), 1e-15, "solve with several columns")
    assert d.min() / d.max() < rtol, "control: the unscaled pivots span more than 1 / rtol"
    rng = np.random.default_rng(7)
    G = rng.standard_normal((12, 11))
    s = 2.0 ** rng.integers(-20, 20, size=12)
    singular = (s[:, None] * (G @ G.T) * s[None, :])
    with pytest.raises(ports_module._NotPositiveDefinite):
        factor(*coo(singular), rtol)
    factor(*coo(singular + np.diag(s * s)), rtol)                     # control: the shifted one is accepted


def test_the_reasons_of_the_rejection(monkeypatch):
    """The message names the actual reason: a diagonal entry that is not positive (also nan), an exactly zero
    pivot, a pivot moved off the diagonal, pivots that are not finite, negative or small pivots."""
    factor = ports_module._spd_factor
    for M in ([[0.0, 1.0], [1.0, 0.0]], [[1.0, 0.0], [0.0, -1.0]], [[1.0, 0.0], [0.0, np.nan]]):
        with pytest.raises(ports_module._NotPositiveDefinite, match="diagonal entries are not positive"):
            factor(*coo(M), 1e-10)
    with pytest.raises(ports_module._NotPositiveDefinite, match="exactly zero pivot"):
        factor(*coo([[1.0, 1.0], [1.0, 1.0]]), 1e-10)
    with pytest.raises(ports_module._NotPositiveDefinite) as info:            # indefinite, positive diagonal
        factor(*coo([[1.0, 1.0, 1.0], [1.0, 1.0, 2.0], [1.0, 2.0, 1.0]]), 1e-10)
    print(f"[measure] indefinite with a positive diagonal: {info.value}")
    assert any(reason in str(info.value) for reason in ("off the diagonal", "negative or below", "exactly zero"))

    class Factors:                                               # what SuperLU might return, for each branch
        def __init__(self, perm_r, pivots):
            self.perm_r, self.perm_c = np.asarray(perm_r), np.arange(len(perm_r))
            self.U = sp.diags(np.asarray(pivots, dtype=float)).tocsc()

        def solve(self, b):
            return b
    for perm_r, pivots, reason in (([1, 0], [1.0, 1.0], "off the diagonal"),
                                   ([0, 1], [1.0, np.nan], "not finite"),
                                   ([0, 1], [1.0, -1.0], "negative or below"),
                                   ([0, 1], [1.0, 1e-12], "negative or below")):
        with monkeypatch.context() as patch:
            patch.setattr(ports_module.scipy.sparse.linalg, "splu", lambda *a, _f=Factors(perm_r, pivots), **k: _f)
            with pytest.raises(ports_module._NotPositiveDefinite, match=reason) as info:
                factor(*coo(np.eye(2)), 1e-10)
        assert not str(info.value).startswith("0 of its"), str(info.value)


def test_a_vanishing_projection():
    """TE20 on a port one cell wide: its only free DOF (the diagonal) is even under the point reflection of the
    square, the profile odd, so c_F = 0 while the profile itself is not small."""
    mesh, V, vol = setup(1, nx=1, ny=1, nz=1)
    with pytest.raises(ValueError, match="projection"):
        WavePort(vol, "port1", te(2, 0))
    port = WavePort(vol, "port1", te(2, 0), dirichlet=False)             # the rim free: a non-zero projection
    assert float(port.norm) > 1e-3 * float(port.profile_norm)


@pytest.mark.parametrize("order", [3, 7])
def test_a_facet_rule_with_a_negative_weight_is_refused(order):
    """The triangle rules of orders 3 and 7 have a negative (centroid) weight, with which m_P <= m and the positive
    definiteness of T_FF fail: on the one-cell port of the review, at order 3, a tensor profile living at the
    centroids gave profile_norm = -1.125 with norm = 7e-31 (opposite signs on the two facets) or 0.34 (equal signs),
    and a profile with profile_norm = 0.076 gave norm = 0.18 (measured in job 4093041, before the refusal). The port
    refuses such a rule at construction, naming the order, before it reads the profile; the rules of the orders
    next to it have positive weights and are accepted, with 0 < norm <= profile_norm; the Gauss rules of 2-D ports
    are positive at every order."""
    from tensormesh.element.quadrature import tri_quadrature
    mesh, V, vol = setup(1, nx=1, ny=1, nz=1)
    assert float(tri_quadrature(order, dtype=DT)[0].min()) < 0, "control: a negative weight"
    shapes = []

    def counted(x):
        shapes.append(tuple(x.shape))
        return te()(x)
    for mode, dirichlet in ((counted, None), (counted, "pec"), (torch.zeros(2, 1, 3, dtype=DT), "pec")):
        with pytest.raises(ValueError, match=f"quadrature_order = {order} has a negative weight"):
            WavePort(vol, "port1", mode, quadrature_order=order, dirichlet=dirichlet)
    assert shapes == [], "refused before the profile is read"
    for fine in (order - 1, order + 1):
        assert float(tri_quadrature(fine, dtype=DT)[0].min()) > 0
        port = WavePort(vol, "port1", te(), quadrature_order=fine, dirichlet="pec")
        assert 0 < float(port.norm) <= float(port.profile_norm) * (1 + 1e-12)
    mesh2, Q, b0 = R.box_grid(2, (4, 3), (1.0, 0.7), seed=804)
    facets, _, _ = R.guide_facets(mesh2, 1.0, axis=0, frame=(Q, b0))
    vol2 = TimeHarmonicMaxwell.from_spaces({"E": FunctionSpace(mesh2, "N1curl", 1)})
    port2 = WavePort(vol2, facets, lambda x: torch.sin(3 * x) + 0.5, quadrature_order=order)
    assert 0 < float(port2.norm) <= float(port2.profile_norm) * (1 + 1e-12)


# ---------------------------------------------------------------------------------------------------- #
# several fields, 2-D, precision, inference mode, devices
# ---------------------------------------------------------------------------------------------------- #
def test_several_fields_and_a_global_mask():
    mesh = box(4, 2, 1)
    P1, VE = FunctionSpace(mesh, "Lagrange", 1), FunctionSpace(mesh, "N1curl", 1)

    class Two(SpaceAssembler):
        fields = [SpaceField(trial="p", test="q"), SpaceField(trial="E", test="F")]

    two = Two.from_spaces({"p": P1, "E": VE})
    single = WavePort(TimeHarmonicMaxwell.from_spaces({"E": VE}), "port1", te())
    mask = two.layout.boundary_mask("E", selector="pec") | two.layout.dof_mask("p")
    port = WavePort(two, "port1", te(), field="E", dirichlet=mask)
    off = two.layout.offsets["E"]
    assert not bool(port.dirichlet[:off].any()), "only the port's own DOFs, not the other field's"
    assert torch.equal(port.dirichlet[off:], single.dirichlet)
    assert torch.equal(WavePort(two, "port1", te(), field="E").dirichlet, port.dirichlet)
    close(port.norm, single.norm, 1e-13, "norm next to another field")


def test_2d_ports_honour_an_explicit_mask():
    mesh, Q, b0 = R.box_grid(2, (4, 3), (1.0, 0.7), seed=803)
    facets, _, walls = R.guide_facets(mesh, 1.0, axis=0, frame=(Q, b0))
    V = FunctionSpace(mesh, "N1curl", 2)
    vol = TimeHarmonicMaxwell.from_spaces({"E": V})
    mode = lambda x: torch.sin(3 * x) + 0.5                                     # noqa: E731
    port = WavePort(vol, facets, mode)
    assert not bool(port.dirichlet.any()), "2-D: no rim, nothing inferred"
    on_walls = vol.layout.boundary_mask("E", selector=walls)
    assert not bool(WavePort(vol, facets, mode, dirichlet=on_walls).dirichlet.any()), "the walls share no DOF"
    P = closure(vol, facets)
    one = torch.zeros(V.n_dofs, dtype=torch.bool)
    one[V.entity_dofs(1)[int(facets[0])]] = True                                # the DOFs of one port edge
    partial = WavePort(vol, facets, mode, dirichlet=one)
    assert torch.equal(partial.dirichlet.cpu(), one & P)
    close(partial.norm, projection_norm(partial, P & ~one), 1e-12, "2-D norm with one edge constrained")
    with pytest.raises(ValueError, match="free"):
        WavePort(vol, facets, mode, dirichlet=P)


def fan_mesh(k_max):
    """A 2-D fan: the port x = 0 split into k_max + 1 edges of lengths 2^-k, k = 0..k_max (exact in float64), each
    the base of a triangle with the apex (1, 1). Returns (mesh, the port's facet ids)."""
    y = np.concatenate([[0.0], np.cumsum(2.0 ** -np.arange(k_max + 1))])
    points = np.concatenate([np.stack([np.zeros_like(y), y], 1), [[1.0, 1.0]]])
    apex = len(y)
    cells = np.array([[i, apex, i + 1] for i in range(len(y) - 1)], dtype=np.int64)    # counter-clockwise
    mesh = Mesh(meshio.Mesh(points=points, cells=[("triangle", cells)]))
    ent = mesh.entities
    bf = ent.boundary_facets.cpu()
    x = mesh.points.detach().cpu().to(DT)[ent.facets.cpu()[bf]][..., 0]
    return mesh, bf[(x.abs() < 1e-12).all(1)]


@pytest.mark.parametrize("degree", [1, 2])
def test_a_graded_2d_port(degree):
    """Port edges of lengths 2^-k, k = 0..35: T_FF is diagonal (1 / h_e per DOF of an edge, the moments against an
    orthonormal basis), its entries span 2^35 = 3.4e10, more than 1 / rtol = 2.7e10 (control), but it is perfectly
    conditioned after equilibration. The constant profile lies in the trace space: norm = profile_norm = 2 - 2^-35."""
    mesh, facets = fan_mesh(35)
    assert len(facets) == 36
    V = FunctionSpace(mesh, "N1curl", degree)
    vol = TimeHarmonicMaxwell.from_spaces({"E": V})

    def vertical(x):
        return torch.stack([torch.zeros_like(x[..., 0]), torch.ones_like(x[..., 0])], -1)
    port = WavePort(vol, facets, vertical)
    length = 2.0 - 2.0 ** -35
    close(port.profile_norm, length, 1e-14, "profile_norm of the graded port")
    close(port.norm, length, 1e-12, "norm of the graded port")
    free = port._free_ids.cpu()
    T = dense(port.operator())[free][:, free]
    diagonal = T.diagonal()
    assert float((T - torch.diag(diagonal)).abs().max()) <= 1e-12 * float(diagonal.max())
    ratio = float(diagonal.min() / diagonal.max())
    print(f"[measure] graded 2-D port, degree {degree}: min / max of the diagonal of T_FF {ratio:.2e}")
    assert ratio < ports_module._pivot_rtol(DT), "control: unequilibrated, the pivot test would reject T_FF"


@pytest.mark.parametrize("aspect", [1e3, 1e5, 2e5])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_a_stretched_3d_port(aspect, dtype):
    """Port triangles with legs 1 and 1 / aspect, every rim edge free: lambda_min(T_FF) / max_i T_ii is 4 / (3
    aspect^2) and the smallest eigenvalue after equilibration 3 / aspect^2 (measured, job 4093041). Unequilibrated,
    the test with the tolerance of single precision (2.4e-5) rejects every aspect here, as it rejected float32 ports
    from aspect 1e3 on before their face matrix was assembled in float64, and at 2e5 the test with the tolerance of
    double precision (3.7e-11) rejects it too, as it rejected float64 ports (controls); the port, which assembles
    T_FF in float64 and equilibrates it, accepts all of them in either precision."""
    b = 1.0 / aspect
    mesh = box(1, 1, 1, a=1.0, b=b)
    vol = TimeHarmonicMaxwell.from_spaces({"E": FunctionSpace(mesh, "N1curl", 1)})
    mode = te(1, 0, a=1.0, b=b)
    ref = WavePort(vol, "port1", mode, dirichlet=False)
    P = closure(vol, mesh.entities.side_set_facets("port1"))
    close(ref.norm, projection_norm(ref, P), 1e-8, "norm of the stretched port")
    T = dense(ref.operator())[P][:, P]
    ratio = float(torch.linalg.eigvalsh(T).min() / T.diagonal().max())
    scale = T.diagonal().rsqrt()
    scaled = float(torch.linalg.eigvalsh(scale[:, None] * T * scale[None, :]).min())
    print(f"[measure] stretched port, aspect {aspect:.0e}: lambda_min / max T_ii {ratio:.2e}, equilibrated {scaled:.2e}")
    assert abs(ratio * aspect ** 2 - 4 / 3) < 1e-2 and abs(scaled * aspect ** 2 - 3) < 1e-2
    assert ratio < ports_module._pivot_rtol(torch.float32), "control: unequilibrated, rejected in single precision"
    if aspect >= 2e5:
        assert ratio < ports_module._pivot_rtol(DT), "control: unequilibrated, rejected in double precision"
    assert scaled > ports_module._pivot_rtol(DT)
    vol.to(dtype)
    port = WavePort(vol, "port1", mode, dirichlet=False)
    assert port.norm.dtype == dtype
    close(port.norm.double(), ref.norm, 1e-6 if dtype == torch.float32 else 1e-13, "norm in the port's precision")


def test_an_extremely_stretched_port_names_both_causes():
    """Aspect 1e6: the equilibrated face matrix has lambda_min = 3e-12 < rtol = 3.7e-11 with the default (exact)
    rule, singular to double precision; the error names both possible causes, a rule of too low an order and a
    face matrix singular to double precision such as that of extremely stretched facets."""
    b = 1e-6
    mesh = box(1, 1, 1, a=1.0, b=b)
    vol = TimeHarmonicMaxwell.from_spaces({"E": FunctionSpace(mesh, "N1curl", 1)})
    with pytest.raises(ValueError, match="not positive definite") as info:
        WavePort(vol, "port1", te(1, 0, a=1.0, b=b), dirichlet=False)
    message = str(info.value)
    for cause in ("quadrature_order = 2", "too low an order", "singular to double precision", "stretched facets"):
        assert cause in message, (cause, message)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_low_precision_ports(dtype):
    """T_FF and c_F are assembled in float64 from the port's points cast to float64, whatever the port's dtype: the
    norm differs from the float64 port's by the rounding of the points and of the profile only, the singular T_FF
    of order 1 at degree 2 is rejected with the tolerance of float64, and the gradient with respect to points in
    the port's precision reaches them through the cast."""
    mesh, V, vol = setup(2, nx=4, ny=2)
    ref = WavePort(vol, "port1", te())
    vol.to(dtype)
    port = WavePort(vol, "port1", te())
    assert port.norm.dtype == dtype and port.profile_norm.dtype == dtype and port.vector.dtype == dtype
    assert torch.equal(port.dirichlet, ref.dirichlet)
    profile, w, nrm = port._profile_stage()[:3]
    values, c_free = port._face_quantities(profile, w, nrm)
    assert values.dtype == DT and c_free.dtype == DT and port._asm64.dtype == DT
    tol = {torch.float32: 1e-6, torch.float16: 1e-2, torch.bfloat16: 5e-2}[dtype]
    error = abs(float(port.norm) / float(ref.norm) - 1)
    print(f"[measure] {dtype} port: |norm / norm_64 - 1| = {error:.2e}")
    assert error <= tol
    with pytest.raises(ValueError, match="not positive definite"):
        WavePort(vol, "port1", te(), quadrature_order=1)
    if dtype == torch.float32:
        p = mesh.points.detach().clone().to(dtype).requires_grad_(True)
        q = mesh.points.detach().clone().to(DT).requires_grad_(True)
        port.update_points(p)
        ref.update_points(q)
        g, = torch.autograd.grad(port.norm, p)
        h, = torch.autograd.grad(ref.norm, q)
        assert g.dtype == dtype
        close(g.double(), h, 1e-5, "gradient of a float32 port")


def test_inference_mode_then_autograd():
    mesh, V, vol = setup(1, nx=2, ny=1)
    mode = te()                                    # outside: its own tensors must be usable by autograd later
    with torch.inference_mode():
        port = WavePort(vol, "port1", mode)
    assert port.norm.is_inference()
    for name in ("_dirichlet", "_free_mask", "_free_ids", "_trace_position", "_entries", "_rows", "_cols"):
        assert not getattr(port, name).is_inference(), name
    ref = WavePort(vol, "port1", mode)
    p = mesh.points.detach().clone().requires_grad_(True)
    q = mesh.points.detach().clone().requires_grad_(True)
    port.update_points(p)
    ref.update_points(q)
    g, = torch.autograd.grad(port.norm, p)
    h, = torch.autograd.grad(ref.norm, q)
    close(g, h, 1e-14, "gradient after a construction under inference mode")


@needs_cuda
def test_cuda_port():
    mesh, V, vol = setup(2, nx=4, ny=2)
    mode = te()
    cpu = WavePort(vol, "port1", mode)
    mask = vol.layout.boundary_mask("E", selector="pec").cpu()
    vol.to("cuda")
    for given in (None, "pec", mask):                                           # a CPU mask on a CUDA port
        port = WavePort(vol, "port1", mode, dirichlet=given)
        assert port.norm.device.type == "cuda" and port.dirichlet.device.type == "cuda"
        assert torch.equal(port.dirichlet.cpu(), cpu.dirichlet)
        close(port.norm, cpu.norm, 1e-12, "norm on CUDA")
        close(port.profile_norm, cpu.profile_norm, 1e-12, "profile_norm on CUDA")
        close(port.vector, cpu.vector, 1e-12, "vector on CUDA")
    E = torch.randn(V.n_dofs, dtype=DT) + 1j * torch.randn(V.n_dofs, dtype=DT)
    a = port.amplitude(E)
    assert a.device.type == "cuda"
    close(a, cpu.amplitude(E), 1e-12, "amplitude on CUDA")
    p = mesh.points.detach().clone().to("cuda").requires_grad_(True)
    port.update_points(p)
    g, = torch.autograd.grad(port.norm, p)
    q = mesh.points.detach().clone().requires_grad_(True)
    cpu.update_points(q)
    h, = torch.autograd.grad(cpu.norm, q)
    close(g, h, 1e-10, "gradient on CUDA")


# ---------------------------------------------------------------------------------------------------- #
# the energy identity and reciprocity of the docstring (S-parameters), ports of different meshes
# ---------------------------------------------------------------------------------------------------- #
def test_energy_identity_and_reciprocity_of_two_different_ports():
    """Port 1 on z = 0 (TE10), port 2 on the wall x = A (its own profile, mesh and norm), different lossless
    gammas, a real symmetric volume matrix: with S_q1 = sqrt(Im(g_q) m_q / (Im(g_1) m_1)) t_q (m = norm),
    1 - |S11|^2 - |S21|^2 = sum_q Im(g_q) ||E_t - t_q P_h e_q||^2_{T_q} / (Im(g_1) m_1), each term >= 0, and
    S12 = S21, to round-off; the unscaled amplitudes are not reciprocal (the two norms differ)."""
    from tensormesh.space import CurlCurl, VectorMass
    mesh, V, vol = setup(1, nx=4, ny=2, nz=2, magnetic=True)
    L = 2 * A / 4

    def side(x):                                                          # tangential to x = A, zero on its rim
        s = torch.sin(math.pi * x[..., 2] / L)
        return torch.stack([torch.zeros_like(s), s, torch.zeros_like(s)], -1)
    p1, p2 = WavePort(vol, "port1", te()), WavePort(vol, "magnetic", side)
    m1, m2 = float(p1.norm), float(p2.norm)
    assert abs(m1 - m2) > 1e-2 * m1, "control: two different ports"
    S = dense(vol(func=CurlCurl.forward, scalar_data={"nu": 1.0}))
    M = dense(vol(func=VectorMass.forward, scalar_data={"c": 1.0}))
    T1, T2 = dense(p1.operator()), dense(p2.operator())
    walls = vol.layout.boundary_mask("E", selector="pec") | vol.layout.boundary_mask("E", selector="port2")
    D = walls.cpu() | p1.dirichlet.cpu() | p2.dirichlet.cpu()
    free = ~D
    beta1, beta2, k0 = 1.3, 0.7, 2.1
    system = (S - k0 ** 2 * M).to(torch.complex128) + 1j * beta1 * T1 + 1j * beta2 * T2

    def solve(rhs):
        E = torch.zeros(V.n_dofs, dtype=torch.complex128)
        E[free] = torch.linalg.solve(system[free][:, free], rhs.to(torch.complex128)[free])
        return E
    E = solve(p1.source(1j * beta1))
    t1, t2 = complex(p1.amplitude(E)), complex(p2.amplitude(E))
    S11, S21 = t1 - 1, math.sqrt(beta2 * m2 / (beta1 * m1)) * t2
    rest = [float((E.conj() @ (T.to(E.dtype) @ E)).real) - abs(t) ** 2 * m for T, t, m in ((T1, t1, m1), (T2, t2, m2))]
    lost = 1 - abs(S11) ** 2 - abs(S21) ** 2
    predicted = (beta1 * rest[0] + beta2 * rest[1]) / (beta1 * m1)
    print(f"[measure] two different ports: lost {lost:.6e}, predicted {predicted:.6e}, terms {rest}")
    assert abs(lost - predicted) <= 1e-12 and min(rest) >= -1e-13 * max(m1, m2) and lost > 0
    E2 = solve(p2.source(1j * beta2))
    t1b = complex(p1.amplitude(E2))
    S12 = math.sqrt(beta1 * m1 / (beta2 * m2)) * t1b
    assert abs(S12 - S21) <= 1e-12 * abs(S21), (S12, S21)
    assert abs(t1b - t2) > 1e-3 * abs(t2), "control: the unscaled amplitudes are not reciprocal"
