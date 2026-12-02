"""Tests of ``WavePort`` and ``rectangular_te`` (em-slice design, draft 3, sections 2.2, 3 and 10, normative):
test 4, test 5, test 9 and the WavePort / rectangular_te items of section 10 item 12, and the empty-guide
check of test 6 on a rotated box with the port object alone.

Every expected value comes from

* the port matrix: the integrand (n x E) . (n x F) written by hand on ``SpaceFacetAssembler`` (unit 3), and
  ``TangentialMass`` with gamma = 1 (pinned in test_forms.py);
* vector and profile_norm: my dense reference on facets (``_reference.port_reference``: my facet geometry, curved
  measure, outward normal and Whitney basis of the cell behind each facet, at the library rule of the port's order);
  norm (unit 8.0, the norm of the launched discrete mode): the dense ``c_F^T T_FF^-1 c_F`` of my facet matrix on
  the port's free DOFs (``_reference.projection_norm``), with ``dirichlet=False`` (every DOF on the closure of the
  port's facets free) where a test pins the set;
* matrix, source and amplitude: the products and dtype rules of 2.2 and item 10.4 written out;
* the profiles: my own TE_mn (``_reference.te_profile``) and smooth fields with a normal part; rectangular_te is
  checked against my evaluation of the formula of 2.2 and by finite differences of its own values;
* the problems: exact solutions e^{-i beta L} and the two-port pipeline of section 2.3 written with hand-made
  integrands on the real assemblers (``_reference.two_port_hand_made``) on the very same mesh.

The tolerances of the two solved problems were measured with my mock of the feature at the mesh sizes used here
(stated next to each check, with a margin of at least 3). Skipped while ``from tensormesh.space import WavePort``
raises ImportError and neither tensormesh/space/ports.py nor forms.py exists (feature not implemented yet).
"""
import math

import numpy as np
import pytest
import torch

from tensormesh.operator import Condenser
from tensormesh.sparse import SparseMatrix

from . import _reference as R
from ._reference import DT, close

pytestmark = R.needs_em
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
space = R.space
TIGHT = dict(rtol=1e-12, atol=1e-12)


def FS(mesh, family, degree):
    return R.api("FunctionSpace")(mesh, family=family, degree=degree)


def WP(*args, **kwargs):
    return R.em("WavePort")(*args, **kwargs)


def dim(name):
    return R.facts(name)[0]


def n1_volume(V, **kwargs):
    return R.form_class([R.sfield("E", "F")], forward=lambda self, E, F: (E * F).sum()).from_spaces({"E": V}, **kwargs)


def hand_tangential_mass(V, facets):
    return R.facet_form_class([R.sfield("E", "F")], forward=lambda self, E, F, n: (
        R.tan_point(n, E) * R.tan_point(n, F)).sum()).from_spaces({"E": V}, facets=facets)


def smooth_mode(D, seed):
    """A smooth real profile e(x) = A sin(B x + c) with a tangential and a normal part on any facet; computed in the
    dtype of x and differentiable in x."""
    gen = torch.Generator().manual_seed(seed)
    A = torch.randn(D, D, generator=gen, dtype=DT)
    B = torch.randn(D, D, generator=gen, dtype=DT)
    c = torch.randn(D, generator=gen, dtype=DT)

    def e(x):
        return torch.sin(x @ B.T.to(x) + c.to(x)) @ A.T.to(x)
    return e


def shuffled_side(mesh, seed):
    """The facets of the side set boundary_part in a random (non-ascending) order."""
    ids = R.shuffled(mesh.entities.side_set_facets("boundary_part"), seed=seed, repeats=0)
    if bool((ids[1:] > ids[:-1]).all()):
        ids = ids.flip(0)
    assert len(ids) > 2 and not bool((ids[1:] > ids[:-1]).all()), "control: not ascending"
    return ids


def complex_vector(gen, *shape):
    return torch.randn(*shape, generator=gen, dtype=DT) + 1j * torch.randn(*shape, generator=gen, dtype=DT)


# ======================================================================================
# test 4: operator, vector, norm
# ======================================================================================
# catches (2.2, test 4): an operator that is not int (n x E) . (n x F) over the port facets -- the full trace
# E . F, a lost or extra factor, another selection of facets, a complex result, another precision, a result not on
# the row and column tensors of like=K; with and without like, the facets as a side set and as shuffled ids, 2-D
# and 3-D, straight and curved; equal to the hand-written integrand and to TangentialMass with gamma = 1; assembled
# at every call (a second call gives a new values tensor with the same entries)
@pytest.mark.parametrize("name", ["tri", "tri6c", "tet", "tet10c"])
def test_operator_is_the_tangential_mass(name):
    mesh = R.fixture(name)
    D = dim(name)
    V = space(name, "N1curl", 1)
    vol = n1_volume(V)
    K = vol()
    for facets in ("boundary_part", shuffled_side(mesh, 411)):
        port = WP(vol, facets, smooth_mode(D, 412))
        hand = R.dense(hand_tangential_mass(V, facets)())
        T = port.operator()
        assert isinstance(T, SparseMatrix)
        assert T.values.dtype == DT and tuple(T.shape) == (V.n_dofs, V.n_dofs)
        close(R.dense(T), hand, what="operator() = int (n x E) . (n x F)", **TIGHT)
        Tk = port.operator(like=K)
        assert Tk.row_indices is K.row_indices and Tk.col_indices is K.col_indices
        assert Tk.layout_signature == K.layout_signature and Tk.values.dtype == DT
        close(R.dense(Tk), hand, what="operator(like=K)", **TIGHT)
        close(R.dense(R.em("TangentialMass").from_spaces({"E": V}, facets=facets)(scalar_data={"gamma": 1.0})), hand,
              what="TangentialMass with gamma = 1", **TIGHT)
        again = port.operator(like=K)
        assert again.values is not Tk.values
        close(again.values, Tk.values, rtol=1e-14, atol=1e-14, what="a second call")
        assert float(hand.abs().max()) > 1e-3


def full_trace_vector(mesh, V, facets, mode, order=2):
    """Control: the vector sum FxW e . phi_i with the full profile (what a port that forgets n x would build)."""
    D = mesh.entities.dim
    t = R.facet_space_tables(mesh, "N1curl", 1, facets, R.library_facet_rule(D, order))
    local = torch.einsum("fq,fqd,fqid->fi", t["FxW"], mode(t["x"]), t["value"])
    return R.facet_place_vector(local, V.cell_dofs, t["cells"], V.n_dofs)


# catches (2.2, test 4): a port vector or norm built from the full profile e instead of n x e (the profile has a
# normal part here: the control shows it matters), the trace of another cell, the inward normal (the 2-D sign),
# FxW without the curved measure, the mode evaluated at other points than those of the port's rule, a vector of
# another length, dtype or device, a norm that is not a 0-d tensor; profile_norm against my dense reference on facets
# and norm against my dense c_F^T T_FF^-1 c_F (unit 8.0; the analytic norm, or T over other DOFs, is caught), facets
# given as shuffled ids, 2-D and 3-D, straight and curved
@pytest.mark.parametrize("name", ["tri", "tri6c", "tet", "tet10c"])
def test_vector_and_norm_against_my_reference(name):
    mesh = R.fixture(name)
    D = dim(name)
    V = space(name, "N1curl", 1)
    facets = shuffled_side(mesh, 413)
    mode = smooth_mode(D, 414)
    port = WP(n1_volume(V), facets, mode, dirichlet=False)
    c_ref, m_ref = R.port_reference(mesh, V.cell_dofs, V.n_dofs, facets, mode)
    c, m = port.vector, port.profile_norm
    assert isinstance(c, torch.Tensor) and c.dtype == DT and tuple(c.shape) == (V.n_dofs,) and c.device.type == "cpu"
    assert isinstance(m, torch.Tensor) and m.dtype == DT and m.dim() == 0
    close(c, c_ref, what="port.vector", **TIGHT)
    close(m, m_ref, what="port.profile_norm", **TIGHT)
    mP_ref = R.projection_norm(hand_tangential_mass(V, facets)(), c_ref, V.boundary_dofs(facets))
    assert port.norm.dtype == DT and port.norm.dim() == 0
    close(port.norm, mP_ref, what="port.norm = c_F^T T_FF^-1 c_F", **TIGHT)
    assert float(port.norm) <= float(m_ref) * (1 + 1e-12)
    full = full_trace_vector(mesh, V, facets, mode)
    assert float((full - c_ref).abs().max()) > 1e-2 * float(c_ref.abs().max()), "control: the normal part matters"


# catches (2.2, item 10.12): a port that uses the normal part of the profile: e and e + s n (s varying along the
# facets) must give the same vector, norms, Dirichlet DOFs, source and amplitude -- tensor profiles at the port's
# points with my own normal (on curved facets the normal varies along each facet) in 2-D and 3-D (dirichlet=False: a
# tensor profile cannot be evaluated on the rim), and callables on the planar port of a rotated box with its exact
# normal, 2-D and 3-D (the rim inferred from both)
@pytest.mark.parametrize("case", ["tri6c", "tet10c", "box-2d", "box-3d"])
def test_the_normal_part_of_the_profile_is_ignored(case):
    gen = torch.Generator().manual_seed(415)
    if case.startswith("box"):
        D = int(case[-2])
        mesh, Q, b0 = R.box_grid(D, (4, 3) if D == 2 else (2,), (1.0, 0.7) if D == 2 else (1.0, 0.7, 0.5), seed=416)
        facets, _, _ = R.guide_facets(mesh, 1.0, axis=0, frame=(Q, b0))
        V = FS(mesh, "N1curl", 1)
        e = smooth_mode(D, 417)
        n0 = -Q[:, 0]                                                       # the outward normal of y_0 = 0
        p1 = WP(n1_volume(V), facets, e)
        p2 = WP(n1_volume(V), facets, lambda x: e(x) + (torch.sin(3 * x[..., 1]) + 1.5)[..., None] * n0.to(x))
        geo = R.facet_geometry(mesh, facets, R.library_facet_rule(D, 2))
        close(geo["normal"], n0.expand_as(geo["normal"]), atol=1e-14, what="control: the normal of the port")
    else:
        mesh = R.fixture(case)
        D = dim(case)
        V = space(case, "N1curl", 1)
        facets = mesh.entities.side_set_facets("boundary_part").cpu()
        geo = R.facet_geometry(mesh, facets, R.library_facet_rule(D, 2))
        x, nrm = geo["x"], geo["normal"]
        e1 = smooth_mode(D, 418)(x)
        e2 = e1 + (torch.sin(3 * x[..., 0]) + 1.5)[..., None] * nrm
        p1, p2 = WP(n1_volume(V), facets, e1, dirichlet=False), WP(n1_volume(V), facets, e2, dirichlet=False)
        close(p1.x, x, what="control: the port's points are my facet points", **TIGHT)
        assert float((e2 - e1).abs().max()) > 0.5, "control: a large normal part"
    close(p2.vector, p1.vector, what="vector with a normal part", **TIGHT)
    close(p2.norm, p1.norm, what="norm with a normal part", **TIGHT)
    close(p2.profile_norm, p1.profile_norm, what="profile_norm with a normal part", **TIGHT)
    assert torch.equal(p2.dirichlet, p1.dirichlet)
    close(p2.source(0.3 + 2j, 0.7), p1.source(0.3 + 2j, 0.7), what="source with a normal part", **TIGHT)
    E = complex_vector(gen, 3, V.n_dofs)
    close(p2.amplitude(E), p1.amplitude(E), what="amplitude with a normal part", **TIGHT)


# ======================================================================================
# test 4: matrix and source
# ======================================================================================
def as_value(g):
    return g.item() if isinstance(g, (torch.Tensor, np.generic)) else g


# catches (2.2, item 10.4, test 4): matrix and source that are not the stated products (source without the factor 2,
# the amplitude ignored, gamma conjugated), matrix(gamma, like=K) on cloned index tensors (its layout_signature then
# differs from K's), the weak promotion of 0-d tensors (a float64 0-d tensor on a float32 port gives float64 by the
# strong rule of item 10.4, a complex128 one complex128), Python numbers not counted in the port's precision (a
# Python complex on a float32 port gives complex64, a float or int float32; NumPy scalars count as Python numbers,
# item 11.4), gradients with respect to gamma and amplitude lost or wrong; bools (also NumPy's), strings and None
# (TypeError) and non-0-d tensors (ValueError) accepted
@pytest.mark.parametrize("name", ["tri", "tet"])
def test_matrix_and_source(name):
    mesh = R.fixture(name)
    D = dim(name)
    V = space(name, "N1curl", 1)
    vol = n1_volume(V)
    K = vol()
    port = WP(vol, "boundary_part", smooth_mode(D, 421))
    T, c = port.operator(like=K), port.vector
    T_own = R.dense(port.operator())
    c64, c128 = torch.float64, torch.complex128
    cases = [(2.5, c64), (3, c64), (1.5 - 0.7j, c128), (torch.tensor(0.4 + 2j, dtype=c128), c128),
             (torch.tensor(1.25, dtype=c64), c64), (torch.tensor(1.25, dtype=torch.float32), c64),
             (torch.tensor(0.5 - 1j, dtype=torch.complex64), c128),
             (np.float32(1.25), c64), (np.int64(2), c64), (np.complex64(0.5 - 1j), c128)]     # item 11.4
    for gamma, dtype in cases:
        g = as_value(gamma)
        B = port.matrix(gamma, like=K)
        assert B.values.dtype == dtype, (gamma, B.values.dtype)
        assert B.row_indices is K.row_indices and B.col_indices is K.col_indices, "not the index tensors of K"
        assert B.layout_signature == K.layout_signature
        close(B.values, g * T.values.to(dtype), what="matrix(%r, like=K)" % (gamma,), **TIGHT)
        B0 = port.matrix(gamma)
        assert B0.values.dtype == dtype
        close(R.dense(B0), g * T_own.to(dtype), what="matrix(%r)" % (gamma,), **TIGHT)
        s = port.source(gamma)
        assert s.dtype == dtype and tuple(s.shape) == (V.n_dofs,)
        close(s, 2 * g * c.to(dtype), what="source(%r)" % (gamma,), **TIGHT)
        for amplitude in (0.3, 0.3 - 0.2j, torch.tensor(-1.5, dtype=c64)):
            a = as_value(amplitude)
            close(port.source(gamma, amplitude), 2 * g * a * c.to(c128), what="source(%r, %r)" % (gamma, amplitude),
                  **TIGHT)
    close(port.source(1.0, amplitude=0.25), 0.5 * c, what="amplitude by keyword", **TIGHT)
    gen = torch.Generator().manual_seed(422)
    w = complex_vector(gen, V.n_dofs)
    g = torch.tensor(0.3 + 1.2j, dtype=c128, requires_grad=True)
    a = torch.tensor(0.7, dtype=c64, requires_grad=True)
    loss = (w * port.source(g, a)).sum().real                     # Re(2 a g W), W = w . c
    gg, ga = torch.autograd.grad(loss, (g, a))
    W = complex((w * c).sum())
    close(gg, torch.tensor((2 * 0.7 * W).conjugate(), dtype=c128), what="d/d gamma of the source (conjugate Wirtinger)",
          **TIGHT)
    close(ga, torch.tensor((2 * complex(g.detach()) * W).real, dtype=c64), what="d/d amplitude of the source", **TIGHT)
    v = complex_vector(gen, K.values.shape[0])
    gm, = torch.autograd.grad((v * port.matrix(g, like=K).values).sum().real, g)
    close(gm, (v * T.values).sum().conj(), what="d/d gamma of the matrix", **TIGHT)
    for bad in (True, False, torch.tensor(True), np.bool_(True), "1.0", None):
        with pytest.raises(TypeError):
            port.matrix(bad, like=K)
        with pytest.raises(TypeError):
            port.source(bad)
        with pytest.raises(TypeError):
            port.source(1.0, bad)
    for bad in (torch.ones(2, dtype=c64), torch.ones(1, dtype=c64), torch.ones(1, 1, dtype=c128)):
        with pytest.raises(ValueError):
            port.matrix(bad)
        with pytest.raises(ValueError):
            port.source(bad)
        with pytest.raises(ValueError):
            port.source(1.0, bad)


# catches (items 10.4, 11.4): the dtype rule on a float32 port -- weak promotion of 0-d tensors (a float64 or
# complex128 0-d tensor must give float64 / complex128), Python numbers taken in double precision (a Python float or
# int must give float32, a Python complex complex64), NumPy scalars counted with their own dtype (np.float64 must give
# float32 like a Python float), mixed gamma and amplitude
@pytest.mark.parametrize("name", ["tri", "tet"])
def test_matrix_and_source_on_a_float32_port(name):
    D = dim(name)
    V = space(name, "N1curl", 1)
    vol = n1_volume(V)
    vol.float()
    port = WP(vol, "boundary_part", smooth_mode(D, 423))
    assert port.dtype == torch.float32 and port.vector.dtype == torch.float32 and port.norm.dtype == torch.float32
    f32, f64, c64, c128 = torch.float32, torch.float64, torch.complex64, torch.complex128
    cases = [(2.5, f32), (3, f32), (1.5 - 0.5j, c64), (torch.tensor(2.0, dtype=f64), f64),
             (torch.tensor(1j, dtype=c128), c128), (torch.tensor(2.0, dtype=f32), f32), (torch.tensor(1j, dtype=c64), c64),
             (np.float64(2.5), f32), (np.float32(2.5), f32), (np.int64(3), f32), (np.complex128(1.5 - 0.5j), c64)]
    for gamma, dtype in cases:
        assert port.matrix(gamma).values.dtype == dtype, (gamma, port.matrix(gamma).values.dtype)
        assert port.source(gamma).dtype == dtype, (gamma, port.source(gamma).dtype)
    assert port.source(1.5 - 0.5j, torch.tensor(2.0, dtype=f64)).dtype == c128
    assert port.source(2.0, 1j).dtype == c64
    assert port.source(torch.tensor(2.0, dtype=f64), 3.0).dtype == f64
    close(port.source(torch.tensor(2.0, dtype=f64)), 4.0 * port.vector.double(), what="float64 0-d on a float32 port",
          rtol=1e-12, atol=1e-12)


# ======================================================================================
# test 4: amplitude
# ======================================================================================
# catches (2.2, item 10.10, test 4, unit 8.0): an amplitude that conjugates E (vdot), that is not normalised by the
# norm of the launched discrete mode (the analytic norm, or the integral of |e|^2 of the full profile: the profile
# has a normal part here), that reads E at DOFs outside the port's free ones (the Dirichlet DOFs given here carry
# random values of E), that is not linear in complex combinations, that does not batch over leading axes, that
# promotes otherwise than promote_types(E.dtype, c.dtype) (also on a float32 port), that accepts integer, bool,
# non-tensor, 0-d or wrongly sized E (TypeError / ValueError)
@pytest.mark.parametrize("name", ["tri6c", "tet"])
def test_amplitude(name):
    mesh = R.fixture(name)
    D = dim(name)
    V = space(name, "N1curl", 1)
    facets = mesh.entities.side_set_facets("boundary_part").cpu()
    mode = smooth_mode(D, 424)
    on_port = V.boundary_dofs(facets)
    given = torch.zeros(V.n_dofs, dtype=torch.bool)
    given[torch.nonzero(on_port).reshape(-1)[::4]] = True                 # every fourth DOF of the port Dirichlet
    port = WP(n1_volume(V), facets, mode, dirichlet=given)
    assert torch.equal(port.dirichlet, given)
    free = on_port & ~given
    c_ref, m_ref = R.port_reference(mesh, V.cell_dofs, V.n_dofs, facets, mode)
    mP_ref = R.projection_norm(hand_tangential_mass(V, facets)(), c_ref, free)
    cF_ref = torch.where(free, c_ref, torch.zeros_like(c_ref))
    gen = torch.Generator().manual_seed(425)
    N = V.n_dofs
    E = complex_vector(gen, N)
    a = port.amplitude(E)
    assert a.dtype == torch.complex128 and a.dim() == 0
    close(a, (E @ cF_ref.to(E.dtype)) / mP_ref, what="(E_F . c_F) / m_P without conjugation", **TIGHT)
    assert abs(complex(a) - complex((E.conj() @ cF_ref.to(E.dtype)) / mP_ref)) > 1e-3 * abs(complex(a)), \
        "control: conjugation matters"
    assert abs(complex(a) - complex((E @ c_ref.to(E.dtype)) / mP_ref)) > 1e-3 * abs(complex(a)), \
        "control: the Dirichlet DOFs matter"
    assert abs(float(mP_ref) - float(m_ref)) > 1e-3 * float(m_ref), "control: m_P is not the analytic norm"
    E3 = complex_vector(gen, 3, 2, N)
    a3 = port.amplitude(E3)
    assert tuple(a3.shape) == (3, 2)
    close(a3, (E3 @ cF_ref.to(E3.dtype)) / mP_ref, what="batched amplitude", **TIGHT)
    E1, E2 = complex_vector(gen, N), complex_vector(gen, N)
    al, be = 0.3 - 1.1j, -2.0 + 0.5j
    close(port.amplitude(al * E1 + be * E2), al * port.amplitude(E1) + be * port.amplitude(E2), what="linearity", **TIGHT)
    Er = torch.randn(N, generator=gen, dtype=DT)
    for E_in, dtype in ((Er, DT), (Er.float(), DT), (Er.to(torch.complex64), torch.complex128)):
        assert port.amplitude(E_in).dtype == dtype, (E_in.dtype, port.amplitude(E_in).dtype)
    close(port.amplitude(Er.float()), (Er.float().double() @ cF_ref) / mP_ref, what="float32 E", **TIGHT)
    for bad in (Er.long(), Er > 0, Er.int(), Er.tolist()):
        with pytest.raises(TypeError):
            port.amplitude(bad)
    for bad in (torch.tensor(1.0, dtype=DT), torch.ones(N + 1, dtype=DT), torch.ones(N - 1, dtype=DT),
                torch.ones(N, 2, dtype=DT)):
        with pytest.raises(ValueError):
            port.amplitude(bad)
    vol32 = n1_volume(V)
    vol32.float()
    p32 = WP(vol32, facets, mode)
    for E_in, dtype in ((Er, DT), (Er.float(), torch.float32), (E, torch.complex128), (E.to(torch.complex64),
                                                                                       torch.complex64)):
        assert p32.amplitude(E_in).dtype == dtype, (E_in.dtype, p32.amplitude(E_in).dtype)


def box_guide(m, lengths, seed):
    """A rotated box guide [0, L] x [0, a] x [0, b] (frame y = Q^T (x - b0)) with m cubes per direction: mesh, its
    N1curl space, the frame, and the facets of the port y_0 = 0, of the port y_0 = L and of the walls."""
    mesh, Q, b0 = R.box_grid(3, (m,), lengths, seed=seed)
    p1, p2, walls = R.guide_facets(mesh, lengths[0], axis=0, frame=(Q, b0))
    return mesh, FS(mesh, "N1curl", 1), Q, b0, p1, p2, walls


# catches (2.2, test 4): a read-out that does not measure the modal amplitude -- the amplitude of V.interpolate(TE10)
# must tend to 1, and the TE10 amplitude of an interpolated TE20 or TE01 profile to 0 (the modes are orthogonal on
# the cross-section), on a rotated box whose port is not aligned with the axes; each error at m = 4 cubes per
# direction is at most half the one at m = 2 (rate >= 1) and below 0.12 (measured with my mock, job 4071741:
# |1 - a(TE10)| 1.28e-1 -> 3.4e-2, |a(TE01)| 1.23e-1 -> 2.9e-2, rates 1.9 and 2.1; |a(TE20)| 4e-16 and 5e-17: zero
# by the symmetry of these grids, so only the round-off bound applies to it)
def test_amplitude_of_interpolated_modes():
    lengths = (0.6, 1.0, 0.7)
    errors = []
    for m in (2, 4):
        mesh, V, Q, b0, port1, _, _ = box_guide(m, lengths, seed=430 + m)
        u, v = Q[:, 1] * lengths[1], Q[:, 2] * lengths[2]
        te10, te20, te01 = (R.te_profile(mm, nn, b0, u, v)[0] for mm, nn in ((1, 0), (2, 0), (0, 1)))
        port = WP(n1_volume(V), port1, te10)
        errors.append([abs(complex(port.amplitude(V.interpolate(te10))) - 1.0),
                       abs(complex(port.amplitude(V.interpolate(te20)))),
                       abs(complex(port.amplitude(V.interpolate(te01))))])
    print("[measure] amplitude errors of interpolated modes, m = 2, 4: %s" % errors)
    for k, what in enumerate(("1 - a(TE10)", "a(TE20)", "a(TE01)")):
        assert errors[1][k] <= max(0.5 * errors[0][k], 1e-12), "%s: %s" % (what, errors)
        assert errors[1][k] < 0.12, "%s: %s" % (what, errors)


# ======================================================================================
# test 4: several fields, names, offsets
# ======================================================================================
DECLARATIONS = {
    "E after p": ([("p", "q", "Lagrange"), ("E", "F", "N1curl")], "E"),
    "e / f": ([("e", "f", "N1curl")], None),
    "f / e": ([("f", "e", "N1curl")], None),
    "gamma / g": ([("gamma", "g", "N1curl")], None),
    "g / gamma, e / f": ([("g", "gamma", "Lagrange"), ("e", "f", "N1curl")], "e"),
    "test name n": ([("phi", "n", "Lagrange"), ("E", "F", "N1curl")], "E"),
}


def volume_for(decl):
    """A volume assembler class with the declared fields and the integrand sum of (trial * test) of every field."""
    args = ", ".join("%s, %s" % (tr, te) for tr, te, _ in decl)
    body = " + ".join("(%s * %s).sum()" % (tr, te) for tr, te, _ in decl)
    namespace = {}
    exec("def forward(self, %s):\n    return %s\n" % (args, body), namespace)
    return R.form_class([R.sfield(tr, te) for tr, te, _ in decl], forward=namespace["forward"])


# catches (2.2, item 10.2, test 4): the port's field at a wrong offset in a two-field layout (the H(curl) field
# second), internal names that collide with the fields of asm (a data key or test name e, f, g or gamma, a matrix
# assembled with scalar_data gamma, a test name n of another field of a volume assembler, which a facet assembler
# built with the same test names rejects), n_dofs of the field instead of the layout: vector, norms, operator,
# matrix, source and amplitude against my reference placed at the field's offset (norm and amplitude with every
# DOF on the closure of the port's facets free, dirichlet=False)
@pytest.mark.parametrize("case", list(DECLARATIONS))
@pytest.mark.parametrize("name", ["tri", "tet"])
def test_fields_names_and_offsets(case, name):
    decl, field = DECLARATIONS[case]
    mesh = R.fixture(name)
    D = dim(name)
    spaces = {tr: space(name, family, 1) for tr, _, family in decl}
    vol = volume_for(decl).from_spaces(spaces)
    K = vol()
    mode = smooth_mode(D, 440)
    port = WP(vol, "boundary_part", mode, dirichlet=False) if field is None else \
        WP(vol, "boundary_part", mode, field=field, dirichlet=False)
    pf = field or decl[0][0]
    Vp = spaces[pf]
    off, N = vol.layout.offsets[pf], vol.layout.n_dofs
    facets = mesh.entities.side_set_facets("boundary_part").cpu()
    c_ref, m_ref = R.port_reference(mesh, Vp.cell_dofs, Vp.n_dofs, facets, mode)
    full = torch.zeros(N, dtype=DT)
    full[off:off + Vp.n_dofs] = c_ref
    assert port.n_dofs == N and tuple(port.vector.shape) == (N,)
    close(port.vector, full, what="vector at offset %d" % off, **TIGHT)
    close(port.profile_norm, m_ref, what="profile_norm", **TIGHT)
    T_ref = R.dense(hand_tangential_mass(Vp, facets)())
    free = Vp.boundary_dofs(facets)
    mP_ref = R.projection_norm(T_ref, c_ref, free)
    close(port.norm, mP_ref, what="norm", **TIGHT)
    block = torch.zeros(N, N, dtype=DT)
    block[off:off + Vp.n_dofs, off:off + Vp.n_dofs] = T_ref
    close(R.dense(port.operator(like=K)), block, what="operator(like=K) at the offset", **TIGHT)
    close(R.dense(port.operator()), block, what="operator() at the offset", **TIGHT)
    close(R.dense(port.matrix(2j, like=K)), 2j * block, what="matrix(2j, like=K)", **TIGHT)
    close(port.source(1j), 2j * full, what="source(1j)", **TIGHT)
    E = complex_vector(torch.Generator().manual_seed(441), N)
    close(port.amplitude(E), (E[off:off + Vp.n_dofs][free] @ c_ref[free].to(E.dtype)) / mP_ref, what="amplitude",
          **TIGHT)


# catches (item 10.12): a port that only accepts SpaceAssembler, or that takes the facets (or the quadrature order)
# of a facet assembler instead of its own: WavePort on a SpaceFacetAssembler over other facets equals the port on
# the volume assembler and my reference
@pytest.mark.parametrize("name", ["tri6c", "tet"])
def test_a_port_on_a_facet_assembler(name):
    mesh = R.fixture(name)
    D = dim(name)
    V = space(name, "N1curl", 1)
    mode = smooth_mode(D, 442)
    others = mesh.entities.boundary_facets.cpu()[:3]
    bnd = R.facet_form_class([R.sfield("E", "F")], forward=lambda self, E, F: (E * F).sum()).from_spaces(
        {"E": V}, facets=others, quadrature_order=5)
    pb, pv = WP(bnd, "boundary_part", mode), WP(n1_volume(V), "boundary_part", mode)
    facets = mesh.entities.side_set_facets("boundary_part").cpu()
    c_ref, m_ref = R.port_reference(mesh, V.cell_dofs, V.n_dofs, facets, mode)
    assert torch.equal(pb.facets.cpu(), facets)
    close(pb.vector, c_ref, what="vector of a port on a facet assembler", **TIGHT)
    close(pb.profile_norm, m_ref, what="profile_norm", **TIGHT)
    close(pb.norm, pv.norm, what="norm", **TIGHT)
    assert torch.equal(pb.dirichlet, pv.dirichlet)
    close(R.dense(pb.operator()), R.dense(pv.operator()), what="operator", **TIGHT)


# ======================================================================================
# test 4 and item 10.5: tensor modes, callables, update_points, attributes, quadrature order
# ======================================================================================
# catches (2.2, items 10.5, 11.3): a tensor mode not used at the port's points (or not converted to the port's
# precision), a callable mode returning float32 on a float64 port not converted (tangential of a float64 normal and a
# float32 profile raises), a tensor mode that is required to be the port's dtype, a profile given as a NumPy array or
# a nested list rejected (item 11.3: they are converted); against my reference with the given values (rtol 1e-6 for
# the float32-rounded callable -- my points and the port's agree to round-off only -- and for the list); tensor
# profiles with dirichlet=False (unit 8.0: a tensor cannot be evaluated on the rim of a 3-D port)
@pytest.mark.parametrize("name", ["tri6c", "tet"])
def test_tensor_modes_and_float32_callables(name):
    mesh = R.fixture(name)
    D = dim(name)
    V = space(name, "N1curl", 1)
    facets = shuffled_side(mesh, 443)
    geo = R.facet_geometry(mesh, facets, R.library_facet_rule(D, 2))
    gen = torch.Generator().manual_seed(444)
    e_t = torch.randn(geo["x"].shape, generator=gen, dtype=DT)
    for given in (e_t, e_t.float()):
        port = WP(n1_volume(V), facets, given, dirichlet=False)
        c_ref, m_ref = R.port_reference(mesh, V.cell_dofs, V.n_dofs, facets, given.double())
        assert port.vector.dtype == DT
        close(port.vector, c_ref, what="tensor mode %s" % given.dtype, **TIGHT)
        close(port.profile_norm, m_ref, what="profile_norm, tensor mode %s" % given.dtype, **TIGHT)
    c_ref, m_ref = R.port_reference(mesh, V.cell_dofs, V.n_dofs, facets, e_t)
    port = WP(n1_volume(V), facets, e_t.numpy(), dirichlet=False)  # item 11.3: a NumPy array is converted
    assert port.vector.dtype == DT
    close(port.vector, c_ref, what="a NumPy float64 profile", **TIGHT)
    close(port.profile_norm, m_ref, what="profile_norm, a NumPy float64 profile", **TIGHT)
    port = WP(n1_volume(V), facets, e_t.tolist(), dirichlet=False)  # item 11.3: a nested list is converted (its
    assert port.vector.dtype == DT                                  # precision on the way is not specified: 1e-6)
    close(port.vector, c_ref, rtol=1e-6, atol=1e-7, what="a nested-list profile")
    close(port.profile_norm, m_ref, rtol=1e-6, atol=1e-7, what="profile_norm, a nested-list profile")
    mode = smooth_mode(D, 445)
    port = WP(n1_volume(V), facets, lambda x: mode(x).float())
    c_ref, m_ref = R.port_reference(mesh, V.cell_dofs, V.n_dofs, facets, lambda x: mode(x).float().double())
    assert port.vector.dtype == DT and port.norm.dtype == DT and port.profile_norm.dtype == DT
    close(port.vector, c_ref, rtol=1e-6, atol=1e-7, what="callable returning float32")
    close(port.profile_norm, m_ref, rtol=1e-6, atol=1e-7, what="profile_norm, callable returning float32")


def moved_points(mesh, amplitude=0.04):
    return R.warp(mesh.points.detach().cpu().to(DT), amplitude)


# catches (2.2, item 10.5, test 4): update_points that leaves vector, norm or the operator at the old geometry (also
# one of several private assemblers), that does not re-evaluate a callable mode at the new points, that drops a
# tensor mode or does not cast it to a new precision, points=None that ignores an in-place change of mesh.points,
# attributes x / normal / FxW that are snapshots; update_points returns None; against my reference at the new points
# (profile_norm, and norm against my dense c_F^T T_FF^-1 c_F there with every port DOF free, dirichlet=False)
@pytest.mark.parametrize("name", ["tri6c", "tet"])
def test_update_points(name):
    mesh = R.fresh(name)                         # its points are changed in place below
    D = dim(name)
    V = FS(mesh, "N1curl", 1)
    vol = n1_volume(V)
    facets = shuffled_side(mesh, 446)
    free = V.boundary_dofs(facets)
    mode = smooth_mode(D, 447)
    geo0 = R.facet_geometry(mesh, facets, R.library_facet_rule(D, 2))
    e_t = mode(geo0["x"])
    port, tport, cport = (WP(vol, facets, mode, dirichlet=False), WP(vol, facets, e_t, dirichlet=False),
                          WP(vol, facets, mode, dirichlet=False))
    p1 = moved_points(mesh)
    assert port.update_points(p1) is None
    c_ref, m_ref = R.port_reference(mesh, V.cell_dofs, V.n_dofs, facets, mode, points=p1)
    close(port.vector, c_ref, what="vector after update_points (callable re-evaluated)", **TIGHT)
    close(port.profile_norm, m_ref, what="profile_norm after update_points", **TIGHT)
    hand = hand_tangential_mass(V, facets)
    close(port.norm, R.projection_norm(hand(points=p1), c_ref, free), what="norm after update_points", **TIGHT)
    c_old, _ = R.port_reference(mesh, V.cell_dofs, V.n_dofs, facets, mode)
    assert float((c_ref - c_old).abs().max()) > 1e-3 * float(c_old.abs().max()), "control: the points matter"
    geo1 = R.facet_geometry(mesh, facets, R.library_facet_rule(D, 2), points=p1)
    close(port.x, geo1["x"], what="port.x follows", **TIGHT)
    close(port.normal, geo1["normal"], what="port.normal follows", **TIGHT)
    close(port.FxW, geo1["FxW"], what="port.FxW follows", **TIGHT)
    close(R.dense(port.operator()), R.dense(hand(points=p1)), what="operator() after update_points", **TIGHT)
    tport.update_points(p1)
    c_t, m_t = R.port_reference(mesh, V.cell_dofs, V.n_dofs, facets, e_t, points=p1)
    close(tport.vector, c_t, what="a tensor mode is kept", **TIGHT)
    close(tport.profile_norm, m_t, what="profile_norm, tensor mode", **TIGHT)
    tport.update_points(p1.float())
    assert tport.dtype == torch.float32 and tport.vector.dtype == torch.float32 and tport.norm.dtype == torch.float32
    assert tport.profile_norm.dtype == torch.float32
    close(tport.vector, c_t, rtol=1e-4, atol=1e-5, what="a tensor mode cast to float32")
    p2 = moved_points(mesh, amplitude=-0.03)
    with torch.no_grad():
        mesh.points.copy_(p2.to(mesh.points.dtype))
    assert cport.update_points() is None
    c2, m2 = R.port_reference(mesh, V.cell_dofs, V.n_dofs, facets, mode)
    close(cport.vector, c2, what="update_points() after an in-place change of mesh.points", **TIGHT)
    close(cport.profile_norm, m2, what="profile_norm after an in-place change", **TIGHT)
    close(cport.norm, R.projection_norm(hand_tangential_mass(V, facets)(), c2, free),
          what="norm after an in-place change", **TIGHT)
    close(R.dense(cport.operator()), R.dense(hand_tangential_mass(V, facets)()),
          what="operator() after an in-place change", **TIGHT)
    top = float(mesh.points[:, 0].max()) + 1.0
    cut = WP(vol, facets, lambda x: mode(x) * (x[..., :1] < top).to(x))
    with pytest.raises(ValueError):                   # item 10.5: the norm is checked again at the new points
        cut.update_points(mesh.points.detach() + 2.0 * (top - float(mesh.points[:, 0].min())))


# catches (2.2): a port that is an nn.Module or that follows later update_points or casts of asm (it takes the
# geometry and precision of asm at construction only; "build a new port, or call port.update_points")
@pytest.mark.parametrize("name", ["tri6c", "tet"])
def test_the_port_does_not_follow_its_assembler(name):
    mesh = R.fixture(name)
    D = dim(name)
    V = space(name, "N1curl", 1)
    vol = n1_volume(V)
    port = WP(vol, "boundary_part", smooth_mode(D, 455))
    assert not isinstance(port, torch.nn.Module)
    x0, c0, T0 = port.x.clone(), port.vector.clone(), R.dense(port.operator())
    vol.update_points(moved_points(mesh))
    vol.float()
    assert port.dtype == DT and port.vector.dtype == DT
    close(port.x, x0, rtol=1e-14, atol=1e-14, what="port.x after asm.update_points and asm.float()")
    close(port.vector, c0, rtol=1e-14, atol=1e-14, what="port.vector after asm.update_points and asm.float()")
    close(R.dense(port.operator()), T0, rtol=1e-14, atol=1e-14, what="operator() after asm.update_points and asm.float()")


# catches (2.2, items 10.5, 10.12, unit 8.0): vector or norm detached from the points (computed under no_grad or from
# detached geometry), the mode evaluated at detached points; gradients of the norm (of the launched discrete mode,
# through the face solve) and of w . vector with respect to the points against central finite differences of the
# port itself (update_points at p +- h d, h = 1e-6: measured agreement 1e-9 relative, tolerance 1e-6)
@pytest.mark.parametrize("name", ["tri6c", "tet"])
def test_gradients_with_respect_to_the_points(name):
    mesh = R.fixture(name)
    D = dim(name)
    V = space(name, "N1curl", 1)
    port = WP(n1_volume(V), "boundary_part", smooth_mode(D, 448))
    gen = torch.Generator().manual_seed(449)
    p0 = mesh.points.detach().clone().to(DT)
    d = torch.randn(p0.shape, generator=gen, dtype=DT)
    w = torch.randn(V.n_dofs, generator=gen, dtype=DT)
    p = p0.clone().requires_grad_(True)
    port.update_points(p)
    gn, = torch.autograd.grad(port.norm, p, retain_graph=True)
    gv, = torch.autograd.grad((w * port.vector).sum(), p)
    h = 1e-6

    def at(q):
        port.update_points(q)
        return float(port.norm), float((w * port.vector).sum())
    (np_, vp), (nm, vm) = at(p0 + h * d), at(p0 - h * d)
    fd_n, fd_v = (np_ - nm) / (2 * h), (vp - vm) / (2 * h)
    print("[measure] gradients with respect to the points (%s): norm %r vs %r, vector %r vs %r" % (
        name, float((gn * d).sum()), fd_n, float((gv * d).sum()), fd_v))
    assert abs(fd_n) > 1e-3 and abs(fd_v) > 1e-3, "control: the points matter (%g, %g)" % (fd_n, fd_v)
    close((gn * d).sum(), torch.tensor(fd_n, dtype=DT), rtol=1e-6, atol=1e-8, what="d norm / d points")
    close((gv * d).sum(), torch.tensor(fd_v, dtype=DT), rtol=1e-6, atol=1e-8, what="d (w . vector) / d points")


# catches (2.2, items 10.12, 11.8): the port's facet rule taken from asm (whose order is 5 here) instead of the facet
# assembler's default, or that default taken over the port's field only: max(1, 2 max degree) over all fields of asm
# is 2 for a single lowest-order N1curl field and 4 next to a P2 Lagrange field; an explicit quadrature_order
# ignored: the number of points and the values against my reference at the right order
@pytest.mark.parametrize("name", ["tri6c", "tet"])
def test_quadrature_order(name):
    mesh = R.fixture(name)
    D = dim(name)
    V = space(name, "N1curl", 1)
    vol = n1_volume(V, quadrature_order=5)
    facets = mesh.entities.side_set_facets("boundary_part").cpu()
    mode = smooth_mode(D, 450)
    sizes = {k: len(R.library_facet_rule(D, k)[1]) for k in (2, 4, 5)}
    assert sizes[2] != sizes[5] and sizes[2] != sizes[4], "control: the rules differ"
    for kwargs, order in ((dict(), 2), (dict(quadrature_order=4), 4)):
        port = WP(vol, facets, mode, **kwargs)
        assert port.x.shape[1] == sizes[order], (kwargs, tuple(port.x.shape))
        c_ref, m_ref = R.port_reference(mesh, V.cell_dofs, V.n_dofs, facets, mode, order=order)
        close(port.vector, c_ref, what="vector at order %d" % order, **TIGHT)
        close(port.profile_norm, m_ref, what="profile_norm at order %d" % order, **TIGHT)
    VP = space(name, "Lagrange", 2)
    two = volume_for([("p", "q", "Lagrange"), ("E", "F", "N1curl")]).from_spaces({"p": VP, "E": V}, quadrature_order=2)
    port = WP(two, facets, mode, field="E")
    assert port.x.shape[1] == sizes[4], "item 11.8: the default over all fields of asm (P2 next to N1curl: 4)"
    c_ref, m_ref = R.port_reference(mesh, V.cell_dofs, V.n_dofs, facets, mode, order=4)
    off = two.layout.offsets["E"]
    close(port.vector[off:], c_ref, what="vector at order 4 next to a P2 field", **TIGHT)
    close(port.profile_norm, m_ref, what="profile_norm at order 4 next to a P2 field", **TIGHT)


# catches (item 10.5): attributes that are not those of the private facet assembler -- facets not in the given order
# or not long, x / normal / FxW not my facet geometry, device, dtype not the real dtype of the points (float32 after
# a cast of asm), n_dofs of the port's field instead of the whole layout (two fields)
@pytest.mark.parametrize("name", ["tri6c", "tet"])
def test_attributes(name):
    mesh = R.fixture(name)
    D = dim(name)
    VP, VE = space(name, "Lagrange", 1), space(name, "N1curl", 1)
    vol = volume_for([("p", "q", "Lagrange"), ("E", "F", "N1curl")]).from_spaces({"p": VP, "E": VE})
    facets = shuffled_side(mesh, 451)
    port = WP(vol, facets, smooth_mode(D, 452), field="E")
    assert port.facets.dtype == torch.long and torch.equal(port.facets.cpu(), facets)
    geo = R.facet_geometry(mesh, facets, R.library_facet_rule(D, 2))
    close(port.x, geo["x"], what="x", **TIGHT)
    close(port.normal, geo["normal"], what="normal", **TIGHT)
    close(port.FxW, geo["FxW"], what="FxW", **TIGHT)
    assert port.device.type == "cpu" and port.dtype == DT
    assert port.n_dofs == vol.layout.n_dofs == VP.n_dofs + VE.n_dofs
    vol.float()
    p32 = WP(vol, facets, smooth_mode(D, 452), field="E")
    assert p32.dtype == torch.float32 and p32.x.dtype == torch.float32 and p32.normal.dtype == torch.float32
    assert p32.vector.dtype == torch.float32 and p32.n_dofs == vol.layout.n_dofs


# ======================================================================================
# errors
# ======================================================================================
# catches (2.2, items 10.2, 10.5, 10.10, 11.2, 11.3, test 4): the error types of the design -- a non-assembler
# (TypeError), several fields without field= (ValueError), an unknown field (KeyError), a field that is not H(curl)
# (RT, Lagrange) or a Lagrange field with components = D (ValueError), a trial name n (ValueError, item 10.2), a
# complex profile (TypeError, tensor and callable), an integer or boolean profile (TypeError: tensor, NumPy array,
# list, callable), a profile of the wrong shape (ValueError, tensor and callable), a zero profile and profiles normal
# to the port (ValueError by the rule |norm| <= eps sum |FxW| |e|^2 of item 11.2: on an axis-aligned port n x e is
# exactly zero, on a rotated or curved one of round-off size, which an exact-zero check lets through), an empty
# facet selection (ValueError), interior facets (ValueError), an unknown side set (KeyError), a floating selector
# (TypeError)
@pytest.mark.parametrize("name", ["tri", "tet"])
def test_errors(name):
    mesh = R.fixture(name)
    D = dim(name)
    VE, VP = space(name, "N1curl", 1), space(name, "Lagrange", 1)
    vol = n1_volume(VE)
    mode = smooth_mode(D, 453)
    with pytest.raises(TypeError):
        WP(VE, "boundary_part", mode)
    with pytest.raises(TypeError):
        WP(mesh, "boundary_part", mode)
    two = volume_for([("p", "q", "Lagrange"), ("E", "F", "N1curl")]).from_spaces({"p": VP, "E": VE})
    with pytest.raises(ValueError):
        WP(two, "boundary_part", mode)
    with pytest.raises(KeyError):
        WP(two, "boundary_part", mode, field="G")
    with pytest.raises(KeyError):
        WP(two, "boundary_part", mode, field="F")            # a test name is not a field's name
    with pytest.raises(ValueError):
        WP(two, "boundary_part", mode, field="p")
    for family in ("RT", "Lagrange"):
        with pytest.raises(ValueError):
            WP(n1_volume(space(name, family, 1)), "boundary_part", mode)
    vec = R.form_class([R.sfield("u", "v", components=D)], forward=lambda self, u, v: (u * v).sum()).from_spaces({"u": VP})
    with pytest.raises(ValueError):
        WP(vec, "boundary_part", mode)
    trial_n = volume_for([("n", "m", "Lagrange"), ("E", "F", "N1curl")]).from_spaces({"n": VP, "E": VE})
    with pytest.raises(ValueError):
        WP(trial_n, "boundary_part", mode, field="E")
    facets = mesh.entities.side_set_facets("boundary_part").cpu()
    geo = R.facet_geometry(mesh, facets, R.library_facet_rule(D, 2))
    x = geo["x"]
    with pytest.raises(TypeError):
        WP(vol, facets, mode(x) + 0j)
    with pytest.raises(TypeError):
        WP(vol, facets, lambda y: mode(y) * (1 + 1j))
    for bad in (mode(x)[:-1], mode(x)[:, :1], mode(x)[..., :1], mode(x).reshape(-1, D)):
        with pytest.raises(ValueError):
            WP(vol, facets, bad)
    with pytest.raises(ValueError):
        WP(vol, facets, lambda y: mode(y)[..., :1])
    with pytest.raises(ValueError):
        WP(vol, facets, torch.zeros_like(x))
    with pytest.raises(ValueError):
        WP(vol, facets, lambda y: torch.zeros_like(y))
    with pytest.raises(ValueError):
        WP(vol, mesh.entities.interior_facets.cpu()[:2], mode)
    with pytest.raises(KeyError):
        WP(vol, "no such side set", mode)
    with pytest.raises(TypeError):
        WP(vol, facets.double(), mode)
    for empty in ([], torch.zeros(0, dtype=torch.long)):        # item 11.2: a port without facets
        with pytest.raises(ValueError):
            WP(vol, empty, mode)
    e_x = mode(x)
    for bad in (torch.ones(x.shape, dtype=torch.long), torch.ones(x.shape, dtype=torch.int32), e_x > 0,
                np.ones(tuple(x.shape), dtype=np.int64), np.ones(tuple(x.shape), dtype=bool),
                torch.ones(x.shape, dtype=torch.long).tolist()):                  # item 11.3: TypeError
        with pytest.raises(TypeError):
            WP(vol, facets, bad)
    with pytest.raises(TypeError):
        WP(vol, facets, lambda y: torch.ones(y.shape, dtype=torch.long, device=y.device))
    with pytest.raises(ValueError):                         # item 11.2: a profile normal to curved facets (my normal)
        WP(vol, facets, 1.5 * geo["normal"])
    box, Q, b0 = R.box_grid(D, (2, 2) if D == 2 else (1,), (1.0,) * D, seed=454, rotate=False)
    port_facets, _, _ = R.guide_facets(box, 1.0, axis=0, frame=(Q, b0))
    assert len(port_facets) > 0
    with pytest.raises(ValueError):                         # purely normal on an axis-aligned port: n x e = 0 exactly
        WP(n1_volume(FS(box, "N1curl", 1)), port_facets, lambda y: torch.stack(
            [torch.ones_like(y[..., 0])] + [torch.zeros_like(y[..., 0])] * (D - 1), -1))
    rbox, Qr, br = R.box_grid(D, (2, 2) if D == 2 else (1,), (1.0,) * D, seed=456, rotate=True)
    rport, _, _ = R.guide_facets(rbox, 1.0, axis=0, frame=(Qr, br))
    n0 = -Qr[:, 0]
    rvol = n1_volume(FS(rbox, "N1curl", 1))
    rgeo = R.facet_geometry(rbox, rport, R.library_facet_rule(D, 2))
    tangential_part = R.tangential(rgeo["normal"], n0.expand_as(rgeo["normal"]))
    assert float(tangential_part.abs().max()) < 1e-14, "control: a round-off tangential part on a rotated port"
    with pytest.raises(ValueError):                         # item 11.2: normal to a rotated port, round-off tangential
        WP(rvol, rport, lambda y: 2.0 * n0.to(y).expand(y.shape))


# ======================================================================================
# test 9: the 2-D parallel-plate guide; test 6 on a rotated box with the port object alone
# ======================================================================================
def port_solve(vol, S, M, ports, walls, k0, gamma):
    """A - k0^2 M + gamma (T1 + T2), source at port 1, tangential E zero on the walls; (S11, S21)."""
    p1, p2 = ports
    A = S - k0 ** 2 * M + p1.matrix(gamma, like=S) + p2.matrix(gamma, like=S)
    cond = Condenser(vol.layout.boundary_mask("E", selector=walls))
    A_, b_ = cond(A, p1.source(gamma))
    E = cond.recover(A_.solve(b_, method="lu"))
    return p1.amplitude(E) - 1, p2.amplitude(E)


# catches (test 9, 2.2, 3.1, 3.2): a port condition that does not absorb the TEM mode, a source without the factor 2
# or with the wrong sign, a read-out that is not the modal amplitude (2-D: the scalar tangential trace): the 2-D
# parallel-plate guide [0, 1] x [0, 0.5] (rotated, shuffled), PEC plates, the constant TEM profile normal to the
# plates, gamma = i k with k = 3; |S11| and |S21 - e^{-ikL}| decrease by at least a factor 2 from 8 x 4 to 16 x 8
# squares (measured with my mock, job 4071741: |S11| 1.34e-3 -> 3.4e-4, |S21 - e^{-ikL}| 5.9e-3 -> 1.47e-3, rates
# 1.97 and 2.01) and are below 2e-2 on the finer mesh (margin 13); |S11|^2 + |S21|^2 <= 1 + 1e-10; the WavePort
# pipeline equals my hand-made pipeline on the same mesh (the two assemble the same system along other paths)
def test_parallel_plate_guide_2d():
    k, L, a = 3.0, 1.0, 0.5
    errors = []
    for m in (1, 2):
        mesh, Q, b0 = R.box_grid(2, (8 * m, 4 * m), (L, a), seed=460 + m)
        V = FS(mesh, "N1curl", 1)
        vol = R.em("TimeHarmonicMaxwell").from_spaces({"E": V})
        S = vol(scalar_data={"mu_inv": 1.0, "eps": 1.0, "k0": 0.0})
        M = vol(func=R.em("VectorMass").forward, scalar_data={"c": 1.0})
        p1f, p2f, walls = R.guide_facets(mesh, L, axis=0, frame=(Q, b0))

        def mode(x):
            return Q[:, 1].to(x).expand(x.shape)
        ports = (WP(vol, p1f, mode), WP(vol, p2f, mode))
        S11, S21 = port_solve(vol, S, M, ports, walls, k, 1j * k)
        H11, H21 = R.two_port_hand_made(mesh, p1f, p2f, walls, mode, [k], [1j * k])
        print("[measure] parallel plate, m = %d: WavePort vs hand-made %.3e" % (
            m, float((torch.stack([S11, S21]) - torch.stack([H11[0], H21[0]])).abs().max())))
        close(torch.stack([S11, S21]), torch.stack([H11[0], H21[0]]), rtol=1e-10, atol=1e-10,
              what="WavePort pipeline vs hand-made, m = %d" % m)
        assert float(R.power(S11, S21)) <= 1 + 1e-10
        errors.append((abs(complex(S11)), abs(complex(S21) - complex(np.exp(-1j * k * L)))))
    rates = [R.rate(errors[0][i], errors[1][i]) for i in range(2)]
    print("[measure] parallel plate: errors %s, rates %s" % (errors, rates))
    for i, what in enumerate(("|S11|", "|S21 - e^{-ikL}|")):
        assert errors[1][i] <= 0.5 * errors[0][i] and errors[1][i] < 2e-2, "%s: %s" % (what, errors)


# catches (test 6 on the port object alone, 3.1, 3.2): TE10 on a rotated box [0, 1] x [0, 1] x [0, 0.5] (k = 4.5,
# gamma = i beta) with the ready-made forms and two ports carrying my TE10 profile: |S11| and |S21 - e^{-i beta L}|
# decrease by at least a factor 2 from m = 4 to m = 8 cubes per direction (measured with my mock, job 4071741:
# |S11| 3.2e-2 -> 8.0e-3, |S21 - e^{-i beta L}| 7.6e-2 -> 2.0e-2, rates 2.0 and 1.9), |S11|^2 + |S21|^2 <= 1 +
# 1e-10, and the WavePort pipeline equals my hand-made pipeline on the same mesh
def test_rectangular_guide_te10_on_a_rotated_box():
    L, a, b, k = 1.0, 1.0, 0.5, 4.5
    beta = math.sqrt(k * k - (math.pi / a) ** 2)
    errors = []
    for m in (4, 8):
        mesh, V, Q, b0, p1f, p2f, walls = box_guide(m, (L, a, b), seed=470 + m)
        vol = R.em("TimeHarmonicMaxwell").from_spaces({"E": V})
        S = vol(func=R.em("CurlCurl").forward, scalar_data={"nu": 1.0})
        M = vol(func=R.em("VectorMass").forward, scalar_data={"c": 1.0})
        mode = R.te_profile(1, 0, b0, Q[:, 1] * a, Q[:, 2] * b)[0]
        ports = (WP(vol, p1f, mode), WP(vol, p2f, mode))
        S11, S21 = port_solve(vol, S, M, ports, walls, k, 1j * beta)
        H11, H21 = R.two_port_hand_made(mesh, p1f, p2f, walls, mode, [k], [1j * beta])
        print("[measure] TE10 on a rotated box, m = %d: WavePort vs hand-made %.3e" % (
            m, float((torch.stack([S11, S21]) - torch.stack([H11[0], H21[0]])).abs().max())))
        close(torch.stack([S11, S21]), torch.stack([H11[0], H21[0]]), rtol=1e-10, atol=1e-10,
              what="WavePort pipeline vs hand-made, m = %d" % m)
        assert float(R.power(S11, S21)) <= 1 + 1e-10
        errors.append((abs(complex(S11)), abs(complex(S21) - complex(np.exp(-1j * beta * L)))))
    rates = [R.rate(errors[0][i], errors[1][i]) for i in range(2)]
    print("[measure] TE10 on a rotated box: errors %s, rates %s" % (errors, rates))
    for i, what in enumerate(("|S11|", "|S21 - e^{-i beta L}|")):
        assert errors[1][i] <= 0.5 * errors[0][i], "%s: %s" % (what, errors)


# ======================================================================================
# test 5 and item 10.12: rectangular_te
# ======================================================================================
_QR = torch.tensor(R._rotation((1.0, -2.0, 0.5), 0.9), dtype=DT)
TE_CORNER = torch.tensor([0.3, -0.2, 0.5], dtype=DT)
TE_A, TE_B = 0.7, 0.45
TE_U, TE_V, TE_W = TE_A * _QR[:, 0], TE_B * _QR[:, 1], _QR[:, 2]


def te_points(n, seed, margin=0.0):
    """n points x = corner + s u^ + t v^ + r w^ with (s, t) uniform in the rectangle (shrunk by margin) and r in
    [-0.5, 0.5] (off the plane: the profile must not depend on r)."""
    gen = torch.Generator().manual_seed(seed)
    s = margin + (TE_A - 2 * margin) * torch.rand(n, generator=gen, dtype=DT)
    t = margin + (TE_B - 2 * margin) * torch.rand(n, generator=gen, dtype=DT)
    r = torch.rand(n, generator=gen, dtype=DT) - 0.5
    return TE_CORNER + s[:, None] * _QR[:, 0] + t[:, None] * _QR[:, 1] + r[:, None] * TE_W, s, t


# catches (2.2, item 10.8, test 5): a TE profile that is not tangential to the port plane, whose component along
# a wall does not vanish on that wall, that is not divergence-free in the plane (the relative sign of the two
# components) or does not satisfy -lap_t e = kc^2 e, with a and b swapped (a != b), kc wrong or not a float, a
# profile that depends on the coordinate normal to the plane; on a rotated and shifted rectangle, by central
# differences (h = 1e-3 min(a, b)) at interior points; tolerances: div 1e-3 kc max|e| and lap 1e-3 kc^2 max|e|
# (the differences' own error is below 1e-5 of these scales, and the flipped relative sign gives a divergence of
# the order kc max|e|: test_reference.py)
@pytest.mark.parametrize("m, n", [(1, 0), (0, 1), (2, 0), (1, 1), (2, 1)])
def test_rectangular_te_properties(m, n):
    mode, kc = R.em("rectangular_te")(m, n, TE_CORNER, TE_U, TE_V)
    assert type(kc) is float, type(kc)
    assert abs(kc - math.sqrt((m * math.pi / TE_A) ** 2 + (n * math.pi / TE_B) ** 2)) <= 1e-12 * kc
    uh, vh = _QR[:, 0], _QR[:, 1]
    x, s, t = te_points(200, seed=480 + 10 * m + n, margin=0.01)
    e = mode(x)
    scale = float(e.abs().max())
    assert scale > 0.1 / max(TE_A, TE_B)
    close(e @ TE_W, torch.zeros(len(x), dtype=DT), atol=1e-13 * max(scale, 1.0), what="tangential to the plane")
    close(mode(x + 0.3 * TE_W), e, rtol=1e-12, atol=1e-12, what="independent of the normal coordinate")
    for wall_s, wall_t, comp, what in ((0.0, None, vh, "s = 0"), (TE_A, None, vh, "s = a"),
                                       (None, 0.0, uh, "t = 0"), (None, TE_B, uh, "t = b")):
        ss = torch.full_like(s, wall_s) if wall_s is not None else s
        tt = torch.full_like(t, wall_t) if wall_t is not None else t
        xw = TE_CORNER + ss[:, None] * uh + tt[:, None] * vh
        close(mode(xw) @ comp, torch.zeros(len(xw), dtype=DT), atol=1e-12 * max(scale, 1.0),
              what="tangential component on the wall %s" % what)
    h = 1e-3 * min(TE_A, TE_B)
    div, lap = R.plane_fd(mode, x, uh, vh, h)
    assert float(div.abs().max()) <= 1e-3 * kc * scale, "divergence in the plane: %.3e" % float(div.abs().max())
    assert kc ** 2 * scale > 1.0
    close(-lap, kc ** 2 * e, rtol=0, atol=1e-3, what="-lap_t e = kc^2 e (tolerance 1e-3 kc^2 max|e|)")


# catches (item 10.8, 10.12): the overall sign or scale of the profile changed (the properties above are
# homogeneous), a and b swapped where the formula tells them apart, the output in a fixed dtype or on another
# device, [N, 3] and [F, Q, 3] inputs mishandled: values against my evaluation of the formula of 2.2 (TE10 is
# -(1/a) sin(pi s/a) v^), explicit values at points, float32 input gives float32; corner, u, v given as lists,
# tuples and NumPy arrays give the float64 profile to round-off (a sequence converted through torch's default
# float32 moves a = |u| by about 1e-8: my mock had that bug, and solve_sweep then differed from my pipeline by
# 2e-8), float32 tensors the profile of their own values
@pytest.mark.parametrize("m, n", [(1, 0), (1, 1)])
def test_rectangular_te_values(m, n):
    rectangular_te = R.em("rectangular_te")
    mode, kc = rectangular_te(m, n, TE_CORNER, TE_U, TE_V)
    ref, kc_ref, _ = R.te_profile(m, n, TE_CORNER, TE_U, TE_V)
    x, _, _ = te_points(60, seed=490 + m + n)
    close(mode(x), ref(x), rtol=1e-12, atol=1e-12, what="TE%d%d at [N, 3]" % (m, n))
    xq = x.reshape(5, 4, 3, 3)
    out = mode(xq)
    assert tuple(out.shape) == (5, 4, 3, 3)
    close(out, ref(xq), rtol=1e-12, atol=1e-12, what="TE%d%d at [F, Q, 3]" % (m, n))
    out32 = mode(x.float())
    assert out32.dtype == torch.float32 and out32.device.type == "cpu"
    close(out32, ref(x), rtol=1e-5, atol=1e-5, what="float32 input")
    uh, vh = _QR[:, 0], _QR[:, 1]
    centre = TE_CORNER + 0.5 * TE_A * uh + 0.25 * TE_B * vh
    quarter = TE_CORNER + 0.25 * TE_A * uh + 0.25 * TE_B * vh
    if (m, n) == (1, 0):
        close(mode(centre[None])[0], -(1.0 / TE_A) * vh, rtol=1e-12, atol=1e-14, what="TE10 at the centre line")
    else:
        close(mode(quarter[None])[0], (0.5 / TE_B) * uh - (0.5 / TE_A) * vh, rtol=1e-12, atol=1e-14,
              what="TE11 at (a/4, b/4)")
    for conv in (lambda t: t.tolist(), lambda t: tuple(t.tolist()), lambda t: t.numpy()):
        mode2, kc2 = rectangular_te(m, n, conv(TE_CORNER), conv(TE_U), conv(TE_V))
        close(mode2(x), ref(x), rtol=1e-13, atol=1e-13, what="corner, u, v as sequences (float64)")
        assert abs(kc2 - kc) <= 1e-14 * kc
    mode32, kc32 = rectangular_te(m, n, TE_CORNER.float(), TE_U.float(), TE_V.float())
    ref32, kc_ref32, _ = R.te_profile(m, n, TE_CORNER.float().double(), TE_U.float().double(), TE_V.float().double())
    close(mode32(x), ref32(x), rtol=1e-13, atol=1e-13, what="corner, u, v as float32 tensors (their own values)")
    assert abs(kc32 - kc_ref32) <= 1e-14 * kc_ref32
    a_seq = rectangular_te(1, 0, [0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.0, 0.01, 0.0])
    close(a_seq[0](torch.tensor([[0.005, 0.003, 0.0]], dtype=DT)),
          R.te_profile(1, 0, (0.0, 0.0, 0.0), (0.02, 0.0, 0.0), (0.0, 0.01, 0.0))[0](
              torch.tensor([[0.005, 0.003, 0.0]], dtype=DT)), rtol=1e-14, atol=1e-14, what="a = 0.02 given as a list")
    assert a_seq[1] == math.pi / 0.02 or abs(a_seq[1] - math.pi / 0.02) <= 1e-14 * a_seq[1]


# catches (2.2, item 10.8): the input checks of rectangular_te -- m = n = 0 or a negative index (ValueError), bool
# or non-integer m, n (TypeError; NumPy integers are accepted), corner / u / v of another shape, not finite, of
# zero length or not orthogonal (ValueError; |u . v| <= 1e-6 a b: an orthogonal pair rounded to float32 is
# accepted), complex or bool vectors (TypeError); mode(x) with an integer, bool or complex x (TypeError), a
# trailing size other than 3 or a 0-d x (ValueError)
def test_rectangular_te_errors():
    rte = R.em("rectangular_te")
    c, u, v = [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.5, 0.0]
    for m, n in ((0, 0), (-1, 0), (1, -2)):
        with pytest.raises(ValueError):
            rte(m, n, c, u, v)
    for m, n in ((True, 0), (1, False), (1.0, 0), (1, 0.5), ("1", 0)):
        with pytest.raises(TypeError):
            rte(m, n, c, u, v)
    rte(np.int64(1), np.int32(0), c, u, v)
    for cc, uu, vv in (([0.0, 0.0], u, v), (c, [1.0, 0.0, 0.0, 0.0], v), (c, u, [[0.0, 0.5, 0.0]]),
                       ([0.0, float("nan"), 0.0], u, v), (c, [float("inf"), 0.0, 0.0], v), (c, [0.0, 0.0, 0.0], v),
                       (c, u, [0.0, 0.0, 0.0]), (c, u, [1e-3, 0.5, 0.0]), (c, u, [5e-6, 0.5, 0.0])):
        with pytest.raises(ValueError):
            rte(1, 0, cc, uu, vv)
    for cc, uu, vv in ((c, torch.tensor([1.0 + 0j, 0, 0]), v), (torch.tensor([True, False, True]), u, v),
                       (c, u, torch.tensor([0, 1, 0], dtype=torch.bool))):
        with pytest.raises(TypeError):
            rte(1, 0, cc, uu, vv)
    uf = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32)
    vf = torch.tensor([1.0 / 3.0, 2.0 / 3.0, -1.0], dtype=torch.float32)
    assert float(uf.double() @ vf.double()) != 0.0, "control: not exactly orthogonal after rounding"
    rte(1, 1, c, uf, vf)
    rte(1, 0, c, u, [4e-7, 0.5, 0.0])
    mode, _ = rte(1, 0, c, u, v)
    for bad in (torch.ones(4, 3, dtype=torch.long), torch.ones(4, 3) > 0, torch.ones(4, 3, dtype=torch.complex128)):
        with pytest.raises(TypeError):
            mode(bad)
    for bad in (torch.ones(4, 2, dtype=DT), torch.ones(4, 4, dtype=DT), torch.tensor(1.0, dtype=DT)):
        with pytest.raises(ValueError):
            mode(bad)


# ======================================================================================
# CUDA (guarded)
# ======================================================================================
# catches (2.2, item 10.4): amplitude that does not move E to the port's device, matrix / source that do not move a
# 0-d tensor argument to the port's device; a port on a CUDA assembler whose vector and norm stay on the CPU
@needs_cuda
@pytest.mark.parametrize("name", ["tri", "tet"])
def test_devices(name):
    D = dim(name)
    V = space(name, "N1curl", 1)
    mode = smooth_mode(D, 499)
    port = WP(n1_volume(V), "boundary_part", mode)
    gen = torch.Generator().manual_seed(498)
    E = complex_vector(gen, V.n_dofs)
    a = port.amplitude(E.cuda())
    assert a.device.type == "cpu"
    close(a, port.amplitude(E), rtol=1e-12, atol=1e-12, what="E on CUDA")
    g = torch.tensor(0.5 + 2j, dtype=torch.complex128, device="cuda")
    assert port.source(g).device.type == "cpu" and port.matrix(g).values.device.type == "cpu"
    close(port.source(g), port.source(0.5 + 2j), rtol=1e-14, atol=1e-14, what="gamma on CUDA")
    vol = n1_volume(V)
    vol.to("cuda")
    pc = WP(vol, "boundary_part", mode)
    assert pc.device.type == "cuda" and pc.vector.device.type == "cuda" and pc.norm.device.type == "cuda"
    close(pc.vector, port.vector, rtol=1e-12, atol=1e-12, what="vector on CUDA")
    ac = pc.amplitude(E)
    assert ac.device.type == "cuda"
    close(ac, a, rtol=1e-12, atol=1e-12, what="amplitude on a CUDA port")
