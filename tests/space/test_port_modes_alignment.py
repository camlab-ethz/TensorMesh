"""The phase reference of the numerical port modes, ``port_modes(..., reference=...)``.

* the guide (0, 0, 0)-(2, 1, 0.5), 4 x 2 x 2 cells, five modes per port at ``k0 = 4.75``, with ``eps = 1 + delta
  ((x - 1) + 0.4 (y - 0.5))`` for ``z < 0.25`` (by cell centroid): its mirror symmetry at ``delta = 0`` makes the
  largest transverse DOF of every mode tie, so that the default normalisation flips the sign of modes 2, 4 and 5 of
  the port ``zmin`` between ``delta = +h`` and ``-h``, and with them the transmissions ``zmax <- zmin`` of these
  modes (by 2, for any ``h``). Modes aligned to the modes at ``+h`` give S-parameters at ``-h`` that equal a
  first-order Taylor step from ``+h`` with the forward-mode derivative, to ``O(h²)``, at degrees 1 and 2;
* their moduli and symmetry (reciprocity, and unitarity of the lossless guide) are those of the default modes, and
  modes aligned to themselves give the same S-parameters;
* derivatives through aligned modes: finite differences across the tie (with one reference) equal the forward-mode
  derivative, and reverse mode equals forward mode;
* the order follows the reference where two listed modes cross in ``Re β²`` (a slab-loaded guide over ``k0``), and
  the vectors of the aligned modes stay continuous, where those of the default listing swap;
* a degenerate cluster is matched as a subspace and stays unaligned, also where it splits into simple modes or forms
  from them along a sweep; the matching is the assignment of largest total affinity, independent of the bases of the
  clusters on both sides, also where a cluster of the reference and one here share part of their spans; a mode
  without a counterpart warns; the checks of the reference;
* a lossy norm that crosses the negative real axis (where the default normalisation flips the sign of a mode),
  evanescent modes (``N_k = ±1``), a deformation of the port in its plane through a tie (a sweep over the points),
  first and second derivatives through aligned modes in reverse mode, forward mode and ``torch.func``,
  single-precision inputs, and the reference as a constant (no derivative flows into it, also when it is computed
  inside a transform; a reference batched by ``vmap`` raises).
"""
import copy
import itertools
import math
import types
import warnings

import numpy as np
import pytest
import torch
import torch.autograd.forward_ad as fwAD

from tensormesh.mesh import structured_box
from tensormesh.space import (CurlCurl, FunctionSpace, MultiModeWavePort, PortModes, PortSystem, TimeHarmonicMaxwell,
                              VectorMass, port_modes)
from tensormesh.space.port_modes import _match, _span_affinity

from . import _port_modes_cases as C
from . import _port_modes_reference as PM

DT, C128 = torch.float64, torch.complex128
WALLS = ["xmin", "xmax", "ymin", "ymax"]
GUIDE = structured_box((0, 0, 0), (2, 1, 0.5), cells=(4, 2, 2))
_CENTROIDS = GUIDE.points[GUIDE.elements()].mean(1)
SLAB = ((_CENTROIDS[:, 0] - 1) + 0.4 * (_CENTROIDS[:, 1] - 0.5)) * (_CENTROIDS[:, 2] < 0.25)
K0 = 4.75


def _dense_solve(mask):
    """solve(A, B) of PortSystem.sparameters by a dense LU on the DOFs off ``mask`` (zero there), differentiable."""
    free = torch.nonzero(~mask).reshape(-1)

    def solve(A, B):
        dtype = torch.promote_types(A.values.dtype, B.dtype)
        n = A.shape[0]
        D = torch.zeros(n, n, dtype=dtype).index_put((A.row_indices, A.col_indices), A.values.to(dtype),
                                                     accumulate=True)
        x = torch.linalg.solve(D.index_select(0, free).index_select(1, free), B.to(dtype).index_select(0, free))
        return torch.zeros(B.shape, dtype=dtype).index_copy(0, free, x)
    return solve


_VOLUMES = {}


def _volume(degree):
    if degree not in _VOLUMES:
        vol = TimeHarmonicMaxwell.from_spaces({"E": FunctionSpace(GUIDE, "N1curl", degree)})
        pec = vol.layout.boundary_mask("E", selector=WALLS[0])
        for wall in WALLS[1:]:
            pec = pec | vol.layout.boundary_mask("E", selector=wall)
        _VOLUMES[degree] = (vol, vol(func=CurlCurl.forward, scalar_data={"nu": 1.0}), pec)
    return _VOLUMES[degree]


def _sparameters(delta, degree, references=None):
    """The modes of both ports (aligned to ``references`` when given) and S [10, 10] at ``delta``."""
    vol, S, pec = _volume(degree)
    eps = 1 + delta * SLAB
    modes = [port_modes(GUIDE, side, K0, eps=eps, n_modes=5, degree=degree,
                        reference=None if references is None else references[i])
             for i, side in enumerate(("zmin", "zmax"))]
    system = PortSystem(S, [MultiModeWavePort(vol, side, m) for side, m in zip(("zmin", "zmax"), modes)])
    M = vol(func=VectorMass.forward, element_data={"c": eps})
    return modes, system.sparameters(S - K0 ** 2 * M, K0, _dense_solve(system.mask(pec)))


def _forward(delta, degree, references):
    with fwAD.dual_level():
        _, S = _sparameters(fwAD.make_dual(torch.tensor(delta, dtype=DT), torch.tensor(1.0, dtype=DT)), degree,
                            references)
        return fwAD.unpack_dual(S).tangent


@pytest.mark.parametrize("degree", [1, 2])
def test_transmission_follows_the_reference_through_a_tie(degree):
    # catches: S-parameters that change sign where the largest DOF of a mode moves to its mirror image (the default
    # normalisation), a sign or root branch that does not follow the reference, an order that does not
    h = 1e-7
    default_plus, S_plus = _sparameters(h, degree)
    _, S_minus = _sparameters(-h, degree)
    jump = float((S_plus - S_minus).abs().max())
    flipped = [k for k in range(5) if abs(complex(S_plus[5 + k, k] + S_minus[5 + k, k])) < 1e-3]
    print(f"[measure] degree {degree}: default transmissions zmax <- zmin at +h / -h: "
          f"{[f'{complex(S_plus[5 + k, k]):.9f} / {complex(S_minus[5 + k, k]):.9f}' for k in range(5)]}")
    assert jump > 1.9 and flipped == [1, 3, 4]                     # modes 2, 4 and 5 change sign
    plus, A_plus = _sparameters(h, degree, default_plus)           # aligned to the default modes at +h
    minus, A_minus = _sparameters(-h, degree, plus)                # ... and on to -h
    assert all(bool(m.aligned.all()) for m in plus + minus)
    assert torch.allclose(A_plus, S_plus, rtol=0, atol=1e-12)      # aligned to itself: the same S-parameters
    derivative = _forward(h, degree, plus)
    step = 2 * h * derivative
    error = float((A_minus - (A_plus - step)).abs().max())
    print(f"[measure] degree {degree}: aligned transmission of mode 2: {complex(A_plus[6, 1]):.9f} -> "
          f"{complex(A_minus[6, 1]):.9f}; change {float((A_minus - A_plus).abs().max()):.3e}, first-order "
          f"prediction error {error:.3e} (of a step {float(step.abs().max()):.3e}); default jump {jump:.3f}")
    assert float((A_minus - A_plus).abs().max()) <= 2e-3
    assert error <= 2e-3 * float(step.abs().max())


def test_alignment_keeps_power_and_reciprocity():
    # catches: an alignment that changes more than the signs of the S-parameters (a wrong scale in the norms, a root
    # on another branch than the vectors)
    default_plus, _ = _sparameters(1e-7, 1)
    plus, _ = _sparameters(1e-7, 1, default_plus)
    aligned, S = _sparameters(-1e-7, 1, plus)
    default, D = _sparameters(-1e-7, 1)
    assert [list(m.beta) for m in aligned] == [list(m.beta) for m in default]      # the same order here
    for m in aligned:
        assert torch.allclose(m.norms.abs(), torch.ones(5, dtype=DT), rtol=0, atol=1e-12)
        assert torch.allclose(m.norms, 1j * torch.ones(5, dtype=DT), rtol=0, atol=1e-12)   # real, propagating
    signs = []                                                         # S = diag(s) D diag(s)
    for a, d in zip(aligned, default):
        e_a, e_d = a.vectors / torch.sqrt(a.norms + 0j), d.vectors / torch.sqrt(d.norms + 0j)
        signs.append(torch.sign((e_d.conj() * e_a).sum(0).real))
    signs = torch.cat(signs)
    print(f"[measure] signs of the aligned modes against the default ones: {signs.tolist()}")
    assert float((S - signs[:, None] * D * signs[None, :]).abs().max()) <= 1e-12
    assert float((S.abs() - D.abs()).abs().max()) <= 1e-12
    assert float((S - S.T).abs().max()) <= 1e-12 and float((D - D.T).abs().max()) <= 1e-12
    eye = torch.eye(10, dtype=S.dtype)
    print(f"[measure] unitarity: aligned {float((S.conj().T @ S - eye).abs().max()):.2e}, default "
          f"{float((D.conj().T @ D - eye).abs().max()):.2e}")
    assert float((S.conj().T @ S - eye).abs().max()) <= 1e-10


@pytest.mark.parametrize("degree", [1, 2])
def test_derivatives_through_aligned_modes(degree):
    # catches: an alignment outside the graph (the scale of the modes without its derivative), and derivatives
    # through the tie: central differences across delta = 0 with one reference equal the forward derivative there,
    # which the default normalisation (a sign flip inside the difference) cannot give
    default, _ = _sparameters(1e-7, degree)
    reference, _ = _sparameters(1e-7, degree, default)
    h = 1e-7 if degree == 1 else 1e-8
    _, S_plus = _sparameters(h, degree, reference)
    _, S_minus = _sparameters(-h, degree, reference)
    fd = (S_plus - S_minus) / (2 * h)
    forward = _forward(0.0, degree, reference)
    weights = torch.sin(1.3 * torch.arange(100, dtype=DT)).reshape(10, 10) * (1 + 0.5j)
    p = torch.tensor(0.0, dtype=DT, requires_grad=True)
    (reverse,) = torch.autograd.grad((weights * _sparameters(p, degree, reference)[1]).real.sum(), p)
    contracted = float((weights * forward).real.sum())
    scale = float(forward.abs().max())
    print(f"[measure] degree {degree}: d S / d delta at 0: finite differences across the tie vs forward "
          f"{float((fd - forward).abs().max()) / scale:.2e} (relative to {scale:.3e}); projection reverse "
          f"{float(reverse):.12e} forward {contracted:.12e}")
    assert float((fd - forward).abs().max()) <= 1e-5 * scale
    assert abs(float(reverse) - contracted) <= 1e-10 * float((weights.abs() * forward.abs()).sum())


def test_derivatives_of_the_aligned_modes():
    # catches: derivatives of the aligned vectors, functionals and norms (the scale |N_k| = 1 in the graph) against
    # finite differences, here in k0, with the reference fixed
    eps = 1 + 0.3 * SLAB
    reference = port_modes(GUIDE, "zmin", K0, eps=eps, n_modes=5)

    def outputs(k):
        m = port_modes(GUIDE, "zmin", k, eps=eps, n_modes=5, reference=reference)
        free = m.free_dofs
        values = [m.beta, m.gamma, m.norms, m.vectors[free], m.functionals[free], m.profile(1)]
        return torch.cat([torch.view_as_real(v.to(torch.complex128)).reshape(-1) for v in values])
    h = 1e-5 * K0
    with torch.no_grad():
        fd = (outputs(torch.tensor(K0 + h, dtype=DT)) - outputs(torch.tensor(K0 - h, dtype=DT))) / (2 * h)
    with fwAD.dual_level():
        forward = fwAD.unpack_dual(outputs(fwAD.make_dual(torch.tensor(K0, dtype=DT), torch.tensor(1.0,
                                                                                                    dtype=DT)))).tangent
    k = torch.tensor(K0, dtype=DT, requires_grad=True)
    weights = torch.cos(0.7 * torch.arange(fd.numel(), dtype=DT))
    (reverse,) = torch.autograd.grad((weights * outputs(k)).sum(), k)
    scale = float(fd.abs().max())
    error = float((forward - fd).abs().max()) / scale
    print(f"[measure] aligned modes in k0: forward vs finite differences {error:.2e} (relative to {scale:.3e})")
    assert error <= 1e-6
    contracted = float((weights * forward).sum())
    assert abs(float(reverse) - contracted) <= 1e-11 * float((weights.abs() * forward.abs()).sum())


def test_the_order_follows_the_reference_where_modes_cross():
    # catches: modes listed by Re beta² under a reference (two modes that cross over k0 swap places, and with them
    # their rows and columns of S), and aligned vectors that are not continuous along the sweep. The guide 2 x 1 on
    # a crisscross mesh, mirror-symmetric in x, with eps = 4 for y < 0.5: modes 1 and 2, even and odd in x, cross
    # between k0 = 2.42 and 2.44
    mesh = PM.crisscross_box(2.0, 1.0, 8, 4, 0.25)
    centroids = mesh.points[mesh.elements()].mean(1)
    eps = torch.where(centroids[:, 1] < 0.5, 4.0, 1.0).to(DT)
    reference, crossed, worst = None, [], 0.0
    for k in (2.38, 2.40, 2.42, 2.44, 2.46):
        modes = port_modes(mesh, "port1", k, eps=eps, n_modes=5, reference=reference)
        default = port_modes(mesh, "port1", k, eps=eps, n_modes=5)
        if reference is not None and bool(reference.aligned.all()):       # both scaled to |N_k| = 1
            T, R = modes.vectors[modes.free_dofs], reference.vectors[reference.free_dofs]
            worst = max(worst, float(((T - R).abs().norm(dim=0) / R.abs().norm(dim=0)).max()))
        b2 = (modes.beta ** 2).real
        if bool(b2[1] < b2[2]):
            crossed.append(k)
            assert [int(torch.argmin((default.beta - b).abs())) for b in modes.beta] == [0, 2, 1, 3, 4]
        assert bool(modes.aligned.all()) == (reference is not None)
        reference = modes
    print(f"[measure] modes 1 and 2 in the reference's order, below each other in Re beta², at k0 = {crossed}; "
          f"largest relative change of an aligned vector per step {worst:.3f}")
    assert crossed == [2.44, 2.46] and worst <= 0.1


def test_a_cluster_is_matched_as_a_subspace():
    # catches: a degenerate cluster aligned mode by mode (its basis is arbitrary) or refused
    mesh = C.crisscross_square(4)                    # C4v-symmetric: TE10 and TE01 form one listed cluster
    k0 = PM.k0_of(12e9)
    reference = port_modes(mesh, "port1", k0, n_modes=3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        modes = port_modes(mesh, "port1", 1.02 * k0, n_modes=3, reference=reference)
    assert modes.clusters == ((0, 1),) and modes.aligned.tolist() == [False, False, True]
    assert abs(complex(modes.norms[2]) - 1j) <= 1e-12
    assert torch.equal(modes.norms[:2], port_modes(mesh, "port1", 1.02 * k0, n_modes=3).norms[:2])


def test_a_mode_without_a_counterpart_warns():
    # catches: a mode that crossed the truncation boundary aligned to a mode it does not continue
    mesh = structured_box((0, 0, 0), (2, 1, 0.5), cells=(6, 3, 1))
    centroids = mesh.points[mesh.elements()].mean(1)
    eps = torch.where(centroids[:, 1] < 0.5, 4.0, 1.0).to(DT)
    reference = port_modes(mesh, "zmin", 3.66, eps=eps, n_modes=4)
    with pytest.warns(UserWarning, match="no clear counterpart"):
        modes = port_modes(mesh, "zmin", 3.68, eps=eps, n_modes=4, reference=reference)
    assert modes.aligned.tolist() == [True, True, True, False]


def test_the_checks_of_the_reference():
    eps = 1 + 0.3 * SLAB
    zmin = port_modes(GUIDE, "zmin", K0, eps=eps, n_modes=3)
    assert not bool(zmin.aligned.any())                            # no reference: nothing aligned
    with pytest.raises(TypeError, match="PortModes"):
        port_modes(GUIDE, "zmin", K0, eps=eps, n_modes=3, reference="zmin")
    with pytest.raises(ValueError, match="another port"):
        port_modes(GUIDE, "zmin", K0, eps=eps, n_modes=3, reference=port_modes(GUIDE, "zmax", K0, n_modes=3))
    with pytest.raises(ValueError, match="another port"):
        port_modes(GUIDE, "zmin", K0, eps=eps, n_modes=3, degree=2, reference=zmin)
    with pytest.raises(ValueError, match="lists 3 modes, these modes 4"):
        port_modes(GUIDE, "zmin", K0, eps=eps, n_modes=4, reference=zmin)
    assert isinstance(port_modes(GUIDE, "zmin", K0, eps=eps, n_modes=3, reference=zmin), PortModes)


def test_the_reference_must_have_the_same_dofs():
    # catches: a reference whose facets and free DOFs agree with these modes' while the vertices of its facets, their
    # triangles or the number of DOFs on the mesh differ, whose vectors would be compared DOF by DOF with unrelated ones
    eps = 1 + 0.3 * SLAB
    reference = port_modes(GUIDE, "zmin", K0, eps=eps, n_modes=3)
    section = reference._section
    for name, value, what in (("verts", section.verts[::-1].copy(), "vertices of the facets"),
                              ("tri2", section.tri2.flip(1), "triangles"),
                              ("space_3d", types.SimpleNamespace(n_dofs=section.space_3d.n_dofs + 1),
                               "number of DOFs on the mesh")):
        other = copy.copy(reference)
        other._section = copy.copy(section)
        setattr(other._section, name, value)
        with pytest.raises(ValueError, match=what):
            port_modes(GUIDE, "zmin", K0, eps=eps, n_modes=3, reference=other)


# --------------------------------------------------------------------------------------------------------------------
# the matching (_match on given vectors, every mode propagating: N = i)
# --------------------------------------------------------------------------------------------------------------------
def _matched(reference_clusters, Xr, units, Xn, T=None):
    """``(order, aligned, lost)`` of the listed vectors ``Xn`` (``units``: their simple modes and clusters) matched to
    the reference's vectors ``Xr`` (with ``reference_clusters``)."""
    K = Xr.shape[1]
    T = torch.eye(Xr.shape[0], dtype=DT) if T is None else T
    N = torch.full((K,), 1j, dtype=C128)
    order, matched, _, lost = _match(reference_clusters, units, Xn.to(C128), N, T, Xr.to(C128), N)
    return order, matched, lost


def _rotation(angle):
    c, s = math.cos(angle), math.sin(angle)
    return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=DT)


def test_matching_through_a_partial_overlap_of_clusters():
    # catches: the affinity of a reference cluster and a cluster here overwritten column by column (it depended on the
    # basis of the cluster here), and the places of a cluster here read before those of a reference cluster were
    # sorted, which moved the reference's simple mode e2 onto e1, orthogonal to it. The reference: a cluster
    # span(e0, e1) and e2; here: a cluster span(e0, e2), listed first, and e1. The best assignment (total affinity 2.5)
    # puts e2 into the cluster here and e1 into the reference cluster's places
    eye = torch.eye(3, dtype=DT)
    s2 = 1 / math.sqrt(2)
    here = torch.tensor([[s2, s2, 0.0], [0.0, 0.0, 1.0], [s2, -s2, 0.0]], dtype=DT)
    for angle in (0.0, 0.3, 1.1):                         # other bases of the cluster here, or of the reference's
        for Xr, Xn in ((eye, here @ _rotation(angle)), (eye @ _rotation(angle), here)):
            assert _matched(((0, 1),), Xr, [(0, 1), (2,)], Xn) == ([0, 2, 1], [False, False, False], [])


def test_matching_a_cluster_that_splits_or_forms():
    # catches: the modes of a cluster that splits into simple modes (or simple modes that form a cluster) matched to
    # anything but the places of their span, or aligned: the reference cluster span(e0, e1) and e2; here e2 listed
    # first, then two simple modes of the span in another basis; and the reverse
    e = torch.eye(3, dtype=DT)
    c, s = math.cos(0.4), math.sin(0.4)
    here = torch.stack([e[:, 2], c * e[:, 0] + s * e[:, 1], -s * e[:, 0] + c * e[:, 1]], 1)
    assert _matched(((0, 1),), e, [(0,), (1,), (2,)], here) == ([1, 2, 0], [False, False, True], [])   # it splits
    assert _matched((), e, [(0,), (1, 2)], here) == ([1, 2, 0], [False, False, True], [])               # it forms


def test_matching_is_optimal_and_independent_of_the_bases_of_clusters():
    # catches: a matching that is not the assignment of largest total affinity, or that changes with the (arbitrary)
    # basis of a degenerate cluster on either side: random vectors in a random inner product, mixed a little or a lot
    # and shuffled, random clusters on both sides, against all permutations
    rng = np.random.default_rng(7)

    def units_of(K):
        units, k = [], 0
        while k < K:
            size = min(int(rng.choice([1, 1, 2, 3])), K - k)
            units.append(tuple(range(k, k + size)))
            k += size
        return units

    def other_bases(X, units):
        X = X.copy()
        for u in units:
            if len(u) > 1:
                q, _ = np.linalg.qr(rng.normal(size=(len(u), len(u))) + 1j * rng.normal(size=(len(u), len(u))))
                X[:, list(u)] = X[:, list(u)] @ q
        return X
    for _ in range(150):
        K = int(rng.integers(3, 6))
        n = K + int(rng.integers(0, 4))
        M = rng.normal(size=(n, n))
        T = M @ M.T + n * np.eye(n)
        Xr = rng.normal(size=(n, K)) + 1j * rng.normal(size=(n, K))
        mixing = np.eye(K) + float(rng.choice([0.05, 0.3, 1.0])) * (rng.normal(size=(K, K)) + 1j * rng.normal(size=(K,
                                                                                                                      K)))
        Xn = (Xr @ mixing)[:, rng.permutation(K)]
        old, new = units_of(K), units_of(K)
        clusters = tuple(u for u in old if len(u) > 1)
        A = np.empty((K, K))
        for g in old:
            for h in new:
                A[np.ix_(g, h)] = _span_affinity(Xr[:, list(g)], T @ Xr[:, list(g)], Xn[:, list(h)], T @ Xn[:, list(h)])
        best = max(sum(A[j, p[j]] for j in range(K)) for p in itertools.permutations(range(K)))
        order = _matched(clusters, torch.from_numpy(Xr), new, torch.from_numpy(Xn), torch.from_numpy(T))[0]
        assert sum(A[j, order[j]] for j in range(K)) >= best - 1e-9
        assert _matched(clusters, torch.from_numpy(other_bases(Xr, old)), new, torch.from_numpy(other_bases(Xn, new)),
                        torch.from_numpy(T))[0] == order


def test_a_cluster_that_splits_and_forms_again_along_a_sweep():
    # catches: the same on the modes of a port: the TE10 / TE01 cluster of a C4v-symmetric square splits where a
    # dielectric in its left half breaks the symmetry, and forms again where it is removed; the cluster's modes take
    # its places unaligned, without a warning, the third mode stays aligned, and simple modes align again after
    mesh = C.crisscross_square(4)
    k0 = PM.k0_of(12e9)
    left = mesh.points[mesh.elements()].mean(1)[:, 0] < 0.01
    eps = torch.where(left, 1.05, 1.0).to(DT)
    symmetric = port_modes(mesh, "port1", k0, n_modes=3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        split = port_modes(mesh, "port1", k0, eps=eps, n_modes=3, reference=symmetric)
        formed = port_modes(mesh, "port1", k0, n_modes=3, reference=split)
        again = port_modes(mesh, "port1", k0, eps=eps, n_modes=3, reference=split)
    assert symmetric.clusters == ((0, 1),) and split.clusters == () and formed.clusters == ((0, 1),)
    assert split.aligned.tolist() == [False, False, True] and formed.aligned.tolist() == [False, False, True]
    assert again.aligned.tolist() == [True, True, True] and torch.equal(again.beta, split.beta)
    assert float((again.norms - 1j).abs().max()) <= 1e-12


# --------------------------------------------------------------------------------------------------------------------
# lossy and evanescent modes, derivatives, precision, the reference as a constant
# --------------------------------------------------------------------------------------------------------------------
#: eps = 3.5 - 0.6i in the lower half (y < 0.5) of the first layer (z < 0.25): the port zmin sees a lossy slab, whose
#: mode 4 has a default norm N_4 crossing the negative real axis between k0 = 2.540 (-5.408 - 0.010i) and 2.541
#: (-5.417 + 0.010i); the port zmax sees vacuum
LOSSY = torch.where((_CENTROIDS[:, 1] < 0.5) & (_CENTROIDS[:, 2] < 0.25), 3.5 - 0.6j, 1.0 + 0j).to(C128)


def _lossy_sparameters(k0, references=None):
    vol, S, pec = _volume(1)
    modes = [port_modes(GUIDE, side, k0, eps=LOSSY, n_modes=5, reference=None if references is None else references[i])
             for i, side in enumerate(("zmin", "zmax"))]
    system = PortSystem(S, [MultiModeWavePort(vol, side, m) for side, m in zip(("zmin", "zmax"), modes)])
    M = vol(func=VectorMass.forward, element_data={"c": LOSSY})
    return modes, system.sparameters(S - k0 ** 2 * M, k0, _dense_solve(system.mask(pec)))


def test_a_lossy_norm_crossing_the_negative_real_axis():
    # catches: an aligned scale on the principal root of N_k, whose sign jumps where a lossy norm crosses the negative
    # real axis, as that of the default normalisation does; finite differences across the crossing (with one
    # reference) equal the forward derivative, reverse mode equals forward mode
    h = 1e-4
    reference, _ = _lossy_sparameters(2.536)
    below, D_below = _lossy_sparameters(2.5405 - h)
    above, D_above = _lossy_sparameters(2.5405 + h)
    n_below, n_above = complex(below[0].norms[4]), complex(above[0].norms[4])
    assert n_below.real < 0 and n_above.real < 0 and n_below.imag < 0 < n_above.imag       # the crossing between
    jump = float((D_above - D_below).abs().max())
    aligned_below, A_below = _lossy_sparameters(2.5405 - h, reference)
    aligned_above, A_above = _lossy_sparameters(2.5405 + h, reference)
    assert all(bool(m.aligned.all()) for m in aligned_below + aligned_above)
    assert abs(complex(aligned_below[0].norms[4]) - 1) <= 1e-12 and abs(complex(aligned_above[0].norms[4]) - 1) <= 1e-12
    fd = (A_above - A_below) / (2 * h)
    with fwAD.dual_level():
        _, S = _lossy_sparameters(fwAD.make_dual(torch.tensor(2.5405, dtype=DT), torch.tensor(1.0, dtype=DT)),
                                  reference)
        forward = fwAD.unpack_dual(S).tangent
    weights = torch.sin(1.1 * torch.arange(100, dtype=DT)).reshape(10, 10) * (1 - 0.3j)
    k = torch.tensor(2.5405, dtype=DT, requires_grad=True)
    (reverse,) = torch.autograd.grad((weights * _lossy_sparameters(k, reference)[1]).real.sum(), k)
    contracted = float((weights * forward).real.sum())
    scale = float(forward.abs().max())
    print(f"[measure] lossy N_4 {n_below:.5f} -> {n_above:.5f}: default S jump {jump:.3f}; aligned: finite "
          f"differences across the crossing vs forward {float((fd - forward).abs().max()) / scale:.2e} (relative to "
          f"{scale:.3e}); projection reverse {float(reverse):.12e} forward {contracted:.12e}")
    assert jump > 0.1
    assert float((fd - forward).abs().max()) <= 1e-5 * scale
    assert abs(float(reverse) - contracted) <= 1e-10 * float((weights.abs() * forward.abs()).sum())


def _hessians(loss, q0):
    """The Hessian of ``loss`` at ``q0`` by double backward, by finite differences of the gradient, and by
    ``torch.func.hessian``, ``jacrev(jacfwd)`` and ``jacrev(jacrev)``."""
    n = q0.numel()
    q = q0.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(loss(q), q, create_graph=True)
    double = torch.stack([torch.autograd.grad(g[i], q, retain_graph=True)[0] for i in range(n)])
    fd = torch.zeros(n, n, dtype=DT)
    for j in range(n):
        step = torch.zeros(n, dtype=DT)
        step[j] = 1e-5 * max(abs(float(q0[j])), 1.0)
        grads = []
        for sign in (1, -1):
            qq = (q0 + sign * step).requires_grad_(True)
            grads.append(torch.autograd.grad(loss(qq), qq)[0])
        fd[:, j] = (grads[0] - grads[1]) / (2 * step[j])
    func = torch.func
    others = {"func.hessian": func.hessian(loss)(q0), "jacrev(jacfwd)": func.jacrev(func.jacfwd(loss))(q0),
              "jacrev(jacrev)": func.jacrev(func.jacrev(loss))(q0)}
    return double, fd, others


def _aligned_outputs(m):
    free = m.free_dofs
    values = [m.beta, m.gamma, m.norms, m.vectors[free], m.functionals[free]]
    return torch.cat([torch.view_as_real(v.to(C128)).reshape(-1) for v in values])


def _check_hessians(name, loss, q0):
    double, fd, others = _hessians(loss, q0)
    scale = float(fd.abs().max())
    asymmetry = float((double - double.T).abs().max()) / scale
    print(f"[measure] {name}: Hessian double backward vs finite differences "
          f"{float((double - fd).abs().max()) / scale:.2e}, asymmetry {asymmetry:.2e} "
          f"(relative to {scale:.3e}); " + ", ".join(f"{key} vs double backward "
                                                    f"{float((value - double).abs().max()) / scale:.2e}"
                                                    for key, value in others.items()))
    assert float((double - fd).abs().max()) <= 1e-6 * scale
    assert float((double - double.T).abs().max()) <= 1e-10 * scale
    for value in others.values():
        assert float((value - double).abs().max()) <= 1e-10 * scale


def test_second_derivatives_through_lossy_aligned_modes():
    # catches: second derivatives of aligned lossy modes (a complex scale |N_k| = 1, N_k = 1) that miss the scale or
    # take the root on another branch, at the crossing of N_4 with the negative real axis: in k0 and Im eps
    reference = port_modes(GUIDE, "zmin", 2.536, eps=LOSSY, n_modes=5)
    weights = torch.cos(0.37 * torch.arange(2000, dtype=DT))
    slab = (_CENTROIDS[:, 1] < 0.5) & (_CENTROIDS[:, 2] < 0.25)

    def loss(q):
        eps = torch.where(slab, 3.5 + 1j * q[1], torch.ones((), dtype=C128))
        out = _aligned_outputs(port_modes(GUIDE, "zmin", q[0], eps=eps, n_modes=5, reference=reference))
        return (weights[:out.numel()] * out).sum()
    _check_hessians("lossy aligned modes (k0, Im eps)", loss, torch.tensor([2.5405, -0.6], dtype=DT))


def test_evanescent_aligned_modes():
    # catches: an evanescent mode scaled to another norm than +-1 (real: +1 or -1 by its kind) or left unaligned, and
    # derivatives through evanescent aligned modes: at k0 = 3.3 modes 0-2 propagate and 3-5 are evanescent, with
    # default norms 2.3, -23.6 and 9.4; first derivatives by reverse mode, forward mode and torch.func agree, second
    # derivatives in k0 and the slab's permittivity against finite differences
    eps = 1 + 0.3 * SLAB
    reference = port_modes(GUIDE, "zmin", 3.28, eps=eps, n_modes=6)
    modes = port_modes(GUIDE, "zmin", 3.3, eps=eps, n_modes=6, reference=reference)
    default = port_modes(GUIDE, "zmin", 3.3, eps=eps, n_modes=6)
    assert modes.propagating.tolist() == [True, True, True, False, False, False] and bool(modes.aligned.all())
    expected = torch.tensor([1j, 1j, 1j, 1, -1, 1], dtype=C128)
    assert float((modes.norms - expected).abs().max()) <= 1e-12
    assert torch.equal(torch.sign(default.norms.real[3:]), expected.real[3:])
    weights = torch.sin(0.61 * torch.arange(2000, dtype=DT))

    def loss(q):
        m = port_modes(GUIDE, "zmin", q[0], eps=1 + q[1] * SLAB, n_modes=6, reference=reference)
        out = _aligned_outputs(m)
        return (weights[:out.numel()] * out).sum()
    q0 = torch.tensor([3.3, 0.3], dtype=DT)
    q = q0.clone().requires_grad_(True)
    (reverse,) = torch.autograd.grad(loss(q), q)
    grad = torch.func.grad(loss)(q0)
    direction = torch.tensor([1.0, -0.7], dtype=DT)
    with fwAD.dual_level():
        forward = fwAD.unpack_dual(loss(fwAD.make_dual(q0, direction))).tangent
    _, jvp = torch.func.jvp(loss, (q0,), (direction,))
    print(f"[measure] evanescent aligned modes: directional derivative reverse {float(reverse @ direction):.12e}, "
          f"func.grad {float(grad @ direction):.12e}, forward {float(forward):.12e}, func.jvp {float(jvp):.12e}")
    size = float(reverse.abs().sum())
    assert float((grad - reverse).abs().max()) <= 1e-12 * size
    assert abs(float(forward) - float(reverse @ direction)) <= 1e-12 * size
    assert abs(float(jvp) - float(forward)) <= 1e-12 * size
    _check_hessians("evanescent aligned modes (k0, eps)", loss, q0)


#: an in-plane displacement of the vertices of the port zmin: zero normal to the walls, and not symmetric under the
#: half-turn of the cross-section, so that it breaks the tie of the empty guide one way or the other
_X0 = GUIDE.points.detach().clone()
_ON_ZMIN = _X0[:, 2].abs() <= 1e-12
SHIFT = torch.zeros_like(_X0)
SHIFT[:, 0] = torch.where(_ON_ZMIN, 0.1 * torch.sin(math.pi * _X0[:, 0] / 2) * (1 + _X0[:, 1]),
                          torch.zeros((), dtype=DT))
SHIFT[:, 1] = torch.where(_ON_ZMIN, 0.08 * torch.sin(2 * math.pi * _X0[:, 1]) * (1 + _X0[:, 0] / 2),
                          torch.zeros((), dtype=DT))


def _deformed(p, reference=None):
    """The modes of the port zmin of the empty guide, with its vertices moved by ``p * SHIFT``."""
    GUIDE.points = _X0 + p * SHIFT
    try:
        return port_modes(GUIDE, "zmin", K0, n_modes=5, reference=reference)
    finally:
        GUIDE.points = _X0


def test_a_sweep_over_the_points():
    # catches: a reference refused where only the points of the port moved (its DOFs still correspond), and an
    # alignment or its derivatives that fail in the points: the port zmin of the empty guide deformed in its plane by
    # p * SHIFT. At p = 0 its largest DOFs tie (the half-turn symmetry), so the default normalisation flips modes
    # between p = +h and -h; with one reference, central differences of the aligned outputs across p = 0 equal the
    # forward derivative there, and reverse mode, torch.func.grad and torch.func.jvp equal forward mode
    h = 1e-7
    plus, minus = _deformed(h), _deformed(-h)
    e = [m.vectors / torch.sqrt(m.norms + 0j) for m in (plus, minus)]
    flips = [j for j in range(5) if float((e[0][:, j].conj() * e[1][:, j]).sum().real) < 0]
    reference = _deformed(h, plus)
    aligned = [_deformed(sign * h, reference) for sign in (1, -1)]
    assert all(bool(m.aligned.all()) for m in aligned)
    fd = (_aligned_outputs(aligned[0]) - _aligned_outputs(aligned[1])) / (2 * h)
    with fwAD.dual_level():
        dual = fwAD.make_dual(torch.tensor(0.0, dtype=DT), torch.tensor(1.0, dtype=DT))
        forward = fwAD.unpack_dual(_aligned_outputs(_deformed(dual, reference))).tangent
    weights = torch.cos(0.37 * torch.arange(forward.numel(), dtype=DT))

    def loss(p):
        return (weights * _aligned_outputs(_deformed(p, reference))).sum()
    p = torch.tensor(0.0, dtype=DT, requires_grad=True)
    (reverse,) = torch.autograd.grad(loss(p), p)
    grad = torch.func.grad(loss)(torch.tensor(0.0, dtype=DT))
    _, jvp = torch.func.jvp(loss, (torch.tensor(0.0, dtype=DT),), (torch.tensor(1.0, dtype=DT),))
    contracted = float((weights * forward).sum())
    scale = float(forward.abs().max())
    print(f"[measure] the points: default modes flipped across the tie {flips}; aligned: finite differences across "
          f"the tie vs forward {float((fd - forward).abs().max()) / scale:.2e} (relative to {scale:.3e}); projection "
          f"reverse {float(reverse):.12e}, func.grad {float(grad):.12e}, func.jvp {float(jvp):.12e}, forward "
          f"{contracted:.12e}")
    assert flips                                                   # the default normalisation jumps here
    assert float((fd - forward).abs().max()) <= 1e-5 * scale
    size = float((weights.abs() * forward.abs()).sum())
    for value in (reverse, grad, jvp):
        assert abs(float(value) - contracted) <= 1e-10 * size


def test_single_precision_inputs_with_a_reference():
    # catches: an alignment that fails for float32 points and k0 (the reference's vectors are stored in complex64), or
    # whose modes or derivatives differ from double precision beyond the rounding of the inputs
    eps = 1 + 0.3 * SLAB
    points = GUIDE.points

    def run(dtype):
        GUIDE.points = points.to(dtype)
        try:
            reference = port_modes(GUIDE, "zmin", torch.tensor(3.28, dtype=dtype), eps=eps.to(dtype), n_modes=6)
            k = torch.tensor(3.3, dtype=dtype, requires_grad=True)
            m = port_modes(GUIDE, "zmin", k, eps=eps.to(dtype), n_modes=6, reference=reference)
            (g,) = torch.autograd.grad(_aligned_outputs(m)[:200].sum(), k)
        finally:
            GUIDE.points = points
        assert bool(m.aligned.all()) and m.vectors.dtype == (torch.complex64 if dtype == torch.float32 else C128)
        assert g.dtype == dtype
        return m, float(g)
    single, g_single = run(torch.float32)
    double, g_double = run(DT)
    vectors = float((single.vectors.to(C128) - double.vectors).abs().max()) / float(double.vectors.abs().max())
    norms = float((single.norms.to(C128) - double.norms).abs().max())
    print(f"[measure] single vs double precision with a reference: vectors {vectors:.2e}, norms {norms:.2e}, "
          f"derivative in k0 {abs(g_single - g_double) / abs(g_double):.2e}")
    assert vectors <= 1e-5 and norms <= 1e-5 and abs(g_single - g_double) <= 1e-5 * abs(g_double)


def test_the_reference_is_a_constant():
    # catches: derivatives that flow into the reference (it chooses the order and the signs only), a reference read
    # from inside a transform of torch.func (computed in the same transform), and a reference batched by vmap that is
    # not refused like the other inputs
    eps = 1 + 0.3 * SLAB
    p = torch.tensor(3.28, dtype=DT, requires_grad=True)
    reference = port_modes(GUIDE, "zmin", p, eps=eps, n_modes=6)
    k = torch.tensor(3.3, dtype=DT, requires_grad=True)
    out = _aligned_outputs(port_modes(GUIDE, "zmin", k, eps=eps, n_modes=6, reference=reference))
    g_k, g_p = torch.autograd.grad(out.sum(), (k, p), allow_unused=True)
    assert g_p is None

    def inside(k):
        ref = port_modes(GUIDE, "zmin", k - 0.02, eps=eps, n_modes=6)
        return _aligned_outputs(port_modes(GUIDE, "zmin", k, eps=eps, n_modes=6, reference=ref)).sum()
    assert float(torch.func.grad(inside)(torch.tensor(3.3, dtype=DT))) == pytest.approx(float(g_k), rel=1e-12)
    fixed = port_modes(GUIDE, "zmin", 3.28, eps=eps, n_modes=6)

    def batched(w):
        ref = copy.copy(fixed)
        ref._X = fixed._X * w
        return port_modes(GUIDE, "zmin", 3.3, eps=eps, n_modes=6, reference=ref).beta
    with pytest.raises(NotImplementedError, match="torch.func.vmap"):
        torch.func.vmap(batched)(torch.tensor([1.0, 2.0], dtype=DT))
