"""Tests of unit 8b, part 3: gradients through ``port_modes`` at simple listed eigenvalues (16.5, 17.1, 17.8),
against central finite differences of the feature itself and, where it exists, an analytic derivative.

* simple listed modes of the loaded guide, real eps (d beta / d eps), lossy eps (Re and Im directions, PyTorch's
  conjugate Wirtinger convention: grad = dL/dRe + i dL/dIm for a real loss), a lossless complex-dtype eps = 4 + 0j
  (the Im direction must survive: no snapping to real for a complex-dtype X_t);
* a scale-dependent output (the columns, normalised by x_{k, i*} = 1, and the source): catches w_k in the right column
  of the bordered adjoint, which scale-invariant outputs cannot see;
* a simple listed mode with degenerate unlisted ones (TE10 of a 2n x n Kuhn mesh of a = 2b: TE20 / TE01 degenerate to
  round-off, asserted with my dense reference): finite (torch.linalg.eig's backward gives NaN) and equal to the
  analytic d beta / d eps = k0^2 / (2 beta) of a homogeneous medium;
* a listed cluster: ValueError when gradients are requested;
* in-plane point perturbations (directional derivative against finite differences) and a rigid normal shift of the
  port plane (zero derivative);
* the profiles in 3-D (profile, admittance_profile) along a rotation, an affine map and an in-plane displacement of a
  turned port (the frame follows the points);
* k0 as a differentiable 0-d tensor;
* forward-mode AD (torch.autograd.forward_ad) along k0, eps, mu and the points: the tangent equals the reverse-mode
  gradient contracted with the direction (the other derivative modes: test_port_modes_derivative_modes.py).

Finite differences: central, relative step 1e-5 (truncation ~1e-10, rounding ~1e-9 relative); tolerances 1e-6
relative unless stated. Skipped with "feature not implemented yet: ..." while ``port_modes`` / ``PortModes`` are
missing.
"""
import math

import numpy as np
import pytest
import torch

from . import _port_modes_cases as C
from . import _port_modes_reference as PM
from . import _port_norm_reference as PR
from ._port_modes_cases import needs_8b
from ._reference import DT

C128 = torch.complex128
W = torch.tensor([1.0, -0.7, 0.4], dtype=DT)


def _loaded_eps(mesh, value):
    mask = PM.cells_where(mesh, lambda x, y, z: y < C.LD)
    one = torch.ones((), dtype=value.dtype if isinstance(value, torch.Tensor) else DT)
    return torch.where(mask, value * one, one)


def _loss_beta(md):
    b = torch.as_tensor(md.beta)
    return (W[:b.shape[0]] * b.real).sum() + 0.3 * (W[:b.shape[0]] * b.imag).sum()


def _fd(fun, p, h):
    return (fun(p + h) - fun(p - h)) / (2 * h)


@needs_8b
def test_gradient_of_simple_modes_wrt_a_real_permittivity():
    # catches (16.5, 17.1): a wrong bordered adjoint (w_k in the bottom row scales d lambda), a missing term
    mesh, _ = C.loaded_layer(2)

    def L(p, grad=False):
        md = C.port_modes(mesh, "port1", C.LK0, eps=_loaded_eps(mesh, p), n_modes=3)
        return _loss_beta(md)
    p = torch.tensor(4.0, dtype=DT, requires_grad=True)
    L(p).backward()
    with torch.no_grad():
        fd = float(_fd(lambda q: L(torch.tensor(q, dtype=DT)), 4.0, 4e-5))
    print("[measure] d L / d eps: autograd %.10e, finite differences %.10e" % (float(p.grad), fd))
    assert abs(float(p.grad) - fd) <= 1e-6 * abs(fd)


@needs_8b
@pytest.mark.parametrize("eps0", [4.0 - 0.4j, 4.0 + 0.0j])
def test_gradient_wrt_a_complex_permittivity(eps0):
    # catches (17.1, 17.8): missing Wirtinger conjugations in the bordered adjoint (wrong sign of the Re or Im part),
    # snapping to real when eps has a complex dtype (the Im direction lost at eps = 4 + 0j). At the lossless point the
    # loss is differentiable from the passive side only (on the active side Im eps > 0 the branch Im beta <= 0 flips
    # beta), so the Im difference there is one-sided towards Im eps < 0 (second order)
    mesh, _ = C.loaded_layer(2)

    def L(p):
        md = C.port_modes(mesh, "port1", C.LK0, eps=_loaded_eps(mesh, torch.tensor(p, dtype=C128)), n_modes=3)
        b = torch.as_tensor(md.beta)
        g = torch.as_tensor(md.gamma)
        return (W * b.real).sum() + 0.3 * (W * b.imag).sum() + 1e-3 * (g[1].real + 2 * g[2].imag)
    p = torch.tensor(eps0, dtype=C128, requires_grad=True)
    md = C.port_modes(mesh, "port1", C.LK0, eps=_loaded_eps(mesh, p), n_modes=3)
    b = torch.as_tensor(md.beta)
    g = torch.as_tensor(md.gamma)
    ((W * b.real).sum() + 0.3 * (W * b.imag).sum() + 1e-3 * (g[1].real + 2 * g[2].imag)).backward()
    grad = complex(p.grad)
    h = 4e-5
    with torch.no_grad():
        d_re = float((L(eps0 + h) - L(eps0 - h)) / (2 * h))
        if eps0.imag == 0:
            f0, f1, f2 = (float(L(eps0 - 1j * t)) for t in (0.0, h, 2 * h))
            d_im = -(-3 * f0 + 4 * f1 - f2) / (2 * h)
        else:
            d_im = float((L(eps0 + 1j * h) - L(eps0 - 1j * h)) / (2 * h))
    print("[measure] eps0 = %s: autograd %s, finite differences (%.8e, %.8e)" % (eps0, grad, d_re, d_im))
    assert abs(d_im) > 1e-3 * abs(d_re), "control: the Im direction matters"
    assert abs(grad.real - d_re) <= 1e-6 * abs(d_re)
    assert abs(grad.imag - d_im) <= (1e-6 if eps0.imag else 1e-4) * max(abs(d_im), abs(d_re))


@needs_8b
def test_gradient_of_scale_dependent_outputs():
    # catches (17.1): w_k (or anything else) in place of u_k = e_{i*} in the right column of the bordered adjoint,
    # which changes the gauge of d x_k: invisible in beta and S, visible in the columns and the source
    mesh, _ = C.loaded_layer(2)
    V = C.FS(mesh, "N1curl", 1)
    vol = PR.volume(V, None)[0]
    c = C.random_complex(7, V.n_dofs)
    amp = torch.tensor([1.0, 0.3 - 0.2j, -0.5j], dtype=C128)

    def L(p, which):
        md = C.port_modes(mesh, "port1", C.LK0, eps=_loaded_eps(mesh, p), n_modes=3)
        port = C.MMWP(vol, "port1", md)
        if which == "columns":
            R = port.columns
            return (c[:, None] * R).sum().real + 0.5 * (c[:, None] * R).sum().imag
        b = port.source(C.LK0, amp)
        return (c * b).sum().real
    for which in ("columns", "source"):
        p = torch.tensor(4.0, dtype=DT, requires_grad=True)
        L(p, which).backward()
        with torch.no_grad():
            fd = float(_fd(lambda q: L(torch.tensor(q, dtype=DT), which), 4.0, 4e-5))
        print("[measure] d %s / d eps: autograd %.10e, finite differences %.10e" % (which, float(p.grad), fd))
        assert abs(float(p.grad) - fd) <= 1e-6 * abs(fd)


def _septa_guide():
    """[0, a] x [0, b], a = 2 cm, b = 1 cm, 10 x 4 Kuhn cells, two vertical PEC septa (interior facets) at x = 0.6 a
    and 0.8 a: a wide region whose TE10 is the fundamental (simple) and two narrow regions that are translates of each
    other on the mesh (every mode of theirs an exact pair, far down the list)."""
    a, b = 0.02, 0.01
    mesh = PM.box(PM.grid(0, a, 10), PM.grid(0, b, 4), PM.grid(0, a / 10, 1))
    septa = torch.cat([PM.plane_facet_ids(mesh, 0, x, (x, 0, -1), (x, b, 1)) for x in (0.6 * a, 0.8 * a)])
    return mesh, septa


@needs_8b
def test_gradient_with_degenerate_unlisted_modes():
    # catches (16.5, 17.1): a backward that divides by lambda_i - lambda_j over the whole spectrum (torch.linalg.eig's:
    # NaN for exactly degenerate unlisted modes); the derivative of the simple fundamental against the analytic
    # k0^2 / (2 beta) of a homogeneous medium (beta^2 = eps k0^2 - kc^2 exactly, also discretely)
    mesh, septa = _septa_guide()
    k0 = PM.k0_of(16e9)
    pec_edges = PR.facet_edges(mesh, septa).reshape(-1)
    ref = PM.DenseModes(mesh, PM.side_facets(mesh, "port1"), k0, degree=1, pec_edges=pec_edges)
    b = ref.beta2.real
    k2 = k0 ** 2
    pairs = [i for i in range(len(b) - 1) if abs(b[i] - b[i + 1]) <= 1e-12 * max(abs(b[i]), k2)]
    assert pairs and abs(b[0] - b[1]) > 0.05 * k2, "control: a simple fundamental, exactly degenerate unlisted pairs"
    E = mesh.entities.n_cell
    p = torch.tensor(2.0, dtype=DT, requires_grad=True)
    md = C.port_modes(mesh, "port1", k0, eps=p * torch.ones(E, dtype=DT), pec=septa, n_modes=1)
    assert C.count(md) == 1
    beta = torch.as_tensor(md.beta)[0]
    beta.real.backward()
    g = float(p.grad)
    want = k0 ** 2 / (2 * float(beta.real.detach()))
    print("[measure] fundamental d beta / d eps: autograd %.12e analytic %.12e (exact pairs at %s)" % (g, want, pairs))
    assert math.isfinite(g) and abs(g - want) <= 1e-9 * abs(want)


@needs_8b
def test_a_listed_cluster_refuses_gradients():
    # catches (16.5, 17.1): gradients through a listed cluster (undefined at a degeneracy) silently returned
    mesh = C.crisscross_square(4)
    E = mesh.entities.n_cell
    p = torch.tensor(1.5, dtype=DT, requires_grad=True)
    with pytest.raises(ValueError):
        C.port_modes(mesh, "port1", PM.k0_of(12e9), eps=p * torch.ones(E, dtype=DT), n_modes=1)
    md = C.port_modes(mesh, "port1", PM.k0_of(12e9), eps=p.detach() * torch.ones(E, dtype=DT), n_modes=1)
    assert C.count(md) == 2                                                  # without gradients: fine


def _fresh_loaded(n, points=None):
    mesh = PM.layer_mesh(C.LA, C.LB, 2 * n, n)
    eps = torch.where(PM.cells_where(mesh, lambda x, y, z: y < C.LD), C.LEPS, 1.0).to(DT)
    if points is not None:
        mesh.points = points
    return mesh, eps


@needs_8b
def test_gradient_wrt_the_points():
    # catches (16.5): point gradients that miss the geometry of the 2-D forms, a frame (o, Q) that does not move with a
    # rigid normal shift of the port plane (which must not change the modes); the directional derivative along an
    # in-plane displacement of the port's vertices against finite differences
    n = 2
    mesh0, eps = _fresh_loaded(n)
    X0 = mesh0.points.detach().clone().to(DT)
    on_port = X0[:, 2].abs() <= 1e-12
    x, y = X0[:, 0], X0[:, 1]
    d = torch.zeros_like(X0)
    d[:, 0] = torch.where(on_port, 0.2 * torch.sin(math.pi * x / C.LA) * (1 + y / C.LB), torch.zeros_like(x))
    d[:, 1] = torch.where(on_port, 0.15 * torch.sin(2 * math.pi * y / C.LB) * (1 + x / C.LA), torch.zeros_like(x))
    d = d * (C.LA / (2 * n))                                         # a fraction of a cell

    def L(points):
        mesh, eps_ = _fresh_loaded(n, points)
        return _loss_beta(C.port_modes(mesh, "port1", C.LK0, eps=eps_, n_modes=3))
    P = X0.clone().requires_grad_(True)
    L(P).backward()
    grad = P.grad.detach()
    directional = float((grad * d).sum())
    with torch.no_grad():
        h = 1e-5
        fd = float((L(X0 + h * d) - L(X0 - h * d)) / (2 * h))
    print("[measure] points: directional autograd %.10e finite differences %.10e" % (directional, fd))
    assert abs(directional - fd) <= 1e-6 * abs(fd)
    shift = torch.zeros_like(X0)
    shift[:, 2] = 1.0
    assert abs(float((grad * shift).sum())) <= 1e-10 * float(grad.abs().sum()) * C.LA


def _rotation(axis, theta):
    """``[3, 3]``: the rotation by ``theta`` about the coordinate axis ``axis``."""
    c, s = math.cos(theta), math.sin(theta)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    R = torch.eye(3, dtype=DT)
    R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
    return R


@needs_8b
def test_gradient_of_the_profiles_when_the_port_plane_turns():
    # catches: a frame (o, axes) taken from the detached points, with which profile and admittance_profile map their
    # 2-D values to 3-D: their gradients missed the turn of the port plane (on a WR-90 guide turned by 0.3 about y, d
    # profile / d theta was 0 by autograd and -13.49 by finite differences; here 7 % off along the rotation and 16 %
    # along the affine map). Directional derivatives of the hybrid fundamental of the loaded guide, turned out of the
    # coordinate planes, along a rotation, an affine map (tilt and shear) and an in-plane displacement of the port's
    # vertices, all of which keep the port planar, against finite differences; beta does not change under the rotation
    n = 2
    mesh0, _ = _fresh_loaded(n)
    X0 = mesh0.points.detach().clone().to(DT)
    P0 = X0 @ (_rotation(1, 0.3) @ _rotation(0, -0.2)).T
    mesh, eps = _fresh_loaded(n, P0)
    md0 = C.port_modes(mesh, "port1", C.LK0, eps=eps, n_modes=1)
    assert md0.kinds == ("hybrid",)                                     # e_z != 0: its 2-D gradient enters g
    _, axes, _ = md0.frame
    on_port = X0[:, 2].abs() <= 1e-12
    x, y = X0[:, 0], X0[:, 1]
    du = torch.where(on_port, 0.2 * torch.sin(math.pi * x / C.LA) * (1 + y / C.LB), torch.zeros_like(x))
    dv = torch.where(on_port, 0.15 * torch.sin(2 * math.pi * y / C.LB) * (1 + x / C.LA), torch.zeros_like(x))
    spin = torch.tensor([[0.0, -0.3, 0.8], [0.3, 0.0, -0.5], [-0.8, 0.5, 0.0]], dtype=DT)        # skew
    affine = torch.tensor([[0.2, 0.7, -0.4], [-0.3, 0.1, 0.6], [0.5, -0.2, 0.3]], dtype=DT)
    directions = {"rotation": P0 @ spin.T, "affine map": P0 @ affine.T,
                  "in-plane": (du[:, None] * axes[:, 0] + dv[:, None] * axes[:, 1]) * (C.LA / (2 * n))}

    def L(points):
        mesh, eps = _fresh_loaded(n, points)
        md = C.port_modes(mesh, "port1", C.LK0, eps=eps, n_modes=1)
        e, g = md.profile(0), md.admittance_profile(0)                  # real; imaginary (propagating)
        w = torch.sin(1.3 * torch.arange(e.numel(), dtype=DT)).reshape(e.shape)
        return (w * e).sum(), (w * g.imag).sum(), torch.as_tensor(md.beta)[0].real
    P = P0.clone().requires_grad_(True)
    values = L(P)
    grads = [torch.autograd.grad(value, P, retain_graph=True)[0] for value in values]
    h = 1e-5
    for name, d in directions.items():
        with torch.no_grad():
            fds = [float((a - b) / (2 * h)) for a, b in zip(L(P0 + h * d), L(P0 - h * d))]
        for what, grad, fd in zip(("profile", "admittance_profile", "beta"), grads, fds):
            directional = float((grad * d).sum())
            print("[measure] %s, %s: directional autograd %.10e finite differences %.10e" % (name, what, directional,
                                                                                            fd))
            if name == "rotation" and what == "beta":                   # zero: round-off of the terms
                assert abs(directional) <= 1e-12 * float((grad * d).abs().sum())
            else:
                assert abs(directional - fd) <= 1e-6 * abs(fd)


@needs_8b
def test_gradient_wrt_k0():
    # catches (16.5): k0 entering A_tt and B_zz without its graph
    mesh, eps = C.loaded_layer(2)

    def L(k):
        return _loss_beta(C.port_modes(mesh, "port1", k, eps=eps, n_modes=3))
    k = torch.tensor(C.LK0, dtype=DT, requires_grad=True)
    L(k).backward()
    with torch.no_grad():
        fd = float(_fd(lambda q: L(torch.tensor(q, dtype=DT)), C.LK0, 1e-5 * C.LK0))
    print("[measure] d L / d k0: autograd %.10e finite differences %.10e" % (float(k.grad), fd))
    assert abs(float(k.grad) - fd) <= 1e-6 * abs(fd)


@needs_8b
def test_forward_mode_matches_reverse_mode():
    # catches: forward-mode AD returning no tangent or a wrong one (the tangent of beta was None, where reverse mode
    # gives d Re beta / d k0 = 1.278; then NotImplementedError): along k0, eps, mu and an in-plane displacement of the
    # points, the forward tangent of beta, gamma and the normalised vectors equals the reverse-mode gradient contracted
    # with the direction (the other derivative modes: test_port_modes_derivative_modes.py)
    import torch.autograd.forward_ad as fwAD
    from tensormesh.mesh import structured_box

    mesh = structured_box((0, 0, 0), (2, 1, 0.5), cells=(4, 2, 1))
    E = int(mesh.elements().shape[0])
    one = torch.ones((), dtype=DT)
    p0 = mesh.points.detach().clone().to(DT)
    in_plane = torch.stack([torch.sin(3 * p0[:, 1]) * p0[:, 0], torch.cos(2 * p0[:, 0]) * p0[:, 1], 0 * p0[:, 2]], 1)
    primals = dict(k0=2.5 * one, eps=2 * torch.ones(E, dtype=DT), mu=1.5 * one, points=p0)
    directions = dict(k0=one, eps=torch.linspace(0.5, 1.5, E, dtype=DT), mu=one, points=in_plane)

    def outputs(name, value):
        args = dict(k0=2.5, eps=None, mu=None)
        mesh.points = value if name == "points" else p0
        try:
            if name != "points":
                args[name] = value
            md = C.port_modes(mesh, "zmin", args.pop("k0"), n_modes=2, **args)
            return torch.cat([md.beta.real, md.gamma.real, md.gamma.imag, md.vectors[md.free_dofs].real.reshape(-1)])
        finally:
            mesh.points = p0
    for name, primal in primals.items():
        with fwAD.dual_level():
            tangent = fwAD.unpack_dual(outputs(name, fwAD.make_dual(primal, directions[name]))).tangent
        weights = torch.cos(1.1 * torch.arange(tangent.numel(), dtype=DT))
        value = primal.clone().requires_grad_(True)
        (grad,) = torch.autograd.grad((weights * outputs(name, value)).sum(), value)
        reverse, forward = float((grad * directions[name]).sum()), float((weights * tangent).sum())
        print("[measure] %s: reverse %.12e forward %.12e" % (name, reverse, forward))
        assert abs(forward - reverse) <= 1e-12 * float((weights.abs() * tangent.abs()).sum())
        if name == "k0":
            assert float(tangent[0]) == pytest.approx(1.27822703377, rel=1e-9)
