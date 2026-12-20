"""Derivative modes of the numerical port modes: reverse mode, forward mode, the transforms of ``torch.func`` and second
derivatives, against central finite differences and against each other.

* ``beta``, ``gamma``, the norms, the normalised DOF vectors and functionals (the loads ``r_k`` of the modes, scaled by
  ``x_k[i*] = 1``), a profile, and the source of a ``MultiModeWavePort`` on the modes, in ``k0``, a real and a lossy
  permittivity, the permeability and the points: the forward-mode tangent (``torch.autograd.forward_ad``) and
  ``torch.func.jvp`` against finite differences, the reverse-mode gradient of a projection (``backward``) and
  ``torch.func.grad`` against the forward tangent contracted with the same weights;
* the S-parameters of a two-port guide with five modes per port: reverse mode and the forward tangent of all entries
  against finite differences;
* second derivatives, for real and for lossy materials: a double backward against finite differences of the reverse
  gradient, ``torch.func.hessian``, forward over reverse (``jacfwd(jacrev)``) and reverse over reverse;
* single-precision inputs (``float32`` points and ``k0``, a ``complex64`` permittivity) against double precision;
* forward mode over forward mode (``jacfwd(jacfwd)``, ``jvp`` of ``jvp``) raises ``NotImplementedError`` while every
  composition with reverse mode agrees; ``torch.func.vmap`` over ``k0``, the materials or the points raises
  ``NotImplementedError`` (over an unrelated tensor it runs); a listed degenerate cluster refuses every derivative mode.

Finite differences: central, relative step 1e-5 (truncation ~1e-10, rounding ~1e-10 relative); tolerances 1e-6
relative to the largest entry. Forward and reverse mode solve transposed bordered systems: they agree to round-off.
"""
import math
import sys

import pytest
import torch
import torch.autograd.forward_ad as fwAD

from tensormesh.mesh import structured_box
from tensormesh.space import (CurlCurl, FunctionSpace, MultiModeWavePort, PortSystem, TimeHarmonicMaxwell,
                              VectorMass, port_modes)

from . import _port_modes_cases as C
from . import _port_modes_reference as PM

DT, C128 = torch.float64, torch.complex128
WALLS = ["xmin", "xmax", "ymin", "ymax"]


def _guide(cells):
    """A rectangular guide from (0, 0, 0) to (2, 1, 0.5): PEC walls around the ports ``zmin`` and ``zmax``."""
    return structured_box((0, 0, 0), (2, 1, 0.5), cells=cells)


def _centroids(mesh):
    return mesh.points[mesh.elements()].mean(1)


def _flat(*values):
    """The real and imaginary parts of tensors, flattened into one real vector."""
    parts = []
    for v in values:
        v = torch.as_tensor(v)
        parts += [v.real.reshape(-1).to(DT), v.imag.reshape(-1).to(DT)] if v.is_complex() else [v.reshape(-1).to(DT)]
    return torch.cat(parts)


# --------------------------------------------------------------------------------------------------------------------
# beta, gamma, the normalised loads and a port's source
# --------------------------------------------------------------------------------------------------------------------
MESH = _guide((6, 3, 1))
LOAD = _centroids(MESH)[:, 1] < 0.5                    # a dielectric slab in the lower half of the cross-section
K0 = 4.0
N_MODES = 3
X0 = MESH.points.detach().clone().to(DT)
ON_PORT = X0[:, 2].abs() <= 1e-12
SHIFT = torch.zeros_like(X0)                            # an in-plane displacement of the port's vertices
SHIFT[:, 0] = torch.where(ON_PORT, 0.1 * torch.sin(math.pi * X0[:, 0] / 2) * (1 + X0[:, 1]), torch.zeros_like(X0[:, 0]))
SHIFT[:, 1] = torch.where(ON_PORT, 0.08 * torch.sin(2 * math.pi * X0[:, 1]) * (1 + X0[:, 0] / 2),
                          torch.zeros_like(X0[:, 0]))
AMPLITUDES = torch.tensor([1.0, 0.4 - 0.3j, -0.6j], dtype=C128)

#: name -> (value of the parameter, port_modes arguments as a function of it)
PARAMETERS = {
    "k0": (K0, lambda p: dict(k0=p, eps=torch.where(LOAD, 3.0, 1.0).to(DT))),
    "real eps": (3.0, lambda p: dict(k0=K0, eps=torch.where(LOAD, p, torch.ones((), dtype=DT)))),
    "lossy eps": (3.0, lambda p: dict(k0=K0, eps=torch.where(LOAD, p * (1 - 0.1j), torch.ones((), dtype=C128)))),
    "Im eps": (-0.2, lambda p: dict(k0=K0, eps=torch.where(LOAD, 3.0 + 1j * p, torch.ones((), dtype=C128)))),
    "mu": (1.3, lambda p: dict(k0=K0, eps=torch.where(LOAD, 3.0, 1.0).to(DT), mu=p)),
    "points": (0.0, lambda p: dict(k0=K0, eps=torch.where(LOAD, 3.0, 1.0).to(DT), points=X0 + p * SHIFT)),
}


def _modes(name, p, port=False):
    """The modes at the parameter ``p`` (and a MultiModeWavePort on them, on a volume at the same points)."""
    kwargs = PARAMETERS[name][1](p)
    points = kwargs.pop("points", X0)
    MESH.points = points
    try:
        md = port_modes(MESH, "zmin", kwargs.pop("k0"), n_modes=N_MODES, **kwargs)
        if not port:
            return md
        volume = TimeHarmonicMaxwell.from_spaces({"E": FunctionSpace(MESH, "N1curl", 1)})
        return md, MultiModeWavePort(volume, "zmin", md)
    finally:
        MESH.points = X0


def _outputs(md):
    """beta, gamma, the norms, the normalised vectors and functionals on the free DOFs and the profile of mode 1."""
    free = md.free_dofs
    return _flat(md.beta, md.gamma, md.norms, md.vectors[free], md.functionals[free], md.profile(1))


def _source(name, p):
    """The source 2 R a of a MultiModeWavePort on the modes (the loads it drives the volume with)."""
    md, port = _modes(name, p, port=True)
    return _flat(port.source(md.k0, AMPLITUDES))


def _scalar(p):
    return torch.as_tensor(p, dtype=DT)


def _central(fun, p0, h):
    with torch.no_grad():
        return (fun(_scalar(p0 + h)) - fun(_scalar(p0 - h))) / (2 * h)


def _tangent(fun, p0):
    with fwAD.dual_level():
        return fwAD.unpack_dual(fun(fwAD.make_dual(_scalar(p0), _scalar(1.0)))).tangent


def _gradient(fun, p0, weights):
    p = _scalar(p0).requires_grad_(True)
    (grad,) = torch.autograd.grad((weights * fun(p)).sum(), p)
    return float(grad)


@pytest.mark.parametrize("name", list(PARAMETERS))
def test_forward_reverse_and_torch_func_agree_on_the_modes(name):
    # catches: a forward-mode tangent that is lost or wrong (None on beta and -1e-30 on Im gamma before), a tangent
    # rule that is not the transpose of the reverse rule (the gauge x_k[i*] = 1 of the vectors), a missing transform
    # of torch.func (storage-access error before), a Wirtinger slip for complex materials
    p0 = PARAMETERS[name][0]
    h = 1e-5 * max(abs(p0), 1.0)

    def fun(p):
        return _outputs(_modes(name, p))
    fd = _central(fun, p0, h)
    forward = _tangent(fun, p0)
    _, jvp = torch.func.jvp(fun, (_scalar(p0),), (_scalar(1.0),))
    scale = float(fd.abs().max())
    assert scale > 0 and forward is not None
    print("[measure] %s: forward vs finite differences %.2e, func.jvp vs forward %.2e (relative to %.3e)"
          % (name, float((forward - fd).abs().max()) / scale, float((jvp - forward).abs().max()) / scale, scale))
    assert float((forward - fd).abs().max()) <= 1e-6 * scale
    assert float((jvp - forward).abs().max()) <= 1e-12 * scale
    weights = torch.sin(1.7 * torch.arange(fd.numel(), dtype=DT) + 0.3)
    reverse = _gradient(fun, p0, weights)
    func_grad = float(torch.func.grad(lambda p: (weights * fun(p)).sum())(_scalar(p0)))
    contracted = float((weights * forward).sum())
    print("[measure] %s: projection: reverse %.12e, func.grad %.12e, forward %.12e, finite differences %.12e"
          % (name, reverse, func_grad, contracted, float((weights * fd).sum())))
    size = float((weights.abs() * forward.abs()).sum())
    assert abs(reverse - contracted) <= 1e-12 * size
    assert abs(func_grad - reverse) <= 1e-12 * size


@pytest.mark.parametrize("name", ["k0", "lossy eps", "points"])
def test_forward_and_reverse_agree_on_the_source_of_a_port(name):
    # catches: tangents lost between the modes and the port (the source 2 R a, scaled by x_k[i*] = 1)
    p0 = PARAMETERS[name][0]
    h = 1e-5 * max(abs(p0), 1.0)

    def fun(p):
        return _source(name, p)
    fd = _central(fun, p0, h)
    forward = _tangent(fun, p0)
    scale = float(fd.abs().max())
    weights = torch.cos(0.9 * torch.arange(fd.numel(), dtype=DT))
    reverse = _gradient(fun, p0, weights)
    contracted = float((weights * forward).sum())
    print("[measure] %s: source: forward vs finite differences %.2e; reverse %.12e, forward %.12e"
          % (name, float((forward - fd).abs().max()) / scale, reverse, contracted))
    assert float((forward - fd).abs().max()) <= 1e-6 * scale
    assert abs(reverse - contracted) <= 1e-12 * float((weights.abs() * forward.abs()).sum())


def test_forward_mode_on_the_coarse_guide():
    # TE10 of the coarse guide at k0 = 2.5: reverse mode gives d Re beta / d k0 = 1.27822703377 (= finite differences);
    # without a forward-mode rule, forward mode gave no tangent on beta and -1.15e-30 on Im gamma (gamma = i beta), and
    # torch.func.jvp a storage-access error
    mesh = _guide((4, 2, 1))
    one = torch.ones((), dtype=DT)
    with fwAD.dual_level():
        md = port_modes(mesh, "zmin", fwAD.make_dual(2.5 * one, one), n_modes=1)
        d_beta = fwAD.unpack_dual(md.beta).tangent
        d_gamma = fwAD.unpack_dual(md.gamma).tangent
    _, jvp = torch.func.jvp(lambda k: port_modes(mesh, "zmin", k, n_modes=1).beta.real, (2.5 * one,), (one,))
    grad = torch.func.grad(lambda k: port_modes(mesh, "zmin", k, n_modes=1).beta[0].real)(2.5 * one)
    k = (2.5 * one).requires_grad_(True)
    port_modes(mesh, "zmin", k, n_modes=1).beta[0].real.backward()
    print("[measure] d Re beta / d k0: reverse %.12f, forward %.12f, func.jvp %.12f, func.grad %.12f; d Im gamma / d k0 "
          "%.12f" % (float(k.grad), float(d_beta[0].real), float(jvp[0]), float(grad), float(d_gamma[0].imag)))
    for value in (float(k.grad), float(d_beta[0].real), float(jvp[0]), float(grad), float(d_gamma[0].imag)):
        assert value == pytest.approx(1.27822703377, rel=1e-9)


# --------------------------------------------------------------------------------------------------------------------
# the S-parameters
# --------------------------------------------------------------------------------------------------------------------
GUIDE = _guide((4, 2, 2))
SLAB = ((_centroids(GUIDE)[:, 0] - 1) + 0.4 * (_centroids(GUIDE)[:, 1] - 0.5)) * (_centroids(GUIDE)[:, 2] < 0.25)
GUIDE_VOLUME = TimeHarmonicMaxwell.from_spaces({"E": FunctionSpace(GUIDE, "N1curl", 1)})
GUIDE_S = GUIDE_VOLUME(func=CurlCurl.forward, scalar_data={"nu": 1.0})
GUIDE_PEC = GUIDE_VOLUME.layout.boundary_mask("E", selector=WALLS[0])
for _wall in WALLS[1:]:
    GUIDE_PEC = GUIDE_PEC | GUIDE_VOLUME.layout.boundary_mask("E", selector=_wall)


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


def _sparameters(delta, k0=4.75):
    """S [10, 10] of the guide with eps = 1 + delta ((x - 1) + 0.4 (y - 0.5)) for z < 0.25, five modes per port."""
    eps = 1 + delta * SLAB
    ports = [MultiModeWavePort(GUIDE_VOLUME, side, port_modes(GUIDE, side, k0, eps=eps, n_modes=5))
             for side in ("zmin", "zmax")]
    system = PortSystem(GUIDE_S, ports)
    M = GUIDE_VOLUME(func=VectorMass.forward, element_data={"c": eps})
    return system.sparameters(GUIDE_S - k0 ** 2 * M, k0, _dense_solve(system.mask(GUIDE_PEC)))


def test_forward_and_reverse_mode_of_the_sparameters():
    # catches: S-parameters whose forward tangents miss the modes' (the bordered tangent solve), a reverse gradient
    # that differs from the forward tangent
    d0, h = 0.3, 1e-5
    fd = _central(_sparameters, d0, h)
    forward = _tangent(_sparameters, d0)
    scale = float(fd.abs().max())
    weights = torch.sin(1.3 * torch.arange(fd.numel(), dtype=DT)).reshape(fd.shape) * (1 + 0.5j)

    def projection(S):
        return (weights * S).real.sum()
    p = _scalar(d0).requires_grad_(True)
    (reverse,) = torch.autograd.grad(projection(_sparameters(p)), p)
    contracted, by_fd = float(projection(forward)), float(projection(fd))
    print("[measure] S [10, 10]: forward vs finite differences %.2e (relative to %.3e); projection: reverse %.12e, "
          "forward %.12e, finite differences %.12e" % (float((forward - fd).abs().max()) / scale, scale, float(reverse),
                                                        contracted, by_fd))
    assert float((forward - fd).abs().max()) <= 1e-6 * scale
    assert abs(float(reverse) - contracted) <= 1e-11 * float((weights.abs() * forward.abs()).sum())


def test_second_derivatives_of_the_sparameters():
    # catches: a backward that cannot be differentiated again (RuntimeError before) or whose second derivative misses
    # the derivative of the eigenpairs inside the bordered adjoint
    d0, h = 0.3, 1e-5

    def first(d):
        p = _scalar(d).requires_grad_(True)
        S = _sparameters(p)
        (g,) = torch.autograd.grad(S[5, 1].real + 0.5 * S[6, 0].imag, p, create_graph=True)
        return p, g
    p, g = first(d0)
    (second,) = torch.autograd.grad(g, p)
    fd = (float(first(d0 + h)[1].detach()) - float(first(d0 - h)[1].detach())) / (2 * h)
    print("[measure] d2 (Re S[5, 1] + Im S[6, 0] / 2) / d delta2: double backward %.12e, finite differences of the "
          "gradient %.12e" % (float(second), fd))
    assert abs(float(second) - fd) <= 1e-6 * abs(fd)


# --------------------------------------------------------------------------------------------------------------------
# second derivatives of the modes
# --------------------------------------------------------------------------------------------------------------------
def test_second_derivatives_of_the_modes():
    # catches: the same, on beta and gamma, with torch.func.hessian (forward over reverse) and a mixed Hessian of k0 and
    # eps, which must be symmetric
    def loss(q):
        md = port_modes(MESH, "zmin", q[0], eps=torch.where(LOAD, q[1], torch.ones((), dtype=DT)), n_modes=N_MODES)
        b, g = md.beta, md.gamma
        return (b.real * torch.tensor([1.0, -0.6, 0.4], dtype=DT)).sum() + 0.2 * g[1].imag + 0.1 * g[2].real
    q0 = torch.tensor([K0, 3.0], dtype=DT)
    q = q0.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(loss(q), q, create_graph=True)
    double = torch.stack([torch.autograd.grad(g[i], q, retain_graph=True)[0] for i in range(2)])
    hessian = torch.func.hessian(loss)(q0)
    fwd_over_rev = torch.func.jacfwd(torch.func.jacrev(loss))(q0)
    fd = torch.zeros(2, 2, dtype=DT)
    for j in range(2):
        step = torch.zeros(2, dtype=DT)
        step[j] = 1e-5 * float(q0[j])
        grads = []
        for sign in (1, -1):
            qq = (q0 + sign * step).requires_grad_(True)
            grads.append(torch.autograd.grad(loss(qq), qq)[0])
        fd[:, j] = (grads[0] - grads[1]) / (2 * step[j])
    scale = float(fd.abs().max())
    print("[measure] Hessian (k0, eps): double backward %s, finite differences %s" % (double.tolist(), fd.tolist()))
    assert float((double - fd).abs().max()) <= 1e-6 * scale
    assert float((double - double.T).abs().max()) <= 1e-10 * scale
    assert float((hessian - double).abs().max()) <= 1e-10 * scale
    assert float((fwd_over_rev - double).abs().max()) <= 1e-10 * scale


def test_second_derivatives_with_lossy_materials():
    # catches: a conjugation slip in the second derivatives of a complex X_t (lossy materials), which the real case
    # above cannot see: the Hessian in k0, Re eps and Im eps of real and imaginary parts of beta, gamma and the norms
    # against finite differences of the reverse gradient, symmetric, and the same by double backward,
    # torch.func.hessian, forward over reverse and reverse over reverse
    w = torch.tensor([1.0, -0.6, 0.4], dtype=DT)

    def loss(q):
        eps = torch.where(LOAD, q[1] + 1j * q[2], torch.ones((), dtype=C128))
        md = port_modes(MESH, "zmin", q[0], eps=eps, n_modes=N_MODES)
        b, g, n = md.beta, md.gamma, md.norms
        return (((b.real + 0.7 * b.imag) + 0.05 * (n.real - n.imag)) * w).sum() + 0.2 * g[1].imag - 0.3 * g[2].real
    q0 = torch.tensor([K0, 3.0, -0.2], dtype=DT)                       # a passive loss, Im eps < 0
    q = q0.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(loss(q), q, create_graph=True)
    double = torch.stack([torch.autograd.grad(g[i], q, retain_graph=True)[0] for i in range(3)])
    others = {"func.hessian": torch.func.hessian(loss)(q0),
              "jacrev(jacrev)": torch.func.jacrev(torch.func.jacrev(loss))(q0),
              "jacrev(jacfwd)": torch.func.jacrev(torch.func.jacfwd(loss))(q0)}
    fd = torch.zeros(3, 3, dtype=DT)
    for j in range(3):
        step = torch.zeros(3, dtype=DT)
        step[j] = 1e-5 * max(abs(float(q0[j])), 1.0)
        grads = []
        for sign in (1, -1):
            qq = (q0 + sign * step).requires_grad_(True)
            grads.append(torch.autograd.grad(loss(qq), qq)[0])
        fd[:, j] = (grads[0] - grads[1]) / (2 * step[j])
    scale = float(fd.abs().max())
    print("[measure] lossy Hessian (k0, Re eps, Im eps): double backward vs finite differences %.2e, asymmetry %.2e "
          "(relative to %.3e); %s" % (float((double - fd).abs().max()) / scale, float((double - double.T).abs().max())
                                      / scale, scale, ", ".join("%s vs double backward %.2e" % (
                                          name, float((value - double).abs().max()) / scale)
                                          for name, value in others.items())))
    assert float((double - fd).abs().max()) <= 1e-6 * scale
    assert float((double - double.T).abs().max()) <= 1e-10 * scale
    for value in others.values():
        assert float((value - double).abs().max()) <= 1e-10 * scale


def test_single_precision_inputs():
    # catches: derivative rules that fail for float32 / complex64 inputs or return a gradient of another dtype: the
    # gradient in k0, a lossy eps and the points, the forward tangent in k0 and the second derivative in k0, against
    # double precision (the modes are computed in double precision from the rounded inputs)
    def derivatives(real, cplx):
        k0 = torch.tensor(K0, dtype=real).requires_grad_(True)
        e = torch.tensor(3.0 - 0.2j, dtype=cplx).requires_grad_(True)
        points = X0.to(real).requires_grad_(True)

        def loss(k, eps_load):
            md = port_modes(MESH, "zmin", k, eps=torch.where(LOAD, eps_load, torch.ones((), dtype=cplx)),
                            n_modes=N_MODES)
            return (md.beta.real + 0.3 * md.beta.imag).sum() + 0.2 * md.gamma[1].imag
        MESH.points = points
        try:
            gk, ge, gp = torch.autograd.grad(loss(k0, e), (k0, e, points), create_graph=True)
            (hk,) = torch.autograd.grad(gk, k0)
            with fwAD.dual_level():
                tk = fwAD.unpack_dual(loss(fwAD.make_dual(k0.detach(), torch.ones((), dtype=real)), e.detach())).tangent
        finally:
            MESH.points = X0
        assert (gk.dtype, ge.dtype, gp.dtype, hk.dtype) == (real, cplx, real, real)
        return [v.detach().to(C128 if v.is_complex() else DT) for v in (gk, ge, gp, hk, tk)]
    single = derivatives(torch.float32, torch.complex64)
    double = derivatives(DT, C128)
    for name, a, b in zip(("d/dk0", "d/deps", "d/dpoints", "d2/dk02", "forward d/dk0"), single, double):
        error = float((a - b).abs().max()) / float(b.abs().max())
        print("[measure] single vs double precision inputs, %s: %.2e" % (name, error))
        assert error <= 1e-5


# --------------------------------------------------------------------------------------------------------------------
# what is refused
# --------------------------------------------------------------------------------------------------------------------
def test_the_count_of_forward_mode_transforms():
    # catches: a PyTorch whose interpreter stack of torch.func no longer reads as the check of forward over forward
    # expects (0 outside torch.func and under torch.autograd.forward_ad, 1 under jvp, jacfwd and hessian, 2 under jvp
    # of jvp and jacfwd of jacfwd)
    count = sys.modules["tensormesh.space.port_modes"]._forward_nesting
    seen = []

    def probe(x):
        seen.append(count())
        return x * x
    one = torch.ones((), dtype=DT)
    probe(one)
    with fwAD.dual_level():
        probe(fwAD.make_dual(one, one))
    torch.func.grad(probe)(one)
    torch.func.jvp(probe, (one,), (one,))
    torch.func.jacfwd(probe)(one)
    torch.func.hessian(probe)(one)
    torch.func.jacrev(torch.func.jacfwd(probe))(one)
    torch.func.jvp(lambda x: torch.func.jvp(probe, (x,), (one,))[1], (one,), (one,))
    torch.func.jacfwd(torch.func.jacfwd(probe))(one)
    assert seen == [0, 0, 0, 1, 1, 1, 1, 2, 2]


def test_forward_over_forward_raises():
    # catches: torch.func.jvp of jvp and jacfwd of jacfwd returning a wrong second derivative without notice (-0.8354
    # instead of -0.3241 for d2 Re beta / d k0^2 below: PyTorch runs the forward-mode rule of an autograd function
    # with forward-mode AD switched off, which drops the outer tangent inside the rule), while every composition with
    # reverse mode agrees with the double backward (= finite differences of the gradient, -0.32408901912)
    mesh = _guide((4, 2, 1))
    one = torch.ones((), dtype=DT)
    k0 = 2.5 * one

    def f(k):
        return port_modes(mesh, "zmin", k, n_modes=1).beta[0].real
    func = torch.func
    k = k0.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(f(k), k, create_graph=True)
    (double,) = torch.autograd.grad(g, k)
    with fwAD.dual_level():
        kd = fwAD.make_dual(k0.clone().requires_grad_(True), one)
        (gd,) = torch.autograd.grad(f(kd), kd, create_graph=True)
        forward_over_backward = fwAD.unpack_dual(gd).tangent
    supported = {"func.hessian": func.hessian(f)(k0), "jacfwd(jacrev)": func.jacfwd(func.jacrev(f))(k0),
                 "jacrev(jacfwd)": func.jacrev(func.jacfwd(f))(k0), "jacrev(jacrev)": func.jacrev(func.jacrev(f))(k0),
                 "jvp of grad": func.jvp(func.grad(f), (k0,), (one,))[1],
                 "forward_ad over backward": forward_over_backward}
    supported = {name: float(value.detach()) for name, value in supported.items()}
    print("[measure] d2 Re beta / d k0^2: double backward %.12f; %s" % (float(double), ", ".join(
        "%s %.12f" % item for item in supported.items())))
    assert float(double) == pytest.approx(-0.324089019092, rel=1e-9)
    for value in supported.values():
        assert value == pytest.approx(float(double), rel=1e-12)
    nested = [lambda: func.jacfwd(func.jacfwd(f))(k0),
              lambda: func.jvp(lambda k: func.jvp(f, (k,), (one,))[1], (k0,), (one,))[1],
              lambda: func.jacfwd(func.hessian(f))(k0),
              # the direction of the inner jvp depends on the outer variable: d/da (f'(k0) a) = f'(k0)
              lambda: func.jvp(lambda a: func.jvp(f, (k0,), (a,))[1], (one,), (one,))[1]]
    for thunk in nested:
        with pytest.raises(NotImplementedError, match="forward mode over forward mode"):
            thunk()


def test_forward_mode_is_refused_where_the_count_cannot_be_read(monkeypatch):
    # catches: a PyTorch that no longer exposes the interpreter stack of torch.func, under which forward over forward
    # would go unnoticed: every forward-mode derivative then raises, reverse mode is unaffected
    monkeypatch.setattr(sys.modules["tensormesh.space.port_modes"], "_forward_nesting", lambda: None)
    mesh = _guide((4, 2, 1))
    one = torch.ones((), dtype=DT)
    with fwAD.dual_level(), pytest.raises(NotImplementedError, match="does not expose"):
        port_modes(mesh, "zmin", fwAD.make_dual(2.5 * one, one), n_modes=1)
    with pytest.raises(NotImplementedError, match="does not expose"):
        torch.func.jvp(lambda k: port_modes(mesh, "zmin", k, n_modes=1).beta, (2.5 * one,), (one,))
    k = (2.5 * one).requires_grad_(True)
    port_modes(mesh, "zmin", k, n_modes=1).beta[0].real.backward()
    assert float(k.grad) == pytest.approx(1.27822703377, rel=1e-9)


def test_vmap_raises():
    # catches: a vmap that fails deep inside (.item() or data-dependent control flow) or batches wrongly
    eps = torch.where(LOAD, 3.0, 1.0).to(DT)
    with pytest.raises(NotImplementedError, match="torch.func.vmap"):
        torch.func.vmap(lambda k: port_modes(MESH, "zmin", k, eps=eps, n_modes=1).beta)(torch.tensor([3.9, 4.0]).to(DT))
    with pytest.raises(NotImplementedError, match="torch.func.vmap"):
        torch.func.vmap(lambda e: port_modes(MESH, "zmin", K0, eps=e, n_modes=1).beta)(torch.stack([eps, 1.1 * eps]))
    with pytest.raises(NotImplementedError, match="torch.func.vmap"):
        torch.func.vmap(lambda m: port_modes(MESH, "zmin", K0, eps=eps, mu=m, n_modes=1).beta)(
            torch.tensor([1.0, 1.2], dtype=DT))

    def over_points(points):
        MESH.points = points
        try:
            return port_modes(MESH, "zmin", K0, eps=eps, n_modes=1).beta
        finally:
            MESH.points = X0
    with pytest.raises(NotImplementedError, match="torch.func.vmap"):
        torch.func.vmap(over_points)(torch.stack([X0, X0 + 0.01 * SHIFT]))
    # over a tensor that does not reach port_modes, vmap runs
    beta = port_modes(MESH, "zmin", K0, eps=eps, n_modes=1).beta
    scaled = torch.func.vmap(lambda w: w * port_modes(MESH, "zmin", K0, eps=eps, n_modes=1).beta)(
        torch.tensor([1.0, 2.0], dtype=DT))
    assert torch.equal(scaled, torch.stack([beta, 2 * beta]))


def test_a_listed_cluster_refuses_every_derivative_mode():
    # catches: derivatives through a degenerate listed cluster (undefined there) returned in forward mode or under
    # torch.func while reverse mode refuses them
    mesh = C.crisscross_square(4)                      # C4v-symmetric: TE10 and TE01 form one listed cluster
    k0 = PM.k0_of(12e9)
    assert port_modes(mesh, "port1", k0, n_modes=1).clusters == ((0, 1),)
    one = torch.ones((), dtype=DT)
    with pytest.raises(ValueError, match="degenerate clusters"):
        port_modes(mesh, "port1", (k0 * one).requires_grad_(True), n_modes=1)
    with fwAD.dual_level(), pytest.raises(ValueError, match="degenerate clusters"):
        port_modes(mesh, "port1", fwAD.make_dual(k0 * one, one), n_modes=1)
    for transform in (lambda f: torch.func.jvp(f, (k0 * one,), (one,)), lambda f: torch.func.grad(f)(k0 * one)):
        with pytest.raises(ValueError, match="degenerate clusters"):
            transform(lambda k: port_modes(mesh, "port1", k, n_modes=1).beta[0].real)
