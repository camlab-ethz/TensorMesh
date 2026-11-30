"""State, batching, derivatives and devices of ``ConservationLaw`` and the ready-made laws.

Specification: section 2.2 (the state, the nn.Module rules, update_points, caches, load_state_dict),
section 2.3 (parameters), section 9 items 4, 5, 8 and 13, and test 11 of section 5: batched states equal a
loop; gradients of a scalar function of rhs with respect to the state, to parameters of the flux (gamma,
the velocity: a tensor that requires grad and an nn.Parameter) and to the points against directional
finite differences; a double backward away from the kinks of the fluxes; float32; CUDA (guarded);
update_points, in-place changes of the points, casts and moves, state_dict and load_state_dict (the mesh
untouched), deepcopy, inference_mode followed by autograd; errors of calls; a time-dependent law through
a multi-stage step and the derivative of a step with respect to dt.

References: my dense residual and exact mass at the points in question (``_reference_dg.py``), finite
differences, my own Shu-Osher step -- never the law at other settings, except where a property relates two
calls of the law (batch = loop, a copy = the original).
"""
import copy
import math
import pickle

import pytest
import torch
import torch.nn as nn

from ..space import _reference as R
from . import _laws as L
from . import _reference_dg as G
from ._reference_dg import DT, close, needs_dg

pytestmark = needs_dg


def gen(seed):
    return torch.Generator().manual_seed(seed)


def euler(V, **kwargs):
    return G.dg("CompressibleEuler").from_space(V, **kwargs)


def advection(V, velocity, **kwargs):
    return G.dg("LinearAdvection").from_space(V, velocity, **kwargs)


def moved(points, seed, size=0.03):
    """Points moved smoothly (a small sine displacement keeps every cell valid)."""
    p = points.detach().clone()
    D = p.shape[1]
    phase = torch.rand(D, generator=gen(seed), dtype=DT) * 3
    return p + size * torch.sin(1.3 * p.roll(1, 1) + phase)


def direction_avoiding(mesh, candidates):
    """The candidate velocity with the largest min |v . n| over the facet quadrature points (so that no
    |v . n| kink lies near the states of the gradient tests); the minimum must be at least 0.05."""
    G_ = R.trace_geometry(mesh, torch.arange(mesh.entities.n_facet), 3)
    best, value = None, -1.0
    for v in candidates:
        v = torch.tensor(v, dtype=DT)
        m = float((G_["normal"] @ v).abs().min())
        if m > value:
            best, value = v, m
    assert value > 0.05, "control: no candidate direction avoids the facet normals (%.3g)" % value
    return best


# ======================================================================================
# batches
# ======================================================================================
# catches (2.2, test 11): batch dimensions mixed with the DOF or component axes, user functions called with
# the batch flattened wrongly, a mass or a time step over the batch done wrongly: residual, rhs, mass,
# mass_inverse, integral and error of a [2, 3, n_dofs, C] state equal the loop over the batch; time_step is
# the minimum over it
@pytest.mark.parametrize("which", ["scalar", "euler-hllc"])
def test_batched_states_equal_a_loop(which):
    name = "hand2c"
    if which == "scalar":
        law = L.scalar_law(name, 1)
        U = torch.randn(2, 3, law.n_dofs, 1, generator=gen(1), dtype=DT) * 0.5
    else:
        V = L.space(name, 1)
        law = euler(V, riemann="hllc", conditions={"boundary": "wall"})
        U = torch.stack([torch.stack([L.euler_state(V, seed=10 * i + j) for j in range(3)]) for i in range(2)])
    fn = lambda x: torch.sin(x[..., :1]).expand(tuple(x.shape[:-1]) + (law.components,))  # noqa: E731
    out = {m: getattr(law, m)(U, 0.2) for m in ("residual", "rhs", "volume_residual", "facet_residual")}
    out["mass"], out["mass_inverse"], out["integral"] = law.mass(U), law.mass_inverse(U), law.integral(U)
    out["error"] = law.error(U, fn)
    for i in range(2):
        for j in range(3):
            u = U[i, j]
            for m in ("residual", "rhs", "volume_residual", "facet_residual"):
                close(out[m][i, j], getattr(law, m)(u, 0.2), what="%s, batch (%d, %d)" % (m, i, j))
            close(out["mass"][i, j], law.mass(u), what="mass")
            close(out["mass_inverse"][i, j], law.mass_inverse(u), what="mass_inverse")
            close(out["integral"][i, j], law.integral(u), what="integral")
            close(out["error"][i, j], law.error(u, fn), what="error")
    each = [float(law.time_step(U[i, j], 0.2)) for i in range(2) for j in range(3)]
    assert float(law.time_step(U, 0.2)) == pytest.approx(min(each), rel=1e-12)


# ======================================================================================
# derivatives
# ======================================================================================
def _check_directional(J, x, d, eps=1e-6, rtol=1e-6, what=""):
    xx = x.detach().clone().requires_grad_(True)
    g = torch.autograd.grad(J(xx), xx)[0]
    got = float((g * d).sum())
    fd = (float(J(x + eps * d)) - float(J(x - eps * d))) / (2 * eps)
    assert abs(got - fd) <= rtol * max(1.0, abs(fd)), "%s: autograd %.10g, finite differences %.10g" % (what, got, fd)
    return got


def _check_second(J, x, d, eps=1e-5, rtol=1e-5, what=""):
    xx = x.detach().clone().requires_grad_(True)
    g = torch.autograd.grad(J(xx), xx, create_graph=True)[0]
    if g.requires_grad:
        h = torch.autograd.grad((g * d).sum(), xx, allow_unused=True)[0]
        got = 0.0 if h is None else float((h * d).sum())
    else:                                       # a gradient that does not depend on x: J is linear
        got = 0.0

    def first(y):
        yy = y.detach().clone().requires_grad_(True)
        return float((torch.autograd.grad(J(yy), yy)[0] * d).sum())
    fd = (first(x + eps * d) - first(x - eps * d)) / (2 * eps)
    assert abs(got - fd) <= rtol * max(1.0, abs(fd)), "%s: second derivative %.10g, FD %.10g" % (what, got, fd)


# catches (test 11): a rhs that is not differentiable in the state (a detached flux, a non-differentiable
# scatter, values recomputed without a graph) or whose second derivative is wrong: directional first and
# second derivatives of sum(w rhs(u)) match finite differences for the scalar law, Euler with both Riemann
# solvers (states with a uniform flow whose |v . n| stays away from zero, subsonic, away from the kinks of
# |.|, max and the HLLC branches) and advection
@pytest.mark.parametrize("which", ["scalar", "euler-rusanov", "euler-hllc", "advection"])
def test_derivatives_with_respect_to_the_state(which):
    name = "hand2c"
    V = L.space(name, 1)
    D = V.dim
    if which == "scalar":
        law = L.scalar_law(name, 1)
        U = L.random_state(V, 1, seed=3, scale=0.4)
    elif which == "advection":
        law = advection(V, direction_avoiding(V.mesh, [[0.8, 0.45], [0.3, -0.9], [0.95, 0.2]]),
                        inflow=lambda x, t: torch.sin(x[..., 0]))
        U = L.random_state(V, 1, seed=4)
    else:
        v = direction_avoiding(V.mesh, [[0.5, 0.3], [0.45, -0.25], [0.2, 0.55], [0.55, 0.1]])
        law = euler(V, riemann=which.split("-")[1], conditions={"boundary": G.euler_conservative(
            torch.tensor(1.0, dtype=DT), v, torch.tensor(1.0, dtype=DT))})
        g = gen(5)
        rho = 1 + 0.05 * torch.rand(V.n_dofs, generator=g, dtype=DT)
        vel = v + 0.01 * torch.randn(V.n_dofs, D, generator=g, dtype=DT)
        U = G.euler_conservative(rho, vel, 1 + 0.05 * torch.rand(V.n_dofs, generator=g, dtype=DT))
    w = torch.randn(U.shape, generator=gen(6), dtype=DT)
    d = torch.randn(U.shape, generator=gen(7), dtype=DT) * 0.1

    def J(u):
        return (w * law.rhs(u, 0.1)).sum()
    _check_directional(J, U, d, what="d/du (%s)" % which)
    _check_second(J, U, d, what="d2/du2 (%s)" % which)


# catches (2.3, test 11): parameters detached -- gamma or the velocity kept as Python floats, converted with
# detach(), copied into a buffer that loses the graph -- and not registered when they are nn.Parameters:
# d sum(w rhs) / d gamma and / d velocity, for a tensor that requires grad (non-leaf) and for an nn.Parameter,
# equal finite differences over laws built with shifted values
@pytest.mark.parametrize("kind", ["tensor", "parameter"])
def test_derivatives_with_respect_to_parameters(kind):
    V = L.space("hand3", 1)
    D = V.dim
    U = L.euler_state(V, seed=8)
    w = torch.randn(U.shape, generator=gen(9), dtype=DT)
    for riemann in ("rusanov", "hllc"):
        if kind == "tensor":
            leaf = torch.tensor(1.4, dtype=DT, requires_grad=True)
            gamma = leaf * 1.0
        else:
            leaf = gamma = nn.Parameter(torch.tensor(1.4, dtype=DT))
        law = euler(V, gamma=gamma, riemann=riemann, conditions={"boundary": "wall"})
        if kind == "parameter":
            assert any(p is gamma for p in law.parameters())
        got = torch.autograd.grad((w * law.rhs(U)).sum(), leaf)[0]
        eps = 1e-6
        fd = (float((w * euler(V, gamma=1.4 + eps, riemann=riemann, conditions={"boundary": "wall"}).rhs(U)).sum())
              - float((w * euler(V, gamma=1.4 - eps, riemann=riemann, conditions={"boundary": "wall"}).rhs(U)).sum())) \
            / (2 * eps)
        assert abs(float(got) - fd) < 1e-6 * max(1.0, abs(fd)) and abs(fd) > 1e-4, (riemann, float(got), fd)
    a0 = direction_avoiding(V.mesh, [[0.7, -0.4, 0.25], [0.6, 0.35, -0.5], [0.8, 0.3, 0.45]])   # no |a . n| kink
    if kind == "tensor":
        leaf = a0.clone().requires_grad_(True)
        velocity = leaf * 1.0
    else:
        leaf = velocity = nn.Parameter(a0.clone())
    Ua = L.random_state(V, 1, seed=10)
    law = advection(V, velocity, inflow=0.5)
    got = torch.autograd.grad((w[..., :1] * law.rhs(Ua)).sum(), leaf)[0]
    d = torch.tensor([0.3, 0.5, -0.2], dtype=DT)
    eps = 1e-6
    fd = (float((w[..., :1] * advection(V, a0 + eps * d, inflow=0.5).rhs(Ua)).sum())
          - float((w[..., :1] * advection(V, a0 - eps * d, inflow=0.5).rhs(Ua)).sum())) / (2 * eps)
    assert abs(float(got @ d) - fd) < 1e-6 * max(1.0, abs(fd)), (float(got @ d), fd)


# catches (2.2, test 11): geometry detached from the points (a cached Jacobian, mass or h used while the
# points require grad, normals or facet weights detached): the directional derivative of sum(w rhs) with
# respect to the points matches finite differences over update_points, for the scalar law and Euler (HLLC),
# straight and curved; and the second derivative for the scalar law
@pytest.mark.parametrize("name", ["hand2c", "hand3"])
def test_derivatives_with_respect_to_the_points(name):
    V = L.space(name, 1)
    mesh = V.mesh
    d = moved(mesh.points, seed=11, size=1.0) - mesh.points
    p0 = mesh.points.detach().clone()
    for which in ("scalar", "euler"):
        if which == "scalar":
            law = L.scalar_law(name, 1)
            U = L.random_state(V, 1, seed=12, scale=0.4)
        else:
            law = euler(V, riemann="hllc", conditions={"boundary": "wall"})
            U = L.euler_state(V, seed=13)
        law.mass(U)                                       # warm caches: they must not be used with grad points
        w = torch.randn(U.shape, generator=gen(14), dtype=DT)

        def J(points):
            law.update_points(points)
            return (w * law.rhs(U, 0.3)).sum()
        _check_directional(J, p0, d, what="d/dpoints (%s)" % which)
        if which == "scalar":
            _check_second(J, p0, d, what="d2/dpoints2")
        law.update_points(p0)


# ======================================================================================
# precision and devices
# ======================================================================================
# catches (2.2): a law that cannot run in float32 or keeps float64 pieces (buffers, caches, temporary
# evaluators) after .float(): rhs, mass, project and time_step of the cast law are float32 and close to the
# float64 values
def test_float32():
    V = L.space("small-tri6c", 1)
    for law, U in ((L.scalar_law("small-tri6c", 1), L.random_state(V, 1, seed=15, scale=0.4)),
                   (euler(V, riemann="hllc", conditions={"boundary": "wall"}), L.euler_state(V, seed=16))):
        ref = law.rhs(U, 0.2)
        dt = law.time_step(U)
        law32 = copy.deepcopy(law).float()
        assert law32.dtype == torch.float32
        r32 = law32.rhs(U.float(), 0.2)
        assert r32.dtype == torch.float32
        close(r32, ref, rtol=1e-4, atol=1e-4, what="float32 rhs")
        assert law32.time_step(U.float()).dtype == torch.float32
        assert float(law32.time_step(U.float())) == pytest.approx(float(dt), rel=1e-4)
        fn = lambda x: torch.cos(x[..., :1]).expand(tuple(x.shape[:-1]) + (law.components,))  # noqa: E731
        close(law32.project(fn), law.project(fn), rtol=1e-4, atol=1e-4, what="float32 project")
        with pytest.raises(ValueError):
            law32.rhs(U)                                   # a float64 state on a float32 law


# catches (2.2, test 11): a law that leaves index tensors, evaluators, buffers or temporary evaluators on the
# CPU after .cuda(), or whose results differ between the devices; a state on another device accepted
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda():
    V = L.space("small-tet10c", 1)
    for law, U in ((L.scalar_law("small-tet10c", 1), L.random_state(V, 1, seed=17, scale=0.4)),
                   (euler(V, riemann="hllc", conditions={"boundary": "wall"}), L.euler_state(V, seed=18))):
        cpu = (law.rhs(U, 0.2), law.time_step(U), law.mass(U), law.integral(U))
        g = copy.deepcopy(law).cuda()
        assert g.device.type == "cuda"
        Ug = U.cuda()
        out = (g.rhs(Ug, 0.2), g.time_step(Ug), g.mass(Ug), g.integral(Ug))
        for a, b in zip(out, cpu):
            assert a.device.type == "cuda"
            close(a, b, rtol=1e-10, atol=1e-10, what="CUDA")
        fn = lambda x: torch.cos(x[..., :1]).expand(tuple(x.shape[:-1]) + (law.components,))  # noqa: E731
        close(g.project(fn), law.project(fn), what="CUDA project")
        with pytest.raises(ValueError):
            g.rhs(U)
        with pytest.raises(ValueError):
            law.rhs(Ug)
        with torch.no_grad():                                   # one points tensor after the move
            g.evaluator.points.mul_(1.5)
        for tr in [g.interior] + list(g.boundary.values()):
            close(tr.points, g.evaluator.points, rtol=0, atol=0, what="one points tensor after .cuda()")
        moved_law = copy.deepcopy(law)
        moved_law.update_points(law.mesh.points * 1.5)
        close(g.rhs(Ug, 0.2), moved_law.rhs(U, 0.2), rtol=1e-10, atol=1e-10, what="CUDA after an in-place change")


# ======================================================================================
# points, caches, casts, state
# ======================================================================================
# catches (2.2): update_points that reaches only some evaluators (cells but not facets, or not the
# temporary evaluators of the mass, project, error), caches (mass, h) that survive new points: after
# update_points the residual, the mass, h and integral are those of my references at the new points
@pytest.mark.parametrize("name", ["hand2c", "small-tet10c"])
def test_update_points(name):
    law = L.scalar_law(name, 1)
    V = law.space
    mesh = V.mesh
    groups = L.two_groups(mesh)
    U = L.random_state(V, 1, seed=19, scale=0.4)
    law.mass(U), law.h, law.time_step(U)                  # warm the caches
    before = mesh.points.clone()
    new = moved(mesh.points, seed=20)
    law.update_points(new)
    vol, fac = L.scalar_reference(V, U, 0.3, groups, L.orders_of(law), points=new)
    close(law.residual(U, 0.3), vol + fac, what="residual after update_points")
    close(law.mass(U), G.apply_blocks(G.mass_blocks(mesh, 1, points=new), V.cell_dofs, U), what="mass after update_points")
    close(law.h, G.cell_sizes(mesh, law.mass_order, law.facet_quadrature_order, points=new), what="h after update_points")
    close(law.integral(U), G.own_integral(mesh, 1, V.cell_dofs, U, G.exact_mass_rule(mesh, 1), points=new),
          what="integral after update_points")
    assert torch.equal(mesh.points, before), "update_points must not write into mesh.points"
    law.update_points(mesh.points)


# catches (2.2, 9 item 8): caches that do not notice an in-place change of the points held (mass factors and
# h computed from the old coordinates): after law.update_points(p) and p.mul_(1.3) the mass, h and the
# residual are those of the scaled points
@pytest.mark.parametrize("name", ["hand2", "hand3c"])
def test_in_place_change_of_the_points(name):
    law = L.scalar_law(name, 1)
    V = law.space
    mesh = V.mesh
    U = L.random_state(V, 1, seed=21, scale=0.4)
    p = mesh.points.detach().clone()
    law.update_points(p)
    law.mass(U), law.h, law.time_step(U), law.residual(U)
    with torch.no_grad():
        p.mul_(1.3)
    close(law.mass(U), G.apply_blocks(G.mass_blocks(mesh, 1, points=p), V.cell_dofs, U), what="mass after p *= 1.3")
    close(law.h, G.cell_sizes(mesh, law.mass_order, law.facet_quadrature_order, points=p), what="h after p *= 1.3")
    vol, fac = L.scalar_reference(V, U, 0.0, L.two_groups(mesh), L.orders_of(law), points=p)
    close(law.residual(U), vol + fac, what="residual after p *= 1.3")


# catches (2.2, 9 items 8 and 13): after a cast the evaluators hold different points tensors (an in-place
# change of the cell evaluator's points then misses the facets), caches survive the cast, float32 geometry
# kept after .double() and update_points: after .float() an in-place change of law.evaluator.points reaches
# the interior and boundary traces; after .double() and update_points(mesh.points) the residual is exact again
def test_casts_keep_one_points_tensor():
    name = "hand2c"
    law = L.scalar_law(name, 1)
    V = law.space
    mesh = V.mesh
    groups = L.two_groups(mesh)
    U = L.random_state(V, 1, seed=22, scale=0.4)
    law.mass(U), law.h
    law.float()
    assert law.dtype == torch.float32
    traces = [law.interior] + list(law.boundary.values())
    with torch.no_grad():
        law.evaluator.points.mul_(2.0)
    for tr in traces:
        assert tr.points.dtype == torch.float32
        close(tr.points, law.evaluator.points, rtol=0, atol=0, what="one points tensor after .float()")
    vol, fac = L.scalar_reference(V, U, 0.0, groups, L.orders_of(law), points=2.0 * mesh.points)
    close(law.residual(U.float()), vol + fac, rtol=1e-4, atol=1e-4, what="residual at the scaled float32 points")
    close(law.mass(U.float()), G.apply_blocks(G.mass_blocks(mesh, 1, points=2.0 * mesh.points), V.cell_dofs, U),
          rtol=1e-4, atol=1e-4, what="mass after the cast and the change")
    law.double()
    law.update_points(mesh.points)
    vol, fac = L.scalar_reference(V, U, 0.0, groups, L.orders_of(law))
    close(law.residual(U), vol + fac, what="float64 again after .double() and update_points")
    close(law.h, G.cell_sizes(mesh, law.mass_order, law.facet_quadrature_order), what="h in float64 again")


# catches (9 item 8): a state_dict that changes after a call (caches or temporary evaluators registered as
# persistent buffers or submodules): the keys are the same before and after every method
def test_state_dict_keys_do_not_change():
    V = L.space("hand3c", 1)
    for law, U in ((L.scalar_law("hand3c", 1), L.random_state(V, 1, seed=23, scale=0.4)),
                   (euler(V, riemann="hllc", conditions={"boundary": [1.0, 0.1, 0.0, 0.0, 2.5]}),
                    L.euler_state(V, seed=24))):
        keys = sorted(law.state_dict().keys())
        fn = lambda x: torch.cos(x[..., :1]).expand(tuple(x.shape[:-1]) + (law.components,))  # noqa: E731
        law.rhs(U), law.residual(U), law.volume_residual(U), law.facet_residual(U), law.mass(U)
        law.mass_inverse(U), law.integral(U), law.error(U, fn), law.project(fn), law.time_step(U), law.h
        law.project(fn, quadrature_order=7), law.error(U, fn, quadrature_order=6)
        assert sorted(law.state_dict().keys()) == keys


# catches (2.2, 9 items 8 and 13): load_state_dict that writes into mesh.points (assign=False), keeps the
# caches of the old points (also when the loaded tensor's version counter equals the old one, assign=True),
# leaves some evaluators at the old points: a law on another copy of the mesh, loaded with the state of
# a law at moved points, gives the residual, mass and h of those points; its mesh is untouched
@pytest.mark.parametrize("assign", [False, True])
def test_load_state_dict(assign):
    name = "hand2c"
    source = L.scalar_law(name, 1)
    V = source.space
    U = L.random_state(V, 1, seed=25, scale=0.4)
    new = moved(V.mesh.points, seed=26)
    source.update_points(new)
    mesh_b = L.fresh_mesh(name)
    from tensormesh.space import FunctionSpace
    Vb = FunctionSpace(mesh_b, "DG", 1)
    target = L.law_class("Scalar").from_space(Vb, L.SCALAR_B[:2], boundary=L.two_groups(mesh_b))
    before = mesh_b.points.clone()
    target.mass(U), target.h, target.residual(U)       # warm caches at the old points
    state = {k: v.detach().clone() for k, v in source.state_dict().items()}
    if assign:
        for k, v in state.items():
            if k.endswith("points"):
                while v._version < target.evaluator.points._version:
                    v.add_(0.0)
    target.load_state_dict(state, assign=assign)
    assert torch.equal(mesh_b.points, before), "the mesh is untouched by a load"
    close(target.residual(U), source.residual(U), what="residual after load_state_dict")
    close(target.mass(U), G.apply_blocks(G.mass_blocks(V.mesh, 1, points=new), V.cell_dofs, U), what="mass after load")
    close(target.h, G.cell_sizes(V.mesh, source.mass_order, source.facet_quadrature_order, points=new), what="h after load")
    with torch.no_grad():
        target.evaluator.points.mul_(1.1)
    for tr in [target.interior] + list(target.boundary.values()):
        close(tr.points, target.evaluator.points, rtol=0, atol=0, what="one points tensor after the load")


# catches (9 item 7): a law that cannot be deep-copied or pickled (a mappingproxy or a lambda stored, a
# non-leaf tensor in a buffer), a copy that shares its points with the original
def test_deepcopy_and_pickle():
    V = L.space("hand3", 1)
    for law, U in ((L.scalar_law("hand3", 1), L.random_state(V, 1, seed=27, scale=0.4)),
                   (euler(V, riemann="hllc", boundary={"bc.wall": L.two_groups(V.mesh)["a"],
                                                       "": L.two_groups(V.mesh)["b"]},
                          conditions={"bc.wall": "wall", "": [1.0, 0.2, 0.1, -0.1, 2.6]}), L.euler_state(V, seed=28))):
        ref = law.rhs(U, 0.1)
        twin = copy.deepcopy(law)
        close(twin.rhs(U, 0.1), ref, rtol=0, atol=1e-14, what="deepcopy")
        with torch.no_grad():
            twin.evaluator.points.mul_(1.2)
        close(law.rhs(U, 0.1), ref, rtol=0, atol=1e-14, what="the original after a change of the copy")
        again = pickle.loads(pickle.dumps(law))
        close(again.rhs(U, 0.1), ref, rtol=0, atol=1e-14, what="pickle")
        assert list(again.boundary.keys()) == list(law.boundary.keys())


# catches (2.2, 9 item 8): caches written under inference_mode (inference tensors that autograd cannot use
# afterwards), index tensors created as inference tensors: calls under inference_mode on a fresh law, then
# a backward through rhs, mass and time_step outside it works and gives the same values
def test_inference_mode_then_autograd():
    V = L.space("small-tri6c", 1)
    law = L.scalar_law("small-tri6c", 1)
    U = L.random_state(V, 1, seed=29, scale=0.4)
    with torch.inference_mode():
        r1, m1, dt1, h1 = law.rhs(U, 0.2), law.mass(U), law.time_step(U), law.h
    u = U.clone().requires_grad_(True)
    r = law.rhs(u, 0.2)
    (r.sum() + law.mass(u).sum()).backward()
    assert u.grad is not None and bool(torch.isfinite(u.grad).all())
    close(r, r1, what="rhs after inference mode")
    close(law.mass(U), m1, what="mass")
    assert float(law.time_step(U)) == pytest.approx(float(dt1), rel=1e-12)
    close(law.h, h1, what="h")


# catches (2.2): states of the wrong precision, device, dtype (integer, complex) or shape silently converted
# or accepted by any method that takes a state
def test_state_errors():
    V = L.space("hand2", 1)
    law = L.scalar_law("hand2", 1)
    U = L.random_state(V, 1, seed=30)
    fn = lambda x: torch.zeros(tuple(x.shape[:-1]) + (1,), dtype=DT)  # noqa: E731
    calls = {"residual": lambda u: law.residual(u), "volume_residual": lambda u: law.volume_residual(u),
             "facet_residual": lambda u: law.facet_residual(u), "rhs": lambda u: law.rhs(u),
             "mass": lambda u: law.mass(u), "mass_inverse": lambda u: law.mass_inverse(u),
             "integral": lambda u: law.integral(u), "error": lambda u: law.error(u, fn),
             "time_step": lambda u: law.time_step(u)}
    bad = {"float32": U.float(), "int64": U.long(), "complex": U.to(torch.complex128), "no C axis": U[:, 0],
           "wrong n_dofs": U[:-1], "wrong C": U.expand(-1, 2), "list": U.tolist()}
    for cname, call in calls.items():
        call(U)
        for bname, u in bad.items():
            with pytest.raises(ValueError):
                call(u)


# ======================================================================================
# multi-stage steps of a time-dependent law
# ======================================================================================
# catches (9 item 13, test 7): t dropped or detached in the law, the stage times of SSPRK3 not passed: one
# SSPRK3 step of law.rhs with a time-dependent source and exterior state equals my Shu-Osher step of my
# reference rhs (dense residual, exact mass); the derivative of the step with respect to dt (a tensor that
# requires grad) matches finite differences
@G.needs_ssprk3
def test_time_dependent_law_through_a_multistage_step():
    name = "hand2c"
    law = L.scalar_law(name, 1)
    V = law.space
    groups = L.two_groups(V.mesh)
    U = L.random_state(V, 1, seed=31, scale=0.4)
    M = G.mass_blocks(V.mesh, 1)

    def my_rhs(t, u):
        vol, fac = L.scalar_reference(V, u, t, groups, L.orders_of(law))
        return G.solve_blocks(M, V.cell_dofs, vol + fac)
    stepper = G.ode("SSPRK3")(lambda t, u: law.rhs(u, t))
    out = stepper.step(0.3, U, 0.05)
    close(out, G.ssprk3_shu_osher(my_rhs, 0.3, U, 0.05), rtol=1e-10, atol=1e-10, what="SSPRK3 step of law.rhs")
    w = torch.randn(U.shape, generator=gen(32), dtype=DT)
    dt = torch.tensor(0.05, dtype=DT, requires_grad=True)
    g = torch.autograd.grad((w * stepper.step(0.3, U, dt)).sum(), dt)[0]
    eps = 1e-6
    fd = (float((w * stepper.step(0.3, U, 0.05 + eps)).sum()) - float((w * stepper.step(0.3, U, 0.05 - eps)).sum())) \
        / (2 * eps)
    assert abs(float(g) - fd) < 1e-6 * max(1.0, abs(fd)), (float(g), fd)
