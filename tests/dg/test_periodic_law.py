"""Tests of tensormesh.dg on periodic meshes (unit 7a).

Specification: ``periodic-topology-design.md`` (draft 4), sections 2.3 (``law.interior`` contains the
periodic facets, ``boundary=None`` covers the remaining boundary facets, no boundary group on a fully
periodic mesh, ``h`` and ``time_step`` unchanged), 2.4 (the example), 3.3 (conservation, free stream,
convergence) and 4 item 6, with 7.8 (gradients with respect to the points). Written from the specification:
my own dense residual of linear advection takes the plus side of every periodic facet from the plus cell's
own nodes at its own canonical embedding (``_periodic_reference.side_geometry``), with my own DG basis
(``tests/space/_reference.py``); the exact solutions are periodic. Meshes from connectivity, made periodic
with ``make_periodic``.

While ``tensormesh.Mesh`` has no ``make_periodic`` every test skips with a reason that starts with
"feature not implemented yet:".
"""
import importlib
import importlib.util
import inspect
import math
import os
import runpy
import sys

import numpy as np
import pytest
import torch

from ..space import _reference as R
from . import _reference_dg as G


def _load_reference():
    name = "_periodic_reference"
    if name not in sys.modules:
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "mesh",
                            "_periodic_reference.py")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


P = _load_reference()
DT = torch.float64
needs_periodic = P.needs_periodic


def FunctionSpace(*args, **kwargs):
    from tensormesh.space import FunctionSpace as FS
    return FS(*args, **kwargs)


def dg(name):
    import tensormesh.dg as module
    return getattr(module, name)


# ======================================================================================
# periodic unit boxes
# ======================================================================================
#: name -> (D, cells per direction, order, periodic directions, seed, warp)
MESHES = {
    "tri-xy": (2, 4, 1, (0, 1), 401, None),
    "tri-x": (2, 4, 1, (0,), 402, None),
    "tri6-xy-curved": (2, 4, 2, (0, 1), 403, "periodic"),
    "tet-xyz": (3, 3, 1, (0, 1, 2), 404, None),
    "tet-xy": (3, 3, 1, (0, 1), 405, None),
    "tet10-xyz-curved": (3, 3, 2, (0, 1, 2), 406, "periodic"),
}


def periodic_mesh(name, k=None, periodic=True):
    """(Built, reference representatives, translations) of a unit box [0, 1]^D with k cells per direction;
    ``periodic=False`` returns the same mesh without identification (for comparisons)."""
    D, k0, order, dirs, seed, warp = MESHES[name]
    k = k or k0
    n = (k,) * D
    w = P.periodic_warp((1.0,) * D, 0.025) if warp == "periodic" else None
    b = P.box(D, n, order=order, seed=seed, warp=w, lengths=(1.0,) * D)
    T = []
    for d in dirs:
        a = [0.0] * D
        a[d] = 1.0
        T.append(a)
    rep = P.grid_rep(b, n, dirs)
    if periodic:
        b.mesh.make_periodic(*T)
        P.assert_image(b.mesh, rep)
    return b, rep, T


def velocity(D):
    return [1.0, 0.5] if D == 2 else [1.0, 0.5, -0.25]


def wave_vector(D):
    """k of the waves: (1, 1) in 2-D; (1, 0, 0) in 3-D, where (1, 1, 1) is under-resolved on the meshes of a
    fast test (2.3 cells per wavelength at 4^3 cubes; measured rates 1.6 instead of 2 for p = 1). The 3-D
    velocity crosses every periodic side all the same."""
    return [1.0, 1.0] if D == 2 else [1.0, 0.0, 0.0]


def wave(D, x, t, v):
    """sin(2 pi (x - v t) . k): periodic on the unit box."""
    v = torch.as_tensor(v, dtype=x.dtype, device=x.device)
    k = torch.as_tensor(wave_vector(D), dtype=x.dtype, device=x.device)
    return torch.sin(2 * math.pi * ((x - t * v) * k).sum(-1))


# ======================================================================================
# my dense residual of linear advection (periodic facets from both cells' own nodes)
# ======================================================================================
def my_advection_residual(b, rep, p, U, v, cell_order, facet_order):
    """R[i] = sum_K int_K u v . grad phi_i - sum_f int_f Fhat (phi_i^- - phi_i^+) with the upwind flux
    Fhat = v . n (u^- if v . n > 0 else u^+), n and the measure from the minus cell; the plus side of a facet
    at the plus cell's own matching points. U [n_dofs] (cell-major DG numbering, mesh-frame nodal basis)."""
    D, m = b.D, b.order
    Q = P.quotient_of(b, rep)
    geo = P.GeometryMap(D, m)
    X = torch.as_tensor(b.points, dtype=DT)
    cells = torch.as_tensor(b.cells, dtype=torch.long)
    basis = R.lagrange_basis(D, p)
    nb = 1 if p == 0 else len(P._exponents(D, p))
    Uc = U.reshape(-1, nb)
    vv = torch.tensor(v, dtype=DT)
    res = torch.zeros_like(Uc)
    xi, w = R.library_rule(D, cell_order)
    x, J = geo.map(X[cells], xi)                                          # [E, Q, D], [E, Q, D, D]
    val, grad = basis(xi)                                                 # [Q, nb], [Q, nb, D]
    det = torch.linalg.det(J)
    gphys = torch.einsum("eqji,qnj->eqni", torch.linalg.inv(J), grad)    # J^{-T} grad
    u = torch.einsum("qn,en->eq", val, Uc)
    res += torch.einsum("eq,eq,eqni,i->en", w * det.abs(), u, gphys, vv)
    wf, r = P.facet_rule(D, facet_order)
    facets = Q.interior_facets.tolist()
    xm, dm, nm = P.side_geometry(b.points, b.cells, D, m, Q, facets, 0, r)
    V = P.ref_vertices(D)
    for s_idx, f in enumerate(facets):
        K0, K1 = Q.facet_cells[f].tolist()
        loc0, loc1 = Q.facet_loc[f]
        xi0 = P.bary(r) @ V[list(loc0)]
        xi1 = P.bary(r) @ V[list(loc1)]
        phi0, _ = basis(xi0)
        phi1, _ = basis(xi1)
        u0, u1 = phi0 @ Uc[K0], phi1 @ Uc[K1]
        vn = nm[s_idx] @ vv
        flux = torch.where(vn > 0, vn * u0, vn * u1) * wf * dm[s_idx]
        res[K0] -= phi0.T @ flux
        res[K1] += phi1.T @ flux
    for f in Q.boundary_facets.tolist():
        raise AssertionError("my residual is for fully periodic meshes")
    return res.reshape(-1)


# ======================================================================================
# laws on periodic meshes: groups, residual, conservation, free stream
# ======================================================================================
@needs_periodic
@pytest.mark.parametrize("name", ["tri-xy", "tri-x", "tet-xyz", "tet-xy"])
def test_interior_and_boundary_groups(name):
    """law.interior holds every interior facet, periodic ones included; boundary=None makes one group of
    the facets left in boundary_facets, none on a fully periodic mesh."""
    b, rep, T = periodic_mesh(name)
    Q = P.quotient_of(b, rep)
    law = dg("LinearAdvection").from_space(FunctionSpace(b.mesh, "DG", 1), velocity=velocity(b.D))
    assert law.interior.facets.cpu().tolist() == Q.interior_facets.tolist()
    assert set(Q.periodic_facets.tolist()) <= set(law.interior.facets.cpu().tolist())
    if len(Q.boundary_facets):
        assert list(law.boundary.keys()) == ["boundary"]
        assert sorted(law.boundary["boundary"].facets.cpu().tolist()) == Q.boundary_facets.tolist()
    else:
        assert len(law.boundary) == 0, "a fully periodic mesh has no boundary group"


@needs_periodic
def test_boundary_group_on_a_glued_side_is_rejected():
    b = P.box(2, (4, 4), seed=7, lengths=(1.0, 1.0))
    Q0 = P.quotient_of(b)
    left = [f for f in Q0.boundary_facets.tolist() if all(abs(b.points[q, 0]) < 1e-12 for q in Q0.facets[f].tolist())]
    b.mesh.register_side_set("left", {b.element_type: torch.tensor(
        [[int(Q0.facet_cells[f, 0]), int(Q0.facet_local[f, 0])] for f in left])})
    b.mesh.make_periodic([1.0, 0.0])
    V = FunctionSpace(b.mesh, "DG", 1)
    with pytest.raises(ValueError):
        dg("LinearAdvection").from_space(V, velocity=[1.0, 0.0], boundary={"left": "left", "rest": None})


@needs_periodic
@pytest.mark.parametrize("name, p", [("tri-xy", 1), ("tri-xy", 2), ("tri6-xy-curved", 2), ("tet-xyz", 1),
                                     ("tet10-xyz-curved", 1)])
def test_advection_residual_against_my_dense_residual(name, p):
    """The residual of linear advection on a fully periodic mesh equals my dense residual, whose periodic
    facets see the plus cell at its own matching points (straight and curved)."""
    b, rep, T = periodic_mesh(name)
    v = velocity(b.D)
    law = dg("LinearAdvection").from_space(FunctionSpace(b.mesh, "DG", p), velocity=v)
    gen = torch.Generator().manual_seed(3 + p)
    U = torch.randn(law.n_dofs, generator=gen, dtype=DT)
    got = law.residual(U[:, None])[:, 0]
    mine = my_advection_residual(b, rep, p, U, v, law.quadrature_order, law.facet_quadrature_order)
    P.close(got, mine, atol=1e-11, rtol=1e-10, what="advection residual")


@needs_periodic
@pytest.mark.parametrize("name, p", [("tri-xy", 0), ("tri-xy", 2), ("tri6-xy-curved", 1), ("tet-xyz", 1),
                                     ("tet10-xyz-curved", 1)])
@pytest.mark.parametrize("law_kind", ["advection", "rusanov", "hllc"])
def test_conservation_on_fully_periodic_meshes(name, p, law_kind):
    """integral(rhs(u)) = 0 to round-off for every state (no boundary facet is left)."""
    b, rep, T = periodic_mesh(name)
    V = FunctionSpace(b.mesh, "DG", p)
    gen = torch.Generator().manual_seed(11 + p)
    if law_kind == "advection":
        law = dg("LinearAdvection").from_space(V, velocity=velocity(b.D))
        U = torch.randn(2, V.n_dofs, 1, generator=gen, dtype=DT)
    else:
        law = dg("CompressibleEuler").from_space(V, riemann=law_kind)
        U = G.random_euler_states((2, V.n_dofs), b.D, gen)
    rhs = law.rhs(U)
    total = law.integral(rhs)                                              # [2, C]
    scale = law.residual(U).abs().sum(-2)                                  # sum_i |R_i|
    P.measure("conservation %s p=%d %s" % (name, p, law_kind), float((total.abs() / scale).max()), 1e-12)
    assert bool((total.abs() <= 1e-12 * scale + 1e-14).all()), (total, scale)


@needs_periodic
@pytest.mark.parametrize("name, p", [("tri-xy", 1), ("tri6-xy-curved", 2), ("tet-xyz", 1), ("tet10-xyz-curved", 1)])
@pytest.mark.parametrize("law_kind", ["advection", "rusanov", "hllc"])
def test_free_stream(name, p, law_kind):
    """A constant state is a steady state on a fully periodic mesh (also with curved glued facets)."""
    b, rep, T = periodic_mesh(name)
    V = FunctionSpace(b.mesh, "DG", p)
    if law_kind == "advection":
        law = dg("LinearAdvection").from_space(V, velocity=velocity(b.D))
        U = torch.full((V.n_dofs, 1), 0.7, dtype=DT)
    else:
        law = dg("CompressibleEuler").from_space(V, riemann=law_kind)
        state = G.euler_conservative(torch.tensor(1.2, dtype=DT), torch.tensor(velocity(b.D), dtype=DT) * 0.4,
                                     torch.tensor(0.9, dtype=DT))
        U = state.expand(V.n_dofs, b.D + 2).clone()
    rhs = law.rhs(U)
    P.measure("free stream %s p=%d %s" % (name, p, law_kind), float(rhs.abs().max()) / max(1.0, float(U.abs().max())), 1e-10)
    assert float(rhs.abs().max()) < 1e-10 * max(1.0, float(U.abs().max())), float(rhs.abs().max())


# ======================================================================================
# convergence (3.3)
# ======================================================================================
def _advect(law, u, t_end, cfl=0.3):
    stepper = dg_ode("SSPRK3")(lambda t, u: law.rhs(u, t))
    t = 0.0
    while t_end - t > 1e-12:
        dt = min(float(law.time_step(u, t, cfl)), t_end - t)
        u = stepper.step(t, u, dt)
        t += dt
    return u


def dg_ode(name):
    import tensormesh.ode as ode
    return getattr(ode, name)


@needs_periodic
@pytest.mark.parametrize("name, p, levels", [("tri-xy", 1, (8, 16)), ("tri-xy", 2, (6, 12)),
                                             ("tri6-xy-curved", 1, (8, 16)), ("tet-xyz", 1, (4, 8))])
def test_advection_converges_at_order_p_plus_one(name, p, levels):
    """A constant velocity advects sin(2 pi k . x) across the periodic box: L2 rate p + 1."""
    errors = []
    t_end = 0.2 if MESHES[name][0] == 2 else 0.1
    for k in levels:
        b, rep, T = periodic_mesh(name, k=k)
        D = b.D
        v = velocity(D)
        law = dg("LinearAdvection").from_space(FunctionSpace(b.mesh, "DG", p), velocity=v)
        u = law.project(lambda x: wave(D, x, 0.0, v)[..., None])
        u = _advect(law, u, t_end)
        errors.append(float(law.error(u, lambda x: wave(D, x, t_end, v)[..., None])[0]))
    rate = math.log(errors[0] / errors[1]) / math.log(levels[1] / levels[0])
    print("advection %s p=%d errors %s rate %.3f" % (name, p, errors, rate))
    P.measure("advection rate deficit %s p=%d (p + 2 - rate)" % (name, p), p + 2 - rate, 1.3)
    assert rate > p + 1 - 0.3, (errors, rate)


@needs_periodic
@pytest.mark.parametrize("name, p, levels, riemann", [("tri-xy", 1, (8, 16), "rusanov"), ("tri-xy", 1, (8, 16), "hllc"),
                                                      ("tri6-xy-curved", 1, (8, 16), "hllc"),
                                                      ("tet-xyz", 1, (4, 8), "hllc"), ("tet-xyz", 1, (4, 8), "rusanov")])
def test_euler_density_wave_converges(name, p, levels, riemann):
    """The density wave (constant velocity and pressure) of the Euler equations, both Riemann solvers."""
    errors = []
    t_end = 0.15 if MESHES[name][0] == 2 else 0.1
    for k in levels:
        b, rep, T = periodic_mesh(name, k=k)
        D = b.D
        v = [0.5 * c for c in velocity(D)]
        kv = wave_vector(D)
        law = dg("CompressibleEuler").from_space(FunctionSpace(b.mesh, "DG", p), riemann=riemann)
        u = law.project(lambda x: G.density_wave(x, 0.0, kv, v))
        u = _advect(law, u, t_end)
        errors.append(float(law.error(u, lambda x: G.density_wave(x, t_end, kv, v))[0]))
    rate = math.log(errors[0] / errors[1]) / math.log(levels[1] / levels[0])
    print("euler %s %s p=%d errors %s rate %.3f" % (name, riemann, p, errors, rate))
    P.measure("euler rate deficit %s %s p=%d (p + 2 - rate)" % (name, riemann, p), p + 2 - rate, 1.35)
    assert rate > p + 1 - 0.35, (errors, rate)


# ======================================================================================
# h, time_step, gradients
# ======================================================================================
@needs_periodic
@pytest.mark.parametrize("name, p", [("tri-xy", 1), ("tri6-xy-curved", 2), ("tet-xyz", 0), ("tet10-xyz-curved", 1)])
def test_h_and_time_step_unchanged(name, p):
    """h and time_step of linear advection are those of the same mesh without identification (the two
    copies of a glued facet have the same measure and the same |v . n|)."""
    b, rep, T = periodic_mesh(name)
    plain, _, _ = periodic_mesh(name, periodic=False)
    v = velocity(b.D)
    law = dg("LinearAdvection").from_space(FunctionSpace(b.mesh, "DG", p), velocity=v)
    ref = dg("LinearAdvection").from_space(FunctionSpace(plain.mesh, "DG", p), velocity=v)
    P.close(law.h, ref.h, atol=1e-13, rtol=1e-12, what="h")
    U = torch.randn(law.n_dofs, 1, dtype=DT, generator=torch.Generator().manual_seed(2))
    assert float(law.time_step(U, 0.0, 0.4)) == pytest.approx(float(ref.time_step(U, 0.0, 0.4)), rel=1e-12)
    # my own h_K = 2 D |K| / |dK| on a straight mesh (every facet of the cell, glued ones included)
    if b.order == 1:
        Xc = torch.as_tensor(b.points[b.corners], dtype=DT)
        vol = torch.linalg.det(Xc[:, 1:] - Xc[:, :1]).abs() / math.factorial(b.D)
        area = torch.zeros_like(vol)
        for m, local in enumerate(P.local_facets(b.D)):
            F = Xc[:, list(local)]
            if b.D == 2:
                area += (F[:, 1] - F[:, 0]).norm(dim=-1)
            else:
                area += 0.5 * torch.linalg.cross(F[:, 1] - F[:, 0], F[:, 2] - F[:, 0], dim=-1).norm(dim=-1)
        P.close(law.h, 2 * b.D * vol / area, atol=1e-13, what="my h_K")


@needs_periodic
@pytest.mark.parametrize("name, law_kind", [("tri6-xy-curved", "advection"), ("tri-xy", "hllc"), ("tet-xyz", "rusanov")])
def test_rhs_gradients_with_respect_to_the_points(name, law_kind):
    """d/d points of sum(rhs(u)^2) for a fixed state: autograd against central finite differences, for
    points on both copies of a glued side and an interior point."""
    b, rep, T = periodic_mesh(name)
    D = b.D
    V = FunctionSpace(b.mesh, "DG", 1)
    gen = torch.Generator().manual_seed(5)
    if law_kind == "advection":
        law = dg("LinearAdvection").from_space(V, velocity=velocity(D))
        U = torch.randn(V.n_dofs, 1, generator=gen, dtype=DT)
    else:
        law = dg("CompressibleEuler").from_space(V, riemann=law_kind)
        U = G.random_euler_states((V.n_dofs,), D, gen)
    x0 = b.mesh.points.detach().clone().to(DT)

    def J(points):
        law.update_points(points)
        return (law.rhs(U) ** 2).sum()
    pts = x0.clone().requires_grad_(True)
    grad, = torch.autograd.grad(J(pts), pts)
    k = MESHES[name][1]
    targets = [(0,) + (1,) * (D - 1), (k,) + (1,) * (D - 1), (1,) * D, (2,) + (0,) * (D - 1)]
    pick = [int(b.pid[v]) for v, idx in enumerate(b.index) if idx in targets]
    assert len(pick) == len(targets)
    h = 1e-6
    for q in pick:
        for i in range(D):
            e = torch.zeros_like(x0)
            e[q, i] = h
            with torch.no_grad():
                fd = (J(x0 + e) - J(x0 - e)) / (2 * h)
            P.measure("dg gradient FD vs autograd", float(abs(fd - grad[q, i])) / max(1.0, float(abs(fd))), 1e-5)
            assert float(abs(fd - grad[q, i])) <= 1e-5 * max(1.0, float(abs(fd))), (q, i, float(fd), float(grad[q, i]))
    law.update_points(b.mesh.points)


# ======================================================================================
# the example (2.4)
# ======================================================================================
def _load_example():
    sys.path.insert(0, str(G.EXAMPLE.parent))
    try:
        sys.modules.pop("isentropic_vortex", None)
        return importlib.import_module("isentropic_vortex")
    finally:
        sys.path.remove(str(G.EXAMPLE.parent))


def wrapped_vortex(x, t):
    """The vortex wrapped into [-10, 10]^2: x' = ((x - t + 10) mod 20) - 10 (and y')."""
    t = torch.as_tensor(t, dtype=x.dtype)
    xw = torch.remainder(x - t + 10.0, 20.0) - 10.0 + t
    return G.vortex(xw, t)


@needs_periodic
@G.needs_example
def test_example_run_periodic(monkeypatch):
    """run(n, degree, t_end, periodic=True): the square [-10, 10]^2 made periodic with (20, 0), (0, 20), a
    law without boundary group, the vortex as initial state, the wrapped vortex as exact solution; t_end = 0
    gives the projection error, equal to the one of the plain run."""
    module = _load_example()
    assert "periodic" in inspect.signature(module.run).parameters, "run() has no periodic argument (2.4)"
    Euler = dg("CompressibleEuler")
    seen = {"project": [], "error": []}
    project0, error0 = Euler.project, Euler.error

    def project(self, fn, quadrature_order=None):
        seen["project"].append((self, fn))
        return project0(self, fn) if quadrature_order is None else project0(self, fn, quadrature_order)

    def error(self, u, fn, quadrature_order=None):
        seen["error"].append((self, fn))
        return error0(self, u, fn) if quadrature_order is None else error0(self, u, fn, quadrature_order)
    monkeypatch.setattr(Euler, "project", project)
    monkeypatch.setattr(Euler, "error", error)
    with pytest.raises(ValueError, match=r"three|\b3 cells"):        # 9.2: n = 2 raises the P2 error
        module.run(2, 1, t_end=0.0, periodic=True)
    out = module.run(3, 1, t_end=0.0, periodic=True)               # 3 cells across: the smallest valid
    plain = module.run(3, 1, t_end=0.0)
    assert out["steps"] == 0 and out["n_dofs"] == plain["n_dofs"] == 3 * 3 * 2 * 3
    P.close(out["error"], plain["error"], rtol=1e-10, atol=1e-14, what="t_end = 0: the projection errors")
    law, fn = seen["project"][0]
    assert len(law.boundary) == 0, "the periodic law has no boundary group"
    mesh = law.mesh
    pts = mesh.points.detach().cpu().numpy()
    kind, rep, _ = P.expected_make_periodic(pts, mesh.cells["triangle"].cpu().numpy(), 2, [[20.0, 0.0], [0.0, 20.0]],
                                            P.default_tol(pts, DT))
    assert kind == "ok"
    P.assert_image(mesh, rep)
    assert mesh.entities.boundary_facets.numel() == 0
    x = (torch.rand(40, 2, generator=torch.Generator().manual_seed(4), dtype=DT) - 0.5) * 19.9
    x = torch.cat([x, torch.tensor([[-5.0, -5.0], [-4.2, -5.6], [-6.1, -4.3], [9.7, -9.8]], dtype=DT)])
    P.close(torch.as_tensor(fn(x)), G.vortex(x, 0.0), atol=1e-12, what="the initial state is the vortex")
    # a real run, short: the vortex is far from the boundary, so periodic and plain runs agree closely
    for key in seen:
        seen[key].clear()
    out = module.run(4, 1, t_end=0.5, periodic=True)
    plain = module.run(4, 1, t_end=0.5)
    assert out["steps"] > 0 and bool(torch.isfinite(out["error"]).all())
    # (the exterior state of the plain run is the exact far field, the periodic run sees the neighbour: on
    # cells of size 5 they differ by about e^{-12} of the vortex; measured relative difference 1.2e-5)
    P.close(out["error"], plain["error"], rtol=1e-3, atol=1e-12, what="t_end = 0.5: periodic and plain runs")
    # the exact solution at t_end = 15 (centre at (-5, -5) once wrapped), without time integration: the
    # steps of SSPRK3 are replaced by the identity, the run still ends at t_end and calls error there
    for key in seen:
        seen[key].clear()
    SSPRK3 = getattr(importlib.import_module("tensormesh.ode"), "SSPRK3")
    monkeypatch.setattr(SSPRK3, "step", lambda self, t, u, dt: u)
    t_end = 15.0
    module.run(3, 1, t_end=t_end, periodic=True)
    law, fn = seen["error"][-1]
    P.close(torch.as_tensor(fn(x)), wrapped_vortex(x, t_end), atol=1e-12,
            what="the exact solution is the vortex wrapped into the box")
    near = (x + 5.0).norm(dim=-1) < 3.0
    assert bool(near.any())
    assert float((torch.as_tensor(fn(x)) - G.vortex(x, t_end))[near].abs().max()) > 1e-2, \
        "near (-5, -5) the wrapped vortex differs from the unwrapped one"


@needs_periodic
@G.needs_example
def test_example_command_line_periodic(monkeypatch):
    """`python isentropic_vortex.py --periodic` runs main on periodic meshes (stopped at the first law)."""
    Euler = dg("CompressibleEuler")
    built = []

    class Stop(Exception):
        pass

    def from_space(cls, space, *args, **kwargs):
        built.append((space.mesh.periodic_image is not None, kwargs.get("conditions")))
        raise Stop()
    monkeypatch.setattr(Euler, "from_space", classmethod(from_space))
    monkeypatch.setattr(sys, "argv", [str(G.EXAMPLE), "--periodic", "--t-end", "0"])
    with pytest.raises(Stop):
        runpy.run_path(str(G.EXAMPLE), run_name="__main__")
    assert built and built[0][0], "--periodic must make the mesh periodic"
    assert not built[0][1], "a periodic run has no boundary condition"


# ======================================================================================
# CUDA
# ======================================================================================
@P.needs_cuda
@needs_periodic
@pytest.mark.parametrize("name, law_kind", [("tri6-xy-curved", "hllc"), ("tet-xyz", "advection")])
def test_periodic_law_on_cuda(name, law_kind):
    b, rep, T = periodic_mesh(name)
    D = b.D
    gen = torch.Generator().manual_seed(8)
    cpu_space = FunctionSpace(b.mesh, "DG", 1)
    other = P.remesh(b)
    other.mesh.cuda()
    other.mesh.make_periodic(*T)
    gpu_space = FunctionSpace(other.mesh, "DG", 1)
    if law_kind == "advection":
        make = lambda V: dg("LinearAdvection").from_space(V, velocity=velocity(D))
        U = torch.randn(cpu_space.n_dofs, 1, generator=gen, dtype=DT)
    else:
        make = lambda V: dg("CompressibleEuler").from_space(V, riemann=law_kind)
        U = G.random_euler_states((cpu_space.n_dofs,), D, gen)
    cpu, gpu = make(cpu_space), make(gpu_space)
    assert gpu.device.type == "cuda"
    rg = gpu.rhs(U.cuda())
    P.close(rg.cpu(), cpu.rhs(U), atol=1e-11, rtol=1e-10, what="rhs on CUDA")
    total = gpu.integral(rg).cpu()
    assert float(total.abs().max()) <= 1e-12 * float(gpu.residual(U.cuda()).abs().sum().cpu()) + 1e-14
