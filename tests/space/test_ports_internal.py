"""White-box tests of :mod:`tensormesh.space.ports` that the interface tests do not reach.

* The private forms of a port: a facet assembler of its own, built through
  ``from_assembler`` on the trial names and components of ``asm`` with test
  names and a data key that collide with none of them (also when ``asm``
  uses the names the port would pick first).
* The integrands: keyword-only signatures named after the port's field, the
  private test name and ``n``; every port shares one code object per
  integrand, and the probe's verdict is cached in each port's own assembler
  per code object with the names its closure captures, kind of form,
  precision and ``complex_basis``; a change of precision probes again.
* ``update_points`` keeps the previous points, vector and norms when the new
  profile fails its checks.
* With points that require grad (nothing geometric is cached), the profile
  and the norms read the points ``x`` once and the facet frame (weights and
  normals) once (the face solve of unit 8.0 reuses that frame); the shape
  check of a profile reads no geometry.
* The norm check is relative: a profile whose tangential part is non-zero
  but negligible to round-off raises; one just above the threshold does
  not.

Unit 8.0 (the norm of the launched discrete mode) evaluates a callable
profile once more at construction, on the rim edges of a 3-D port, unless
``dirichlet`` is given: the tests below that count calls or build profiles of
the shape of ``port.x`` pass ``dirichlet`` or a profile valid at any points.
* The coefficients of ``matrix`` and ``source``: NumPy scalars count like
  Python numbers, a 0-d integer tensor with its own dtype.
* The port does not follow the assembler it was built on (``update_points``,
  casts), and an empty facet selection raises.
* The corner and edge vectors of ``rectangular_te`` given as Python
  sequences reach float64 unrounded (not through torch's default float32),
  so the profile and ``kc`` equal the float64 formula to round-off; a
  float32 tensor keeps the caller's float32 values.
"""
import inspect
import itertools
import math

import meshio
import numpy as np
import pytest
import torch

from tensormesh import Mesh
from tensormesh.space import (CurlCurl, FunctionSpace, SpaceAssembler, SpaceFacetAssembler, SpaceField,
                              TimeHarmonicMaxwell, TraceEvaluator, WavePort, rectangular_te)
from tensormesh.space import ports as ports_module

DT = torch.float64
A, B, L = 2.0, 1.0, 1.0


def _guide(n=2):
    """Kuhn tetrahedra of [0, A] x [0, B] x [0, L] (cells of size A / n), side sets port1, port2, pec."""
    shape = (n + 1, max(1, round(B * n / A)) + 1, max(1, round(L * n / A)) + 1)
    axes = [np.linspace(0.0, length, s) for length, s in zip((A, B, L), shape)]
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
    sides = {"port1": [], "port2": [], "pec": []}
    for m in range(4):
        v = grid[cells[:, [q for q in range(4) if q != m]]]
        low, high = (v == 0).all(1), (v == top).all(1)
        for name, sel in (("port1", low[:, 2]), ("port2", high[:, 2]),
                          ("pec", low[:, 0] | high[:, 0] | low[:, 1] | high[:, 1])):
            c = np.nonzero(sel)[0]
            sides[name].append(np.stack([c, np.full_like(c, m)], 1))
    mesh = Mesh(meshio.Mesh(points=points, cells=[("tetra", cells)]))
    for name, pairs in sides.items():
        mesh.register_side_set(name, {"tetra": torch.from_numpy(np.concatenate(pairs))})
    return mesh


@pytest.fixture(scope="module")
def setup():
    mesh = _guide(2)
    V = FunctionSpace(mesh, "N1curl", 1)
    mode, _ = rectangular_te(1, 0, (0, 0, 0), (A, 0, 0), (0, B, 0))
    return mesh, V, mode


def _close(a, b, tol=1e-12):
    assert (a - b).abs().max().item() <= tol * max(1.0, b.abs().max().item())


def test_private_forms_take_fresh_names(setup):
    mesh, V, mode = setup
    P = FunctionSpace(mesh, "Lagrange", 1)
    single = WavePort(TimeHarmonicMaxwell.from_spaces({"E": V}), "port1", mode)

    class Clash(SpaceAssembler):          # trial names that the port would pick first for its own names
        fields = [SpaceField(trial="_port_test0", test="t0"),
                  SpaceField(trial="_port_profile", test="_port_test1", components=2)]

    asm = Clash.from_spaces({"_port_test0": V, "_port_profile": P})
    port = WavePort(asm, "port1", mode, field="_port_test0")
    private = port._asm
    assert isinstance(private, SpaceFacetAssembler) and private is not asm
    declared = type(private).fields
    assert [(f.trial, f.components) for f in declared] == [("_port_test0", 1), ("_port_profile", 2)]
    names = {f.trial for f in declared} | {f.test for f in declared}
    assert len(names) == 4 and port._profile not in names
    assert {f.test for f in declared}.isdisjoint({"_port_test0", "_port_profile"})
    assert private.layout.offsets == asm.layout.offsets and private.n_dofs == asm.n_dofs
    _close(port.vector[:V.n_dofs], single.vector)
    assert (port.vector[V.n_dofs:] == 0).all()


def test_integrand_signatures_and_probe_verdicts(setup):
    mesh, V, mode = setup

    class Named(SpaceAssembler):
        fields = [SpaceField(trial="e", test="n")]

    p1 = WavePort(TimeHarmonicMaxwell.from_spaces({"E": V}), "port1", mode)
    p2 = WavePort(Named.from_spaces({"e": V}), "port2", mode)
    for port, trial in ((p1, "E"), (p2, "e")):
        test = type(port._asm).fields[0].test
        operator = inspect.signature(port._operator_form).parameters
        assert list(operator) == [trial, test, "n"]
        assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in operator.values())
        assert list(inspect.signature(port._vector_form).parameters) == [test, "n", port._profile]
    # one code object per integrand for every port, the names captured by its closure; the verdicts are
    # kept per port, under the code object and those names
    assert p1._operator_form.__code__ is p2._operator_form.__code__
    assert p1._operator_form is not p2._operator_form
    code = p1._operator_form.__code__
    p1.operator()
    key = p1._asm._probe_key(p1._operator_form, False)
    assert key[0][0] is code and set(key[0][1]) == {"E", type(p1._asm).fields[0].test}
    assert key == ((code, key[0][1], None), False, DT, False) and key in p1._asm._probed
    assert p1._asm._probe_key(p1._vector_form, True) in p1._asm._probed
    assert all(key[0][0] is not code for key in p2._asm._probed)       # p2 has not assembled its operator yet
    p2.operator()
    assert p2._asm._probe_key(p2._operator_form, False) in p2._asm._probed
    assert p2._asm._probe_key(p2._operator_form, False) != key         # other names: E / e
    # another precision: probed again under its own key
    p1.update_points(mesh.points.float())
    p1.operator()
    assert ((code, key[0][1], None), False, torch.float32, False) in p1._asm._probed
    p1.update_points(mesh.points)


def test_update_points_keeps_the_port_on_failure(setup):
    mesh, V, mode = setup
    calls = []

    def flaky(x):
        calls.append(1)
        if len(calls) > 1:
            return torch.zeros_like(x)                                  # no tangential part
        return mode(x)

    # dirichlet given: the construction evaluates the profile once, at port.x (no rim inference)
    port = WavePort(TimeHarmonicMaxwell.from_spaces({"E": V}), "port1", flaky, dirichlet="pec")
    assert len(calls) == 1
    x, vector, norm, profile_norm = port.x.clone(), port.vector, port.norm, port.profile_norm
    with pytest.raises(ValueError):
        port.update_points(mesh.points * 1.5)
    assert port.vector is vector and port.norm is norm and port.profile_norm is profile_norm
    _close(port.x, x)
    assert port._asm._evaluators[0].points is mesh.points               # back on the points it held


def test_geometry_read_once_with_points_that_require_grad(setup, monkeypatch):
    mesh, V, mode = setup
    reference = WavePort(TimeHarmonicMaxwell.from_spaces({"E": V}), "port1", mode)
    port = WavePort(TimeHarmonicMaxwell.from_spaces({"E": V}), "port1", mode)
    frames, points_read = [], []
    frame_of, x = TraceEvaluator._frame_of, TraceEvaluator.x

    def counted_frame_of(self, *args, **kwargs):
        frames.append(1)
        return frame_of(self, *args, **kwargs)

    def counted_x(self):
        points_read.append(1)
        return x.fget(self)

    monkeypatch.setattr(TraceEvaluator, "_frame_of", counted_frame_of)
    monkeypatch.setattr(TraceEvaluator, "x", property(counted_x))
    points = mesh.points.clone().requires_grad_(True)
    port.update_points(points)
    # x once for the profile; the frame once for the norms (the face solve reuses it) and once inside the
    # assembly of the vector
    assert len(points_read) <= 1 and len(frames) <= 2, (len(points_read), len(frames))
    _close(port.vector.detach(), reference.vector)
    _close(port.norm.detach(), reference.norm)
    _close(port.profile_norm.detach(), reference.profile_norm)
    grad, = torch.autograd.grad(port.norm + port.profile_norm + port.vector.sum(), points)
    assert torch.isfinite(grad).all() and grad.abs().max() > 0
    # built on points that require grad with a tensor profile (dirichlet given: a tensor cannot be evaluated on
    # the rim): its shape check reads no points, and the frame is computed once for the norms, once by the probe
    # and once by the assembly of the vector
    profile = mode(reference.x).detach()
    vol = TimeHarmonicMaxwell.from_spaces({"E": V})
    vol.update_points(points)
    frames.clear()
    points_read.clear()
    WavePort(vol, "port1", profile, dirichlet="pec")
    assert len(points_read) == 0 and len(frames) <= 3, (len(points_read), len(frames))


def test_norm_check_is_relative(setup):
    _, V, mode = setup
    vol = TimeHarmonicMaxwell.from_spaces({"E": V})
    port = WavePort(vol, "port1", mode)
    n = port.normal
    # port1 is planar with one normal: the profile below is valid at any points (it is also evaluated on the rim)
    assert float((n - n[:1, :1]).abs().max()) < 1e-15
    n0 = n[0, 0]

    def tilted(delta):
        return lambda x: n0.to(x).expand_as(x) + delta * mode(x)          # mostly normal

    with pytest.raises(ValueError):
        WavePort(vol, "port1", tilted(1e-9))                              # norm ~ 1e-18 of the profile's
    small = WavePort(vol, "port1", tilted(1e-6))
    assert small.norm > 0 and small.profile_norm > 0
    assert torch.equal(small.dirichlet, port.dirichlet)
    _close(small.vector / 1e-6, port.vector, 1e-8)


def test_coefficients_of_numpy_scalars(setup):
    _, V, mode = setup
    vol = TimeHarmonicMaxwell.from_spaces({"E": V})
    S = vol(func=CurlCurl.forward, scalar_data={"nu": 1.0})
    port = WavePort(vol.float(), "port1", mode)
    assert port.dtype == torch.float32
    assert port.source(np.float64(2.0)).dtype == torch.float32            # a number: the port's real dtype
    assert port.source(np.complex128(1j)).dtype == torch.complex64        # the port's complex dtype
    assert port.source(torch.tensor(2)).dtype == torch.float32            # a 0-d integer tensor
    assert port.matrix(np.float32(3.0)).values.dtype == torch.float32
    with pytest.raises(TypeError):
        port.source(np.bool_(True))
    p64 = WavePort(vol.double(), "port1", mode)
    assert p64.matrix(np.complex64(1j), like=S).values.dtype == torch.complex128


def test_port_does_not_follow_its_assembler(setup):
    mesh, V, mode = setup
    vol = TimeHarmonicMaxwell.from_spaces({"E": V})
    port = WavePort(vol, "port1", mode)
    assert port._asm._evaluators[0].points is vol._evaluators[0].points     # the same tensor at construction
    x = port.x.clone()
    vol.update_points(mesh.points * 2)
    _close(port.x, x)
    vol.float()
    assert port.dtype == DT and port.vector.dtype == DT
    with pytest.raises(ValueError, match="no facets"):
        WavePort(TimeHarmonicMaxwell.from_spaces({"E": V}), [], mode)
    assert ports_module.ORTHOGONALITY_RTOL == 1e-6


def test_in_place_change_of_the_points_needs_update_points():
    # catches: vector, norm and profile_norm (and source, amplitude) kept their values after an in-place change of the
    # points the port aliases (mesh.points), while port.x and the operator followed it: norm stayed 2.1777e-1 for
    # 2.3881e-1 on a WR-90 guide scaled by 1.1. They raise until update_points() recomputes them; a change that leaves
    # the port's facets where they were (a node of the volume behind them) is accepted
    mesh = _guide(2)
    mode, _ = rectangular_te(1, 0, (0, 0, 0), (A, 0, 0), (0, B, 0))

    def build():
        return WavePort(TimeHarmonicMaxwell.from_spaces({"E": FunctionSpace(mesh, "N1curl", 1)}), "port1", mode,
                        dirichlet="pec")

    port = build()
    assert port._asm._evaluators[0].points is mesh.points
    norm = port.norm.clone()
    behind = int(torch.nonzero((mesh.points[:, 2] == L) & (mesh.points[:, 0] == A / 2))[0])   # a vertex at z = L
    with torch.no_grad():
        mesh.points[behind, 0] += 0.1 * A
    assert torch.equal(port.norm, norm)
    _close(build().norm, norm, 1e-13)                                   # the port's facets did not move
    with torch.no_grad():
        mesh.points.mul_(1.1)
    E = torch.zeros(port.n_dofs, dtype=DT)
    for read in (lambda: port.vector, lambda: port.norm, lambda: port.profile_norm, lambda: port.source(1j),
                 lambda: port.amplitude(E)):
        with pytest.raises(ValueError, match="changed in place.*update_points"):
            read()
    port.update_points()
    fresh = build()
    assert abs(float(fresh.norm) - float(norm)) > 1e-2 * float(norm)
    _close(port.norm, fresh.norm, 1e-13)
    _close(port.vector, fresh.vector, 1e-13)
    _close(port.profile_norm, fresh.profile_norm, 1e-13)


def test_edge_vectors_reach_float64_unrounded():
    # Python sequences and NumPy arrays: exactly the float64 values (torch.as_tensor would give float32 first)
    for value in ((0.02, 0.1, 0.3), [0.02, 0.1, 0.3], np.array([0.02, 0.1, 0.3])):
        t = ports_module._edge_vector(value, "u")
        assert t.dtype == DT and t.tolist() == [0.02, 0.1, 0.3]
    assert ports_module._edge_vector((1, 2, 3), "u").tolist() == [1.0, 2.0, 3.0]
    single = torch.tensor([0.02, 0.1, 0.3], dtype=torch.float32)                 # the caller's own precision
    assert ports_module._edge_vector(single, "u").tolist() == single.double().tolist()
    for bad, error in (((1j, 0, 0), TypeError), ((True, False, False), TypeError), (("a", "b", "c"), TypeError),
                       (None, TypeError), ((0.02, 0.1), ValueError), ((0.02, 0.1, float("inf")), ValueError)):
        with pytest.raises(error):
            ports_module._edge_vector(bad, "u")
    # the profile and kc of Python tuples equal the float64 formula to round-off
    a, b, corner = 0.02286, 0.01016, (0.001, -0.002, 0.003)
    mode, kc = rectangular_te(2, 1, corner, (a, 0.0, 0.0), (0.0, b, 0.0))
    expected = math.sqrt((2 * math.pi / a) ** 2 + (math.pi / b) ** 2)
    assert abs(kc - expected) <= 1e-14 * expected
    g = torch.Generator().manual_seed(3)
    x = torch.rand(50, 3, generator=g, dtype=DT) * torch.tensor([a, b, 0.01], dtype=DT) + torch.tensor(corner, dtype=DT)
    s, t = x[:, 0] - corner[0], x[:, 1] - corner[1]
    reference = torch.stack([(1 / b) * torch.cos(2 * math.pi * s / a) * torch.sin(math.pi * t / b),
                             -(2 / a) * torch.sin(2 * math.pi * s / a) * torch.cos(math.pi * t / b),
                             torch.zeros_like(s)], -1)
    assert (mode(x) - reference).abs().max() <= 1e-14 * reference.abs().max()
