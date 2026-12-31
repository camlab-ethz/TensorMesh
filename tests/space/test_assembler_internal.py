"""White-box tests of :mod:`tensormesh.space.assembler` internals that the interface tests do not reach.

* The index tensors: built per (test, trial) pair on first use only, as
  non-persistent buffers, outside inference mode also when the first call is
  inside it; a pattern of one pair reuses that pair's row and column tensors,
  a pattern of several pairs is their concatenation in (test, trial) order;
  a cast keeps them and a move under inference mode leaves them ordinary.
* Evaluators created for ``field_data`` spaces: only for keys the integrand
  uses, once per space, and outside the state: ``state_dict`` drops them and
  ``load_state_dict`` accepts states with and without them.
* The ``vmap`` layers follow the axes the arguments carry: a Lagrange value
  table has no cell axis, so a mass matrix runs without the cell layer; an
  argument with one adds it.
* The two ``field_data`` paths (hoisted through the evaluator for
  ``batch_size=-1``, contracted from the chunk's basis tables otherwise) and
  the geometry of a slice, an index tensor and all cells agree.
* The buffers of a block or of the vector are promoted if a later pass
  returns another dtype.
* The probe draws trial and test values of opposite signs entry by entry
  (piecewise-linear integrands such as ``relu(u) * v`` cannot pass it),
  deterministically and without touching the global random state; its
  all-fields evaluation is compared with exactly the executed pairs (a field
  without a trial argument does not occur), its results come back in one
  transfer, its tolerance follows the lowest precision, and its verdicts are
  kept per code object with the values its closure captures and the object
  of a bound method (or the callable), form, dtype and ``complex_basis``,
  except for callables that cannot be keyed, for rejected integrands, for
  calls with a data argument that is zero at a probed point and with
  ``always_probe``; at most ``PROBE_CACHE_SIZE`` of them; pickling and
  ``deepcopy`` drop them. With ``complex_basis`` the draws and the
  coefficients are complex, so conjugating a basis value is rejected.
* ``select_cells`` builds only the positions a slice selects.
* After ``load_state_dict`` every evaluator shares the loaded points with its
  cached geometry dropped, for copied and assigned points, also when casts
  had given each evaluator a buffer of its own, and when an assigned tensor
  repeats the version counter of the one it replaces.
"""
import itertools

import meshio
import numpy as np
import pytest
import torch

from tensormesh import Mesh
from tensormesh.space import FunctionSpace, SpaceAssembler, SpaceField
from tensormesh.space import assembler as assembler_module

DT = torch.float64


def _mesh(dim, n=2, seed=0):
    """Shuffled cells with random local vertex orders on a sheared grid."""
    rng = np.random.default_rng(seed)
    ids, pts, cells = {}, [], []
    for index in itertools.product(range(n + 1), repeat=dim):
        ids[index] = len(pts)
        pts.append(np.array(index[::-1], dtype=float) / n)
    for corner in itertools.product(range(n), repeat=dim):
        for axes in itertools.permutations(range(dim)):
            v = list(corner)
            cell = [ids[tuple(v)]]
            for ax in axes:
                v[ax] += 1
                cell.append(ids[tuple(v)])
            cells.append(cell)
    cells = np.array(cells, dtype=np.int64)
    cells = cells[rng.permutation(len(cells))]
    cells = np.array([c[rng.permutation(dim + 1)] for c in cells])
    A = np.eye(dim)
    A[0, 1] = 0.6
    A[-1, 0] = -0.3
    return Mesh(meshio.Mesh(points=np.array(pts) @ A.T, cells=[("triangle" if dim == 2 else "tetra", cells)]))


def _dense(K):
    return torch.sparse_coo_tensor(torch.stack([K.row_indices, K.col_indices]), K.values, K.shape).to_dense()


class Darcy(SpaceAssembler):
    fields = [SpaceField(trial="u", test="v"), SpaceField(trial="p", test="q")]

    def forward(self, u, v, divu, divv, p, q):
        return u @ v - p * divv - q * divu

    def forward_vector(self, q, f):
        return f * q


def _darcy(dim=2, seed=1):
    mesh = _mesh(dim, seed=seed)
    return mesh, Darcy.from_spaces({"u": FunctionSpace(mesh, "RT", 1), "p": FunctionSpace(mesh, "DG", 0)})


# ----------------------------------------------------------------------------
# index tensors
# ----------------------------------------------------------------------------
def test_index_tensors_are_lazy_per_pair_and_non_persistent():
    mesh, asm = _darcy()
    assert not asm._pairs and not asm._patterns
    keys = set(asm.state_dict())
    K = asm()
    pattern = ((0, 0), (0, 1), (1, 0), (1, 1))             # (q, p) is executed: the integrand takes q and p
    assert set(asm._pairs) == set(pattern)
    assert set(asm._patterns) == {pattern}
    rows = torch.cat([asm._buffers[asm._pairs[pair][2]] for pair in pattern])
    cols = torch.cat([asm._buffers[asm._pairs[pair][3]] for pair in pattern])
    assert torch.equal(K.row_indices, rows) and torch.equal(K.col_indices, cols)
    assert set(asm.state_dict()) == keys
    for name in list(asm._non_persistent_buffers_set):
        assert name.startswith(("_pair_", "_pattern_"))
    # a pattern of one pair reuses the pair's tensors, no concatenation
    K_uu = asm(func=lambda u, v: u @ v)
    names = asm._pairs[(0, 0)]
    assert K_uu.row_indices is asm._buffers[names[2]] and K_uu.col_indices is asm._buffers[names[3]]
    # the order of the pairs follows the fields, not the signature
    K_perm = asm(func=lambda q, divu, divv, p, v, u: u @ v - p * divv - q * divu)
    assert K_perm.row_indices is K.row_indices and K_perm.col_indices is K.col_indices
    # rows are test DOFs, columns trial DOFs: the (q, u) block sits below the (v, u) block
    n_u = asm.layout.n_field_dofs("u")
    A = _dense(K)
    assert torch.equal(A[n_u:, :n_u], _dense(asm(func=lambda q, divu: -q * divu))[n_u:, :n_u])
    assert bool((A[n_u:, :n_u] != 0).any()) and torch.equal(A[n_u:, n_u:], torch.zeros_like(A[n_u:, n_u:]))


def test_index_tensors_built_inside_inference_mode_are_ordinary():
    mesh, asm = _darcy(seed=2)
    with torch.inference_mode():
        K0 = asm()
    for name in asm._non_persistent_buffers_set:
        buf = asm._buffers[name]
        assert not buf.is_inference() and buf._version == 0
    assert K0.layout_signature == asm().layout_signature
    # casts keep the very tensors, also under inference mode
    before = {name: asm._buffers[name] for name in asm._non_persistent_buffers_set}
    with torch.inference_mode():
        asm.float()
        asm.double()
        asm.to("cpu")
    asm.type(torch.float64)
    for name, buf in before.items():
        assert asm._buffers[name] is buf
    with pytest.raises(ValueError):
        asm.type(torch.int64)
    with pytest.raises(ValueError):
        asm.type("torch.DoubleTensor")
    # a conversion under inference mode keeps the kind of every tensor
    with torch.inference_mode():
        asm.to(torch.float32)
    assert all(not b.is_inference() for b in asm.buffers())
    asm.double()


# ----------------------------------------------------------------------------
# field_data evaluators
# ----------------------------------------------------------------------------
class WithField(SpaceAssembler):
    fields = [SpaceField(trial="E", test="F")]

    def forward(self, E, F, w):
        return (w @ E) * (w @ F)


def test_field_data_evaluators_created_once_for_used_keys_and_kept_out_of_the_state():
    mesh = _mesh(3, seed=3)
    V, W = FunctionSpace(mesh, "N1curl", 1), FunctionSpace(mesh, "RT", 1)
    asm = WithField.from_spaces({"E": V})
    w = torch.randn(W.n_dofs, dtype=DT, generator=torch.Generator().manual_seed(1))
    state = asm.state_dict()
    asm(func=lambda E, F: E @ F, field_data={"w": (W, w)})          # passed, not used
    assert len(asm._evaluators) == 1
    K1 = asm(field_data={"w": (W, w)})
    assert len(asm._evaluators) == 2 and asm._space_refs[1] is W
    K2 = asm(field_data={"w": (W, w)}, batch_size=5)
    assert len(asm._evaluators) == 2
    assert torch.allclose(_dense(K1), _dense(K2), rtol=0, atol=1e-13)
    asm(field_data={"w": (V, torch.ones(V.n_dofs, dtype=DT))})      # a declared space: its evaluator
    assert len(asm._evaluators) == 2
    assert asm.state_dict().keys() == state.keys()
    asm.load_state_dict(state)                                      # without the added evaluator
    asm.load_state_dict(asm.state_dict())
    fresh = WithField.from_spaces({"E": V})
    fresh.load_state_dict(asm.state_dict())
    # the added evaluator follows casts, the shared points and update_points
    asm.float()
    assert asm._evaluators[1].points.dtype == torch.float32
    asm.double()
    p = mesh.points * 1.5
    asm.update_points(p)
    assert asm._evaluators[1].points is asm._evaluators[0].points


def test_hoisted_and_chunked_field_data_paths_agree():
    mesh = _mesh(2, n=3, seed=4)
    U = FunctionSpace(mesh, "Lagrange", 1)
    gen = torch.Generator().manual_seed(2)
    for family in ("RT", "N1curl", "Lagrange", "DG"):
        W = FunctionSpace(mesh, family, 1)
        w = torch.complex(torch.randn(W.n_dofs, generator=gen, dtype=DT), torch.randn(W.n_dofs, generator=gen, dtype=DT))

        class Form(SpaceAssembler):
            fields = [SpaceField(trial="u", test="v")]

        asm = Form.from_spaces({"u": U})
        data = asm._normalize(None, None, None, None, {"w": (W, w)})
        plan = asm._plan(lambda u, v, w: u * v * (w.sum() if w.dim() else w), data, False)
        hoisted = asm._hoist(plan, data)
        index = torch.tensor([5, 0, 7])
        for cells in (None, slice(2, 9), index):
            _, args, _ = asm._inputs(cells, plan, data, None, with_fields=False)
            reference = hoisted[("w", "value")] if cells is None else hoisted[("w", "value")][cells]
            assert torch.allclose(args["w"][0], reference, rtol=0, atol=1e-13)
        jxw_all, _, _ = asm._geometry(None, False, False)
        for cells in (slice(2, 9), index):
            jxw, _, geo = asm._geometry(cells, False, True)
            assert torch.allclose(jxw, jxw_all[cells], rtol=0, atol=1e-15)
            assert geo.K.shape[0] == jxw.shape[0]


# ----------------------------------------------------------------------------
# vmap layers and buffer promotion
# ----------------------------------------------------------------------------
def test_vmap_layers_follow_the_carried_axes():
    mesh = _mesh(2, seed=5)
    U = FunctionSpace(mesh, "Lagrange", 1)

    class Mass(SpaceAssembler):
        fields = [SpaceField(trial="u", test="v", components=2)]

        def forward(self, u, v):
            return u @ v

    asm = Mass.from_spaces({"u": U})
    data = asm._normalize(None, None, None, None, None)
    E = mesh.elements().shape[0]
    for fn, has_cells in ((lambda u, v: u @ v, False), (lambda u, v, x: x[0] * (u @ v), True),
                          (lambda gradu, v: gradu[0] @ v, True)):
        plan = asm._plan(fn, data, False)
        zeros = {(a.index, a.what): torch.zeros(asm._arg_shape(a.index, a.what), dtype=DT)
                 for a in plan.args if a.kind == "field"}
        eyes = {0: torch.eye(2, dtype=DT)}
        jxw, args, tables = asm._inputs(None, plan, data, {})
        out, with_cells = asm._run_pass(plan, data, 0, 0, args, tables, zeros, eyes)
        assert with_cells is has_cells
        Q, nb = asm.n_quadrature, U.nb
        assert out.shape == ((E,) if has_cells else ()) + (Q, nb, nb, 2, 2)
    # the shared value table has no cell axis; the derivative table has one
    tables = asm._tables(None, {0: [True, True]})[0]
    assert tables["value"][1] is False and tables["value"][0].shape == (asm.n_quadrature, U.nb)
    assert tables["deriv"][1] is True and tables["deriv"][0].shape == (E, asm.n_quadrature, U.nb, 2)


def test_buffers_are_promoted_when_a_later_pass_changes_dtype(monkeypatch):
    mesh, asm = _darcy(seed=6)
    reference = _dense(asm())
    calls = []
    original = SpaceAssembler._integrate

    def complex_after_first(out, jxw, has_cells):
        calls.append(1)
        result = original(out, jxw, has_cells)
        return result if len(calls) <= 3 else result.to(torch.complex128)

    monkeypatch.setattr(SpaceAssembler, "_integrate", staticmethod(complex_after_first))
    K = asm(batch_size=3)                     # 4 passes per chunk: three blocks start real, then turn complex
    assert K.values.dtype == torch.complex128
    assert torch.allclose(_dense(K).real, reference, rtol=0, atol=1e-13)
    calls.clear()
    b = asm.assemble_vector(scalar_data={"f": 1.0}, batch_size=2)      # one pass per chunk, four chunks
    assert b.dtype == torch.complex128
    monkeypatch.undo()
    assert torch.allclose(b.real, asm.assemble_vector(scalar_data={"f": 1.0}), rtol=0, atol=1e-14)


# ----------------------------------------------------------------------------
# the probe
# ----------------------------------------------------------------------------
def test_probe_draws_opposite_signs_deterministically(monkeypatch):
    mesh, asm = _darcy(seed=7)
    seen = []
    original = SpaceAssembler._call

    def record(self, plan, values):
        seen.append({name: value.clone() for name, value in values.items() if name in ("u", "v", "divu", "divv")})
        return original(self, plan, values)

    monkeypatch.setattr(SpaceAssembler, "_call", record)
    state = torch.random.get_rng_state()
    data = asm._normalize(None, None, None, None, None)
    plan = asm._plan(lambda u, v: u @ v, data, False)
    with torch.no_grad():
        asm._probe(plan, data)
    first = [dict(d) for d in seen]
    seen.clear()
    asm._probe(plan, data)
    assert torch.equal(torch.random.get_rng_state(), state)
    assert len(first) == len(seen) == 5 * 3                         # five evaluations per cell, three cells
    for a, b in zip(first, seen):
        assert all(torch.equal(a[k], b[k]) for k in a)
    # per cell: f(t1, s1), f(a t1 + b t2, s1), f(t2, s1), f(t1, a s1 + b s2), f(t1, s2); one pair, so no
    # evaluation with all fields at once
    t1, mixed, t2, s1, s2 = first[0]["u"], first[1]["u"], first[2]["u"], first[0]["v"], first[4]["v"]
    assert bool((torch.sign(t1) == -torch.sign(t2)).all()) and bool((torch.sign(s1) == -torch.sign(s2)).all())
    assert torch.allclose(mixed, 0.7 * t1 - 1.3 * t2) and torch.allclose(first[3]["v"], 0.7 * s1 - 1.3 * s2)
    # relu(u) * v and abs(u) * v are rejected whatever the draws give
    for fn in (lambda u, v: torch.relu(u).sum() * v.sum(), lambda u, v: torch.abs(u).sum() * v.sum()):
        with pytest.raises(ValueError):
            asm(func=fn)


def test_probe_tolerance_follows_the_precision():
    mesh, asm = _darcy(seed=8)
    def nearly(u, v):
        # bilinear up to a relative perturbation of about 1e-4 in the trial direction
        return (u @ v) * (1 + 1e-4 * torch.tanh(u.sum()))

    with pytest.raises(ValueError):
        asm(func=nearly)                                            # above 1e-6 in double precision
    asm.float()
    try:
        asm(func=nearly)                                            # accepted with 1e-3 in single precision
    finally:
        asm.double()
    assert assembler_module.PROBE_RTOL_DOUBLE == 1e-6 and assembler_module.PROBE_RTOL_SINGLE == 1e-3
    assert assembler_module.PROBE_RTOL_HALF == 1e-1
    rtol = assembler_module._probe_rtol
    assert rtol({DT, torch.complex128}) == 1e-6
    assert rtol({DT, torch.float32}) == rtol({torch.complex64}) == 1e-3
    for half in (torch.float16, torch.bfloat16, torch.complex32):
        assert rtol({DT, torch.float32, half}) == 1e-1


def test_probe_pairs_and_the_all_fields_evaluation(monkeypatch):
    """The cross-field check compares the all-fields value with exactly the executed pairs."""
    mesh, asm = _darcy(seed=9)
    seen = []
    original = SpaceAssembler._call

    def record(self, plan, values):
        seen.append({name: bool(value.abs().sum() > 0) for name, value in values.items()
                     if name in ("u", "v", "divu", "divv", "p", "q")})
        return original(self, plan, values)

    monkeypatch.setattr(SpaceAssembler, "_call", record)
    data = asm._normalize(None, None, None, None, None)
    # u, v and q only: field p has no trial argument, so the pairs are (v, u) and (q, u)
    plan = asm._plan(lambda u, v, q, divu: u @ v + q * divu, data, False)
    assert plan.passes == [(0, 0), (1, 0)]
    with torch.no_grad():
        asm._probe(plan, data)
    per_cell = len(seen) // 3
    assert per_cell == 2 * 5 + 1                                    # two pairs, then all fields at once
    full = seen[per_cell - 1]
    assert full == {"u": True, "v": True, "q": True, "divu": True}
    assert seen[0] == {"u": True, "v": True, "q": False, "divu": True}       # the (v, u) pair
    assert seen[5] == {"u": True, "v": False, "q": True, "divu": True}       # the (q, u) pair
    # a linear form: the sum runs over the test fields
    seen.clear()
    plan = asm._plan(lambda v, q, f: f * (v.sum() + q), asm._normalize({"f": 2.0}, None, None, None, None), True)
    asm._probe(plan, asm._normalize({"f": 2.0}, None, None, None, None))
    assert len(seen) // 3 == 2 * 3 + 1 and seen[6] == {"v": True, "q": True}


def test_probe_results_come_back_in_one_transfer(monkeypatch):
    mesh, asm = _darcy(seed=10)
    calls = []
    original = assembler_module._to_host

    def count(values):
        calls.append(len(values))
        return original(values)

    monkeypatch.setattr(assembler_module, "_to_host", count)
    asm()
    # four pairs and three cells: per pair a trial and a test check of three values each, per cell a
    # check of the all-fields value against the four blocks
    assert calls == [3 * (4 * 6 + 5)]
    asm()
    assert len(calls) == 1                                          # the verdict is cached


# ----------------------------------------------------------------------------
# the probe's verdict cache
# ----------------------------------------------------------------------------
class _Partial:
    """A callable without a code object, hashable."""

    def __call__(self, u, v):
        return u @ v


class _Unhashable(_Partial):
    __hash__ = None


def test_probe_verdict_cache(monkeypatch):
    mesh, asm = _darcy(seed=11)
    probes = []
    original = SpaceAssembler._probe

    def count(self, plan, data):
        probes.append(plan.fn)
        return original(self, plan, data)

    monkeypatch.setattr(SpaceAssembler, "_probe", count)
    asm()
    asm(batch_size=3)
    assert len(probes) == 1                                         # forward, probed once
    for _ in range(3):
        asm(func=lambda u, v: u @ v)                                # one code object, a new function each time
    assert len(probes) == 2
    asm(func=lambda u, v: 2.0 * (u @ v))                            # another code object
    assert len(probes) == 3
    for _ in range(2):
        asm.assemble_vector(func=lambda q: q)
    assert len(probes) == 4
    asm.float()
    asm()                                                           # another dtype
    asm.double()
    asm()
    assert len(probes) == 5
    partial = _Partial()
    asm(func=partial)
    asm(func=partial)
    asm(func=_Partial())                                            # keyed by the object itself
    assert len(probes) == 7
    unhashable = _Unhashable()
    asm(func=unhashable)
    asm(func=unhashable)                                            # cannot be keyed: always probed
    assert len(probes) == 9
    for _ in range(2):                                              # a rejected integrand is rejected every time
        with pytest.raises(ValueError):
            asm(func=lambda u, v: u @ u * v.sum())
    assert len(probes) == 11
    # complex_basis is part of the key, and the form: the same function object for both forms
    def mass(u, v):
        return u @ v

    asm(func=mass)
    asm.complex_basis = True
    asm(func=mass)
    asm(func=mass)
    asm.complex_basis = False
    asm(func=mass)
    assert len(probes) == 13
    key = asm._probe_key(mass, False)
    assert key in asm._probed and asm._probe_key(mass, True) not in asm._probed


class _Weighted(SpaceAssembler):
    """Bilinear only where ``c`` vanishes."""

    fields = [SpaceField(trial="u", test="v")]

    def forward(self, u, v, c):
        return u * v + c * u * u * v


def _lagrange(cls, dim=2, seed=15):
    return cls.from_spaces({"u": FunctionSpace(_mesh(dim, seed=seed), "Lagrange", 1)})


def _counting(monkeypatch, cls=SpaceAssembler):
    probes = []
    original = cls._probe

    def count(self, plan, data):
        probes.append(plan.fn)
        return original(self, plan, data)

    monkeypatch.setattr(cls, "_probe", count)
    return probes


# catches: a verdict kept from a call whose data hide a nonlinear term -- u v + c u u v passes the probe
# at c = 0 and must still be rejected at c = 1 on the same assembler, in every data channel (before the
# fix the second call returned a wrong matrix, max entry error 0.0764)
@pytest.mark.parametrize("channel", ["python", "scalar", "element", "quadrature", "point", "field"])
def test_a_verdict_obtained_with_zero_data_is_not_kept(channel):
    asm = _lagrange(_Weighted)
    E, Q, n = asm._n_items, asm.n_quadrature, asm.mesh.n_points
    W = asm.layout.space("u")

    def data(value):
        if channel == "python":
            return {"scalar_data": {"c": value}}
        if channel == "scalar":
            return {"scalar_data": {"c": torch.tensor(value, dtype=DT)}}
        if channel == "element":
            return {"element_data": {"c": torch.full((E,), value, dtype=DT)}}
        if channel == "quadrature":
            return {"quadrature_data": {"c": torch.full((E, Q), value, dtype=DT)}}
        if channel == "point":
            return {"point_data": {"c": torch.full((n,), value, dtype=DT)}}
        return {"field_data": {"c": ("u", torch.full((W.n_dofs,), value, dtype=DT))}}

    reference = _lagrange(_Weighted)
    for _ in range(2):
        K0 = asm(**data(0.0))                                       # bilinear at c = 0: accepted, every time
    assert torch.equal(_dense(K0), _dense(reference(func=lambda u, v: u * v)))
    with pytest.raises(ValueError, match="not linear in the trial arguments"):
        asm(**data(1.0))
    with pytest.raises(ValueError, match="not linear in the trial arguments"):
        reference(**data(1.0))                                      # as on a fresh assembler


def test_zero_data_probe_again_and_non_zero_data_keep_the_verdict(monkeypatch):
    probes = _counting(monkeypatch)
    asm = _lagrange(_Weighted)

    def form(u, v, c):
        return c * u * v

    for _ in range(3):
        asm(func=form, scalar_data={"c": 0.0})
    assert len(probes) == 3                                         # zero data: probed on every call
    for c in (2.0, 3.0, 0.5):
        asm(func=form, scalar_data={"c": c})
    assert len(probes) == 4                                         # kept once the data were non-zero
    asm(func=form, scalar_data={"c": 0.0})
    assert len(probes) == 4                                         # a kept verdict is not revisited

    def directional(gradu, gradv, c):
        return (c @ gradu) * (c @ gradv)

    for _ in range(2):                                              # zero only when every entry is
        asm(func=directional, scalar_data={"c": torch.tensor([1.0, 0.0], dtype=DT)})
    assert len(probes) == 5
    asm(func=directional, scalar_data={"c": torch.zeros(2, dtype=DT)}, batch_size=3)
    assert len(probes) == 5


# catches: the verdict of one closure shared by another closure of the same factory (one code object):
# make(1) then make(2) returned a matrix for the nonlinear make(2) (Astra's VectorMass example, value
# norm 0.10304); closures with equal captured values share a verdict, a bound method is keyed by its object
def test_closures_and_bound_methods_are_keyed_by_what_they_capture(monkeypatch):
    from tensormesh.space import VectorMass
    tet = Mesh(meshio.Mesh(points=np.vstack([np.zeros((1, 3)), np.eye(3)]),
                           cells=[("tetra", np.array([[0, 1, 2, 3]]))]))
    V = FunctionSpace(tet, "N1curl", 1)

    def make(p):
        def integrand(E, F):
            return (E.pow(p) * F).sum()
        return integrand

    for sequence in ([2], [1, 2]):
        asm = VectorMass.from_spaces({"E": V})
        for p in sequence[:-1]:
            asm(func=make(p))
        with pytest.raises(ValueError, match="not linear in the trial arguments"):
            asm(func=make(sequence[-1]))
    probes = _counting(monkeypatch)
    asm = _lagrange(_Weighted)
    asm(func=lambda u, v: u * v)
    scale = 2.0

    def scaled(u, v):
        return scale * u * v

    asm(func=scaled)
    asm(func=scaled)
    assert len(probes) == 2
    scale = 3.0                                                     # a rebound cell: another key
    asm(func=scaled)
    assert len(probes) == 3
    factor = [2.0]

    def listed(u, v):
        return factor[0] * u * v

    asm(func=listed)
    factor[0] = 5.0                                                 # changed in place: not seen
    asm(func=listed)
    assert len(probes) == 4
    tensor = torch.tensor(2.0, dtype=DT)
    for t in (tensor, tensor, tensor.clone()):                      # tensors by identity
        asm(func=lambda u, v: t * u * v)
    assert len(probes) == 6

    class Holder:
        def __init__(self, p):
            self.p = p

        def form(self, u, v):
            return u.pow(self.p) * v

    one, two = Holder(1), Holder(2)
    asm(func=one.form)
    asm(func=one.form)
    assert len(probes) == 7
    with pytest.raises(ValueError):
        asm(func=two.form)                                          # another object: probed, and rejected
    # the key: code object, captured values (by value or by identity) and the bound object
    key = asm._probe_key(scaled, False)[0]
    assert key[0] is scaled.__code__ and key[1] == (3.0,) and key[2] is None
    assert asm._probe_key(one.form, False)[0][2] == assembler_module._Same(one)
    assert asm._probe_key(one.form, False) != asm._probe_key(two.form, False)


# catches: with complex_basis, real draws cast to complex and real coefficients, which let a conjugated
# basis value through (u * v.conj() is additive and real-homogeneous); C-bilinear forms still pass
@pytest.mark.parametrize("facets", [False, True])
def test_complex_basis_probes_with_complex_values(facets):
    from tensormesh.space import SpaceFacetAssembler
    base = SpaceFacetAssembler if facets else SpaceAssembler

    class Complex(base):
        fields = [SpaceField(trial="u", test="v")]
        complex_basis = True

        def forward(self, u, v, c):
            return c * u * v

    mesh = _mesh(2, seed=16)
    asm = Complex.from_spaces({"u": FunctionSpace(mesh, "Lagrange", 1)})
    c = {"scalar_data": {"c": 1.0 + 2.0j}}
    K = asm(**c)
    assert K.values.dtype == torch.complex128
    asm(func=lambda u, v, c: c * (u * v).sum() + 3.0 * u * v, **c)
    asm.assemble_vector(func=lambda v, c: c * v, **c)
    for func in (lambda u, v, c: c * u * v.conj(), lambda u, v, c: c * u.conj() * v,
                 lambda u, v, c: c * u.real * v, lambda u, v, c: c * u * v.imag,
                 lambda u, v, c: c * u.abs() * v):
        with pytest.raises(ValueError, match="complex_basis"):
            asm(func=func, **c)
    with pytest.raises(ValueError, match="complex_basis"):
        asm.assemble_vector(func=lambda v, c: c * v.conj(), **c)
    # without complex_basis the draws stay real: the basis values the integrand receives are real
    asm.complex_basis = False
    asm(func=lambda u, v, c: c * u * v.conj(), **c)


def test_complex_draws_extend_the_real_ones(monkeypatch):
    asm = _lagrange(_Weighted)
    seen = []
    original = SpaceAssembler._call

    def record(self, plan, values):
        seen.append(values["u"].clone())
        return original(self, plan, values)

    monkeypatch.setattr(SpaceAssembler, "_call", record)
    data = asm._normalize(None, None, None, None, None)
    plan = asm._plan(lambda u, v: u * v, data, False)
    asm._probe(plan, data)
    real = list(seen)
    seen.clear()
    asm.complex_basis = True
    asm._probe(plan, data)
    assert len(seen) == len(real) == 5 * 3                          # f(t1, s1), f(a t1 + b t2, s1), f(t2, s1),
    for k, (z, r) in enumerate(zip(seen, real)):                    # f(t1, a s1 + b s2), f(t1, s2) per cell
        assert z.dtype == torch.complex128
        if k % 5 != 1:                                              # t1 or t2: the real parts are the real draws
            assert torch.equal(z.real, r)
    t1, mixed, t2 = seen[:3]
    assert bool((t1.imag != 0).all()) and bool((torch.sign(t1.imag) == -torch.sign(t2.imag)).all())
    a, b = assembler_module.PROBE_A_COMPLEX, assembler_module.PROBE_B_COMPLEX
    assert torch.allclose(mixed, a * t1 + b * t2)
    assert a.imag != 0 and b.imag != 0


def test_always_probe(monkeypatch):
    probes = _counting(monkeypatch)
    assert SpaceAssembler.always_probe is False
    asm = _darcy(seed=17)[1]
    for _ in range(2):
        asm()
    assert len(probes) == 1
    asm.always_probe = True
    for _ in range(2):
        asm()
        asm.assemble_vector(scalar_data={"f": 1.0})
    assert len(probes) == 5
    asm.always_probe = False
    asm()
    assert len(probes) == 5                                         # the verdict kept before is still there


def test_the_verdicts_are_bounded(monkeypatch):
    probes = _counting(monkeypatch)
    asm = _lagrange(_Weighted)
    n = assembler_module.PROBE_CACHE_SIZE
    assert n == 64
    k = 0

    def form(u, v):
        return (k + 1.0) * u * v                                    # one key per value of k

    for k in range(n + 5):
        asm(func=form)
        assert 1 <= len(asm._probed) <= n
    assert len(probes) == n + 5
    asm(func=form)                                                  # the last one is kept
    assert len(probes) == n + 5


# ----------------------------------------------------------------------------
# select_cells on slices, and the points after a load
# ----------------------------------------------------------------------------
def test_select_cells_builds_only_the_selected_positions(monkeypatch):
    from tensormesh.space import tables
    n = 10
    for s in (slice(None), slice(2, 7), slice(-3, None), slice(None, -2), slice(7, 3), slice(0, 0),
              slice(0, 10, 3), slice(-8, -1, 2), slice(1, 100), slice(-100, 4), slice(15, 20),
              slice(None, None, -1), slice(8, 2, -2), slice(-1, -11, -1)):
        got = tables.select_cells(s, n, torch.device("cpu"))
        assert got.dtype == torch.long and got.tolist() == np.arange(n)[s].tolist(), s
    sizes = []
    original = torch.arange

    def spy(*args, **kwargs):
        out = original(*args, **kwargs)
        sizes.append(out.numel())
        return out

    monkeypatch.setattr(torch, "arange", spy)
    assert tables.select_cells(slice(10 ** 7 - 5, None), 10 ** 7, torch.device("cpu")).tolist() == \
        list(range(10 ** 7 - 5, 10 ** 7))
    assert sizes == [5]


class _WithField(SpaceAssembler):
    fields = [SpaceField(trial="E", test="F")]

    def forward(self, E, F, curlE, curlF, w):
        return curlE @ curlF + (w @ E) * (w @ F)


@pytest.mark.parametrize("separate", ["cast", "none"])
@pytest.mark.parametrize("assign", [False, True])
def test_every_evaluator_at_the_loaded_points(separate, assign):
    mesh = _mesh(3, seed=12)
    V, W = FunctionSpace(mesh, "N1curl", 1), FunctionSpace(mesh, "RT", 1)
    w = torch.randn(W.n_dofs, dtype=DT, generator=torch.Generator().manual_seed(3))
    asm = _WithField.from_spaces({"E": V})
    p0 = mesh.points.clone()
    state = {k: v.clone() for k, v in asm.state_dict().items()}
    asm.update_points(p0 * 1.7)
    K1 = _dense(asm(field_data={"w": (W, w)}))                       # a lazy evaluator, at the moved points
    asm.x, asm.JxW                                                  # cached geometry at the moved points
    if separate == "cast":
        asm.float()
        asm.double()                                                # every evaluator has its own buffer now
        assert asm._evaluators[1].points is not asm._evaluators[0].points
    asm.load_state_dict(state, assign=assign)
    first = asm._evaluators[0].points
    assert all(ev.points is first for ev in asm._evaluators)
    assert all(ev._buffers["_geo_det"] is None and ev._buffers["_geo_JxW"] is None for ev in asm._evaluators)
    assert torch.equal(first, p0)
    reference = _WithField.from_spaces({"E": V})
    assert torch.allclose(asm.JxW, reference.JxW, rtol=0, atol=1e-15)
    K0 = _dense(asm(field_data={"w": (W, w)}))
    assert torch.allclose(K0, _dense(reference(field_data={"w": (W, w)})), rtol=0, atol=1e-13)
    assert not torch.allclose(K0, K1)


def test_assigned_points_with_a_repeated_version_counter_drop_the_cache():
    mesh = _mesh(2, seed=13)
    V = FunctionSpace(mesh, "N1curl", 1)
    asm = _WithField.from_spaces({"E": V})
    moved = mesh.points * 1.5
    asm.update_points(moved)
    jxw_moved = asm.JxW.clone()                                     # cached, points version 0
    loaded = mesh.points.clone()                                    # a fresh tensor: version 0 too
    assert loaded._version == asm._evaluators[0].points._version
    asm.load_state_dict({"_evaluators.0.points": loaded}, assign=True)
    assert asm._evaluators[0].points is loaded
    assert torch.allclose(asm.JxW, jxw_moved / 1.5 ** 2, rtol=1e-14, atol=0)


def test_pickling_drops_the_verdicts():
    import copy
    import pickle
    mesh = _mesh(2, seed=14)
    asm = _WithField.from_spaces({"E": FunctionSpace(mesh, "N1curl", 1)})
    asm(func=lambda E, F: E @ F)
    assert len(asm._probed) == 1
    for clone in (pickle.loads(pickle.dumps(asm)), copy.deepcopy(asm)):
        assert clone._probed == set() and len(asm._probed) == 1


def test_empty_mesh_dtype_rule_with_complex_basis():
    empty = Mesh(meshio.Mesh(points=np.zeros((3, 2)), cells=[("triangle", np.zeros((0, 3), dtype=np.int64))]))
    V = FunctionSpace(empty, "N1curl", 1)

    class ComplexBasis(SpaceAssembler):
        fields = [SpaceField(trial="E", test="F")]
        complex_basis = True

        def forward(self, E, F):
            return E @ F

    K = ComplexBasis.from_spaces({"E": V})()
    assert K.values.dtype == torch.complex128 and K.values.numel() == 0 and K.shape == (0, 0)
