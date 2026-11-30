"""Tests of the amendments after implementation (section 9 of the assembler design, normative).

* 2 -- the probe: draws of opposite sign (scalar abs / relu rejected deterministically: test 26 in
  test_space_layout.py), the cross-field check (products of two trial or of two test fields), the
  verdict cached per integrand (code object, matrix or vector form, asm.dtype, complex_basis) without
  anything becoming accepted through the cache, the probe skipped without cells;
* 3 -- lazily created evaluators outside state_dict, one geometry after load_state_dict (after casts,
  deepcopy, pickling, with assign=True);
* 4 -- kinds of data (boolean data stays boolean, integer data becomes real);
* 5 -- reserved names; 6 -- SpaceLayout.cat with 0-d tensors, None and NumPy scalars; 7 -- error types;
* 8 -- batch_size >= E is one chunk, asm.type keeps the index tensors, points of another dtype.

Expected values come from the same assembler on another route the earlier tests pin (quadrature_data,
one-field forms), from a fresh assembler at the reference points, or from _reference.py. Skipped while
``from tensormesh.space import SpaceAssembler`` raises ImportError.
"""
import copy
import pickle

import numpy as np
import pytest
import torch

from . import _reference as R
from . import test_assembler as TA
from .test_space_layout import lagrange_two_fields, layouts
from ._reference import DT, close

pytestmark = R.needs_assembler
TIGHT = dict(rtol=1e-12, atol=1e-12)


def FS(mesh, family, degree):
    return R.api("FunctionSpace")(mesh, family=family, degree=degree)


def n1_p1(name):
    return R.form_class([R.sfield("E", "F"), R.sfield("phi", "psi")], forward=TA.mixed_n1_p1).from_spaces(
        {"E": R.space(name, "N1curl", 1), "phi": R.space(name, "Lagrange", 1)})


# ======================================================================================
# amendment 2: the cross-field check
# ======================================================================================
# catches (amendment 2): a probe without the cross-field check -- a product of two trial fields or of
# two test fields vanishes in every one-pair evaluation (the other fields are zero there), so the
# one-hot extraction would drop it silently -- in the matrix and in the vector form; ValueError, on
# every call
@pytest.mark.parametrize("name", ["tri", "tet10c"])
def test_the_probe_rejects_products_across_fields(name):
    asm = lagrange_two_fields(name)                     # fields u (P1), p (P2)
    n1 = n1_p1(name)                                    # fields E (N1curl), phi (P1)
    rejected = [(asm, lambda u, v, p, q: u * v + p * q + u * p * v),
                (asm, lambda u, v, q: u * v * q),
                (asm, lambda u, v, p: u * v + 0.5 * u * p * v),
                (asm, lambda u, v, p, q: p * q + p * v * q),
                (asm, lambda gradu, gradv, p, q: (gradu @ gradv) + p * q * (gradu @ gradv)),
                (n1, lambda E, F, phi, psi: (E * F).sum() + phi * psi * (E * F).sum()),
                (n1, lambda E, F, phi, psi: (E * F).sum() + phi * psi + (E * F).sum() * psi * 0.25)]
    for target, func in rejected:
        for _ in range(2):
            with pytest.raises(ValueError):
                target(func=func)
    vector_rejected = [(asm, lambda v, q: v * q), (asm, lambda v, q: v + q + v * q),
                       (asm, lambda gradv, q: gradv[0] * q), (n1, lambda F, psi: F.sum() * psi)]
    for target, func in vector_rejected:
        for _ in range(2):
            with pytest.raises(ValueError):
                target.assemble_vector(func=func)


# catches (amendment 2): a cross-field check that rejects valid multi-field forms, in particular forms
# where some pair is not executed (its field has no argument on one side) or where only off-diagonal
# pairs carry values; their matrices and vectors are the sums of the one-pair forms
@pytest.mark.parametrize("name", ["tri", "tet10c"])
def test_valid_multi_field_forms_keep_passing(name):
    asm = lagrange_two_fields(name)
    N = asm.layout.n_dofs

    def D(func):
        return R.dense(asm(func=func))
    close(D(lambda u, v, p: u * v + p * v), D(lambda u, v: u * v) + D(lambda p, v: p * v),
          what="q absent: the (q, u), (q, p) pairs are not executed", **TIGHT)
    close(D(lambda u, v, q: u * v + u * q), D(lambda u, v: u * v) + D(lambda u, q: u * q),
          what="p absent", **TIGHT)
    close(D(lambda u, v, p, q: u * q + p * v), D(lambda u, q: u * q) + D(lambda p, v: p * v),
          what="off-diagonal pairs only", **TIGHT)
    close(D(lambda gradu, gradv, p, q: (gradu @ gradv) + 2.0 * p * q),
          D(lambda gradu, gradv: gradu @ gradv) + 2.0 * D(lambda p, q: p * q), what="two diagonal pairs", **TIGHT)
    b = asm.assemble_vector(func=lambda v, q: v + 2.0 * q)
    close(b, asm.assemble_vector(func=lambda v: v) + 2.0 * asm.assemble_vector(func=lambda q: q),
          what="a linear form over two test fields", **TIGHT)
    assert tuple(b.shape) == (N,)
    n1 = n1_p1(name)
    n1(scalar_data={"k2": 1.0})
    n1.assemble_vector(func=lambda F, psi: F.sum() + psi)


# ======================================================================================
# amendment 2: the cached verdict
# ======================================================================================
def _invalid_function(u, v):
    return u * u * v


def _valid_function(u, v):
    return 3.0 * u * v


def _also_invalid_function(u, v):
    return 3.0 * u * v * v


# catches (amendment 2): a verdict cache that lets a rejected integrand through on a later call
# ("seen" recorded instead of the rejection), or that confuses two integrands passed one after the
# other through func= -- defined as functions, and as lambdas on different lines (a key by __name__
# would make every lambda one integrand)
@pytest.mark.parametrize("name", ["tri", "tet"])
def test_nothing_becomes_accepted_through_the_cache(name):
    asm = lagrange_two_fields(name)
    for _ in range(3):
        with pytest.raises(ValueError):
            asm(func=_invalid_function)
    M = R.dense(asm(func=_valid_function))
    for _ in range(2):
        with pytest.raises(ValueError):
            asm(func=_also_invalid_function)
    close(R.dense(asm(func=_valid_function)), M, **TIGHT)
    first = lambda u, v: 2.0 * u * v                    # noqa: E731
    second = lambda u, v: 2.0 * u * v * v               # noqa: E731
    close(R.dense(asm(func=first)), 2.0 * M / 3.0, **TIGHT)
    for _ in range(2):
        with pytest.raises(ValueError):
            asm(func=second)
    vfirst = lambda v: 2.0 * v                          # noqa: E731
    vsecond = lambda v: 2.0 * v * v                     # noqa: E731
    asm.assemble_vector(func=vfirst)
    for _ in range(2):
        with pytest.raises(ValueError):
            asm.assemble_vector(func=vsecond)
    # an invalid class forward: rejected on every call
    bad = R.form_class([R.sfield("u", "v")], forward=lambda self, u, v: u * v * v).from_spaces(
        {"u": R.space(name, "Lagrange", 1)})
    for _ in range(3):
        with pytest.raises(ValueError):
            bad()


# catches (amendment 2): the matrix and the vector form of one class judged together (a valid forward
# lending its verdict to an invalid forward_vector or the reverse), or one function used as matrix and
# as vector form getting the verdict of the other use
@pytest.mark.parametrize("name", ["tri", "tet"])
def test_matrix_and_vector_forms_are_judged_separately(name):
    P = R.space(name, "Lagrange", 1)
    good_bad = R.form_class([R.sfield("u", "v")], forward=lambda self, u, v: u * v,
                            forward_vector=lambda self, v: v * v).from_spaces({"u": P})
    good_bad()
    for _ in range(2):
        with pytest.raises(ValueError):
            good_bad.assemble_vector()
    good_bad()
    bad_good = R.form_class([R.sfield("u", "v")], forward=lambda self, u, v: u * u * v,
                            forward_vector=lambda self, v: v).from_spaces({"u": P})
    bad_good.assemble_vector()
    for _ in range(2):
        with pytest.raises(ValueError):
            bad_good()
    bad_good.assemble_vector()
    g = lambda u, v: u * v                              # noqa: E731
    h = lambda v: 3.0 * v                               # noqa: E731
    good_bad(func=g)
    good_bad.assemble_vector(func=h)
    for _ in range(2):
        with pytest.raises(ValueError):
            good_bad.assemble_vector(func=g)            # a trial argument in a linear form
        with pytest.raises(ValueError):
            good_bad(func=h)                            # no trial argument
    good_bad(func=g)
    good_bad.assemble_vector(func=h)


# catches (amendment 2): a verdict that ignores asm.dtype -- a form nonlinear at the level 1e-4
# passes the single-precision tolerance 1e-3 and must fail the double-precision one 1e-6 after
# asm.double() -- and valid forms that stop passing after asm.float() / asm.double()
@pytest.mark.parametrize("name", ["tri6c", "tet"])
def test_the_verdict_depends_on_the_precision(name):
    mesh = R.fresh(name)
    asm = R.form_class([R.sfield("u", "v")], forward=lambda self, u, v: u * v).from_spaces(
        {"u": FS(mesh, "Lagrange", 1)})
    slightly = lambda u, v: u * v * (1.0 + 1e-4 * u)    # noqa: E731
    valid = lambda u, v, gradu, gradv: u * v + gradu @ gradv     # noqa: E731
    asm(func=valid)
    asm.float()
    asm(func=valid)
    asm()
    K = asm(func=slightly)                              # accepted at rtol 1e-3
    assert K.values.dtype == torch.float32
    asm.double()
    asm.update_points(mesh.points)
    asm(func=valid)
    asm()
    for _ in range(2):
        with pytest.raises(ValueError):
            asm(func=slightly)                          # rejected at rtol 1e-6, not served from float32
    asm.float()
    asm(func=slightly)


# catches (amendment 2): a verdict shared between assemblers in which the same function means another
# form -- p a scalar datum in one (bilinear), a trial field in the other (a product of two trial
# fields) -- in both orders (a global cache keyed by the code object alone accepts or rejects wrongly)
@pytest.mark.parametrize("name", ["tri", "tet"])
def test_the_verdict_is_not_shared_between_assemblers(name):
    one = R.form_class([R.sfield("u", "v")], forward=lambda self, u, v: u * v).from_spaces(
        {"u": R.space(name, "Lagrange", 1)})
    two = lagrange_two_fields(name)
    g1 = lambda u, v, p: u * v * p                      # noqa: E731
    one(func=g1, scalar_data={"p": 2.0})
    with pytest.raises(ValueError):
        two(func=g1)
    g2 = lambda u, v, p: u * v * p                      # noqa: E731
    with pytest.raises(ValueError):
        two(func=g2)
    one(func=g2, scalar_data={"p": 2.0})


# catches (amendment 2): a probe repeated on every call (the device synchronisations the cache removes):
# the integrand is called fewer times on the second call with it than on the first, and as often on
# the third as on the second
@pytest.mark.parametrize("name", ["tri", "tet"])
def test_the_probe_is_not_repeated(name):
    asm = lagrange_two_fields(name)
    calls = []

    def counted(u, v):
        calls.append(1)
        return u * v
    counts = []
    for _ in range(3):
        calls.clear()
        asm(func=counted)
        counts.append(len(calls))
    assert counts[1] < counts[0] and counts[2] == counts[1], counts


# catches (amendment 2): a mesh without cells on which errors of the signature are not raised (no
# trial or test argument, an unknown name, a trial argument in a linear form), or on which the probe
# is not skipped (the empty matrix of a non-bilinear form)
@pytest.mark.parametrize("D", [2, 3])
def test_without_cells_the_probe_is_skipped_but_the_signature_is_checked(D):
    mesh = R.empty_mesh(D)
    asm = R.form_class([R.sfield("u", "v")], forward=lambda self, u, v: u * v).from_spaces(
        {"u": FS(mesh, "Lagrange", 1)})
    K = asm(func=lambda u, v: u * u * v)
    assert K.values.numel() == 0 and tuple(K.shape) == (mesh.n_points,) * 2
    for func in (lambda u, k: u * k, lambda v, k: v * k, lambda u, v, nope: u * v):
        with pytest.raises(ValueError):
            asm(func=func, scalar_data={"k": 1.0} if "k" in func.__code__.co_varnames else None)
    for func in (lambda u, v: u * v, lambda k: k):
        with pytest.raises(ValueError):
            asm.assemble_vector(func=func, scalar_data={"k": 1.0} if "k" in func.__code__.co_varnames else None)


# ======================================================================================
# amendment 3: one geometry after load_state_dict
# ======================================================================================
def fd_form(self, E, F, w):
    # the declared field and a field_data field: both evaluators matter
    return (E * F).sum() + (w * E).sum() * (w * F).sum()


def picklable_class():
    """A SpaceAssembler subclass that pickle can find by name in this module."""
    cls = globals().get("PicklableForm")
    if cls is None:
        cls = R.form_class([R.sfield("E", "F")], forward=fd_form, name="PicklableForm")
        cls.__module__ = __name__
        cls.__qualname__ = "PicklableForm"
        globals()["PicklableForm"] = cls
    return cls


def clone_state(asm):
    return {k: v.detach().clone() for k, v in asm.state_dict().items()}


# catches (amendment 3): an assembler with more than one geometry after load_state_dict -- an evaluator
# created for a field_data space after update_points(p1) that keeps its own points when a state saved at
# p0 is loaded, after asm.float(); asm.double() have separated the evaluators' buffers, with assign=True
# (which replaces the buffers), in a deepcopy and in a pickled copy (both keep the evaluators' shared
# points tensor, so a load by copy reaches every evaluator through the alias; with assign=True it does
# not); lazily created evaluators in state_dict (the strict load fails)
@pytest.mark.parametrize("name", ["tri6c", "tet"])
@pytest.mark.parametrize("case", ["float-double", "assign", "deepcopy", "deepcopy-assign", "pickle", "pickle-assign"])
def test_one_geometry_after_load_state_dict(name, case):
    mesh = R.fresh(name)
    cls = picklable_class()
    asm = cls.from_spaces({"E": FS(mesh, "N1curl", 1)})
    W = FS(mesh, "RT", 1)
    w = torch.randn(W.n_dofs, generator=torch.Generator().manual_seed(301), dtype=DT)
    sd0 = clone_state(asm)
    keys0 = list(asm.state_dict())
    p1 = mesh.points.detach() + 0.03 * torch.randn(mesh.points.shape, generator=torch.Generator().manual_seed(302),
                                                   dtype=DT)
    asm.update_points(p1)
    K1 = R.dense(asm(field_data={"w": (W, w)}))       # W's evaluator is created at p1
    assert list(asm.state_dict()) == keys0, "lazily created evaluators must not be in state_dict"
    target, Wt = asm, W
    if case == "float-double":
        asm.float()
        asm.double()
    elif case.startswith("deepcopy"):
        target, Wt = copy.deepcopy((asm, W))
    elif case.startswith("pickle"):
        target, Wt = pickle.loads(pickle.dumps((asm, W)))
    target.load_state_dict(sd0, assign=case.endswith("assign"))
    K = R.dense(target(field_data={"w": (Wt, w)}))
    ref_mesh = R.fresh(name)                           # the same mesh at p0
    ref = R.dense(cls.from_spaces({"E": FS(ref_mesh, "N1curl", 1)})(field_data={"w": (FS(ref_mesh, "RT", 1), w)}))
    assert float((K1 - ref).abs().max()) > 1e-6, "control: the geometry at p1 differs"
    close(K, ref, what="after load_state_dict (%s): every evaluator at p0" % case, **TIGHT)
    xi, wq = R.library_rule(mesh.entities.dim, target.quadrature_order)
    close(target.x, R.Geometry(ref_mesh).map(xi)[0], what="asm.x at p0", **TIGHT)


# catches (amendment 3): state_dict keys that change with calls introducing new field_data spaces, a
# state saved before such calls that does not load strictly after them, a state saved after them that
# does not load strictly into an assembler that never made them
@pytest.mark.parametrize("name", ["tri6c", "tet"])
def test_state_dict_keys_do_not_depend_on_field_data(name):
    mesh = R.fresh(name)
    cls = picklable_class()
    asm = cls.from_spaces({"E": FS(mesh, "N1curl", 1)})
    before = clone_state(asm)
    gen = torch.Generator().manual_seed(303)
    for family, degree in (("RT", 1), ("Lagrange", 2), ("DG", 1)):
        W = FS(mesh, family, degree)
        w = torch.randn(W.n_dofs, generator=gen, dtype=DT)
        asm(func=lambda E, F, w: (E * F).sum() * (1.0 + 0.1 * w.sum()), field_data={"w": (W, w)})
    assert list(asm.state_dict()) == list(before)
    asm.load_state_dict(before)                         # strict
    after = clone_state(asm)
    other = cls.from_spaces({"E": FS(R.fresh(name), "N1curl", 1)})
    other.load_state_dict(after)                        # strict, vice versa


# ======================================================================================
# amendment 4: kinds of data
# ======================================================================================
# catches (amendment 4): boolean scalar / element / quadrature data converted to floating point (a
# torch.where on them then fails), integer data left integer, boolean or integer point data and
# field_data not converted to the real dtype of the assembler's precision; the values of the form
@pytest.mark.parametrize("name", ["tri6c", "tet"])
def test_kinds_of_data(name):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    E, n = mesh.entities.n_cell, mesh.n_points
    P, W = R.space(name, "Lagrange", 1), R.space(name, "Lagrange", 2)
    asm = R.form_class([R.sfield("u", "v")], forward=lambda self, u, v: u * v).from_spaces({"u": P})
    Q = asm.n_quadrature
    gen = torch.Generator().manual_seed(401)
    me, mq = torch.rand(E, generator=gen) > 0.5, torch.rand(E, Q, generator=gen) > 0.5
    ids, iq = torch.randint(0, 4, (E,), generator=gen), torch.randint(0, 3, (E, Q), generator=gen)
    pdi, pdb = torch.randint(0, 5, (n,), generator=gen), torch.rand(n, generator=gen) > 0.5
    fdi = torch.randint(-2, 3, (W.n_dofs,), generator=gen)
    seen = {}

    def f(u, v, me, mq, fl, pf, ids, iq, si, pdi, pdb, gradpdi, fdi, gradfdi):
        for key, t in (("me", me), ("mq", mq), ("fl", fl), ("pf", pf), ("ids", ids), ("iq", iq), ("si", si),
                       ("pdi", pdi), ("pdb", pdb), ("gradpdi", gradpdi), ("fdi", fdi), ("gradfdi", gradfdi)):
            seen[key] = t.dtype
        c = (torch.where(me, 2.0, 1.0) + torch.where(mq, 0.5, 0.0) + torch.where(fl, 1.0, 0.0)
             + torch.where(pf, 0.25, 0.0) + ids + iq + si + pdi + pdb + gradpdi.sum() + fdi + gradfdi.sum())
        return c * u * v
    K = R.dense(asm(func=f, element_data={"me": me, "ids": ids}, quadrature_data={"mq": mq, "iq": iq},
                    scalar_data={"fl": torch.tensor(True), "pf": True, "si": torch.tensor(3)},
                    point_data={"pdi": pdi, "pdb": pdb}, field_data={"fdi": (W, fdi)}))
    for key in ("me", "mq", "fl", "pf"):
        assert seen[key] == torch.bool, "%s reaches forward as %s, boolean data stays boolean" % (key, seen[key])
    for key in ("ids", "iq", "si", "pdi", "pdb", "gradpdi", "fdi", "gradfdi"):
        assert seen[key] == DT, "%s reaches forward as %s, expected the real dtype" % (key, seen[key])
    rule = R.library_rule(D, asm.quadrature_order)
    vi, gi = R.point_data_tables(mesh, pdi.double(), rule)
    vb, _ = R.point_data_tables(mesh, pdb.double(), rule)
    tw = R.tables(mesh, "Lagrange", 2, rule)
    fv, fg = R.field_tables(tw["value"], fdi.double(), W.cell_dofs), R.field_tables(tw["der"], fdi.double(), W.cell_dofs)
    coef = (torch.where(me, 2.0, 1.0).double()[:, None] + 0.5 * mq.double() + 1.0 + 0.25 + ids.double()[:, None]
            + iq.double() + 3.0 + vi + vb + gi.sum(-1) + fv + fg.sum(-1))
    K_ref = R.dense(asm(func=lambda u, v, c: c * u * v, quadrature_data={"c": coef}))
    close(K, K_ref, what="the form with boolean and integer data", **TIGHT)


# ======================================================================================
# amendment 5: reserved names
# ======================================================================================
# catches (amendment 5): x or gradx accepted as data keys; a field_data key that reserves only its own
# space's derivative instead of every prefix; a point_data key reserving more than grad; Python
# keywords accepted as field names; field_data under a test name accepted (KeyError: fields are
# identified by their trial name)
def test_reserved_names():
    mesh = R.fixture("tri")
    E = mesh.entities.n_cell
    P, VN, W = R.space("tri", "Lagrange", 1), R.space("tri", "N1curl", 1), R.space("tri", "RT", 1)
    asm = R.form_class([R.sfield("u", "v"), R.sfield("E", "F")], forward=TA.err_form).from_spaces({"u": P, "E": VN})
    Q = asm.n_quadrature
    w = torch.zeros(W.n_dofs, dtype=DT)
    for kwargs in (dict(scalar_data={"gradx": 1.0}), dict(element_data={"gradx": torch.ones(E)}),
                   dict(quadrature_data={"gradx": torch.ones(E, Q)}), dict(point_data={"gradx": torch.ones(mesh.n_points)}),
                   dict(field_data={"gradx": (W, w)}), dict(element_data={"x": torch.ones(E)}),
                   dict(field_data={"x": (W, w)})):
        with pytest.raises(ValueError):
            asm(**kwargs)
    for other in ("gradw", "curlw", "divw"):
        for channel in ("scalar_data", "element_data"):
            value = 1.0 if channel == "scalar_data" else torch.ones(E)
            with pytest.raises(ValueError):
                asm(field_data={"w": (W, w)}, **{channel: {other: value}})
    with pytest.raises(ValueError):
        asm(point_data={"rho": torch.ones(mesh.n_points)}, scalar_data={"gradrho": 1.0})
    asm(point_data={"rho": torch.ones(mesh.n_points)}, scalar_data={"curlrho": 1.0, "divrho": 2.0})
    SF = R.feature("SpaceField")
    for word in ("lambda", "class", "def", "None", "True", "if", "return"):
        for trial, test in ((word, "v"), ("u", word)):
            with pytest.raises(ValueError):
                R.form_class([SF(trial, test)], forward=lambda self, u, v: u * v).from_spaces({trial: P})
    for test_name, values in (("v", torch.zeros(P.n_dofs, dtype=DT)), ("F", torch.zeros(VN.n_dofs, dtype=DT))):
        with pytest.raises(KeyError):
            asm(field_data={"s": (test_name, values)})


# ======================================================================================
# amendment 6: SpaceLayout.cat
# ======================================================================================
# catches (amendment 6): a 0-d tensor treated as a weak scalar instead of a constant whose dtype takes
# part in the promotion, None rejected instead of counting as missing, NumPy scalars rejected or
# treated as tensors (they are weak like Python numbers)
@pytest.mark.parametrize("name", ["tri", "tet10c"])
def test_cat_with_constants_none_and_numpy_scalars(name):
    asm, lays, spaces, comps, sizes = layouts(name)
    off = R.field_offsets(["E", "u", "p"], sizes)
    N = sum(sizes.values())
    u = torch.randn(spaces["u"].n_dofs, comps["u"], generator=torch.Generator().manual_seed(601), dtype=DT)
    for lay in lays:
        z = lay.cat({"p": torch.tensor(3.0, dtype=torch.float32)})
        assert z.dtype == torch.float32, "a 0-d tensor takes part in the promotion"
        assert bool((z[off["p"]:] == 3.0).all()) and float(z[:off["p"]].abs().max()) == 0.0
        assert lay.cat({"u": u, "p": torch.tensor(1j, dtype=torch.complex64)}).dtype == torch.complex128
        assert lay.cat({"u": u.float(), "p": torch.tensor(2.0, dtype=DT)}).dtype == DT
        y = lay.cat({"u": None, "p": 1.0})
        assert y.dtype == DT and float(y[:off["p"]].abs().max()) == 0.0 and bool((y[off["p"]:] == 1.0).all())
        assert float(lay.cat(u=None).abs().max()) == 0.0 and lay.cat(u=None).shape == (N,)
        close(lay.cat({"u": u, "E": None}), lay.cat({"u": u}), **TIGHT)
        a = lay.cat({"p": np.float64(2.0)})
        assert a.dtype == DT and bool((a[off["p"]:] == 2.0).all())
        assert lay.cat({"u": u.float(), "p": np.float64(2.0)}).dtype == torch.float32, "NumPy scalars are weak"
        assert lay.cat({"p": np.complex128(1j)}).dtype == torch.complex128
        b = lay.cat({"p": np.int64(3)})
        assert b.dtype == DT and bool((b[off["p"]:] == 3.0).all())
        with pytest.raises(ValueError):
            lay.cat({"u": u.reshape(-1)})


# ======================================================================================
# amendment 7: further error types
# ======================================================================================
# catches (amendment 7): points that are not floating point accepted or rejected with another error
# than TypeError (in __call__, assemble_vector and update_points), a non-callable func not ValueError,
# dof_index with component None or a bool not TypeError, components that are not an int >= 1 not
# ValueError
def test_further_error_types():
    mesh = R.fresh("tri")
    P = FS(mesh, "Lagrange", 1)
    asm = R.form_class([R.sfield("u", "v", components=2)], forward=lambda self, u, v: (u * v).sum(),
                       forward_vector=lambda self, v: v.sum()).from_spaces({"u": P})
    for bad in (mesh.points.long(), mesh.points.to(torch.int32), mesh.points > 0):
        with pytest.raises(TypeError):
            asm(points=bad)
        with pytest.raises(TypeError):
            asm.assemble_vector(points=bad)
        with pytest.raises(TypeError):
            asm.update_points(bad)
    asm()
    for func in (3, "forward", [1], 2.5):
        with pytest.raises(ValueError):
            asm(func=func)
        with pytest.raises(ValueError):
            asm.assemble_vector(func=func)
    lay = asm.layout
    for component in (None, True, False):
        with pytest.raises(TypeError):
            lay.dof_index("u", 0, component=component)
        with pytest.raises(TypeError):
            lay.dof_index("u", torch.tensor([0, 1]), component=component)
    SF = R.feature("SpaceField")
    for components in ("2", 2.0, None, -1, True):
        with pytest.raises(ValueError):
            R.form_class([SF("u", "v", components=components)], forward=lambda self, u, v: (u * v).sum()).from_spaces(
                {"u": P})


# ======================================================================================
# amendment 8: further rules
# ======================================================================================
# catches (amendment 8): batch_size >= E not one chunk -- once the verdict is cached, the integrand is
# evaluated as often for E, E + 1 and 10 E, and more often for E - 1 (two chunks) -- and results that
# differ from the unchunked assembly
@pytest.mark.parametrize("name", ["tri", "tet"])
def test_batch_size_beyond_the_cells_is_one_chunk(name):
    E = R.fixture(name).entities.n_cell
    asm = lagrange_two_fields(name)
    calls = []

    def counted(u, v, gradu, gradv):
        calls.append(1)
        return u * v + gradu @ gradv
    ref = R.dense(asm(func=counted))
    counts = {}
    for bs in (-1, E, E + 1, 10 * E, E - 1):
        calls.clear()
        K = R.dense(asm(func=counted, batch_size=bs))
        counts[bs] = len(calls)
        close(K, ref, what="batch_size %d" % bs, **TIGHT)
    assert counts[E] == counts[E + 1] == counts[10 * E] < counts[E - 1], counts


# catches (amendment 8): asm.type(dtype) that casts the index buffers (nn.Module.type casts every
# buffer), or that rebuilds the index tensors when nothing changes; points given in another floating
# dtype that do not change asm.dtype
@pytest.mark.parametrize("name", ["tri6c", "tet"])
def test_type_and_points_of_another_dtype(name):
    mesh = R.fresh(name)
    V = FS(mesh, "N1curl", 1)
    asm = R.form_class([R.sfield("E", "F"), R.sfield("p", "q")],
                       forward=lambda self, E, F, p, q: (E * F).sum() + p * q + p * F.sum(),
                       forward_vector=lambda self, F, q: F.sum() + q).from_spaces({"E": V, "p": FS(mesh, "DG", 0)})
    K = asm()
    sig = K.layout_signature
    asm.type(DT)
    K64 = asm()
    assert K64.layout_signature == sig, "asm.type(dtype) on the current dtype keeps the index tensors"
    asm.type(torch.float32)
    assert asm.dtype == torch.float32
    K32 = asm()
    assert K32.values.dtype == torch.float32
    assert K32.row_indices.dtype == torch.long and K32.col_indices.dtype == torch.long
    close(R.dense(K32), R.dense(K), rtol=2e-5, atol=2e-5, what="after asm.type(float32)")
    assert asm.assemble_vector().dtype == torch.float32
    asm.type(DT)
    asm.update_points(mesh.points)
    close(R.dense(asm()), R.dense(K), what="back in float64", **TIGHT)
    K32p = asm(points=mesh.points.float())
    assert asm.dtype == torch.float32 and K32p.values.dtype == torch.float32, "points of another dtype"
    close(R.dense(K32p), R.dense(K), rtol=2e-5, atol=2e-5)
    K64p = asm(points=mesh.points.double())
    assert asm.dtype == DT and K64p.values.dtype == DT
    close(R.dense(K64p), R.dense(K), **TIGHT)
