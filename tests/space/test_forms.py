"""Tests of the ready-made electromagnetic forms of unit 4: ``tangential`` and the forms ``CurlCurl``,
``VectorMass``, ``TimeHarmonicMaxwell``, ``TangentialMass`` and ``FacetLoad`` (em-slice design, draft 3,
sections 2.1 and 10, normative; tests 1 to 3 of section 5 and the tangential and form items of section 10
item 12).

Every expected value comes from

* the tangential trace written out component by component (``_reference.tangential_components``, without
  torch.linalg.cross), and explicit values that fix its sign;
* the same integrand written by hand on ``SpaceAssembler`` / ``SpaceFacetAssembler`` (units 2 and 3, tested
  there), entry by entry on dense matrices, with the data in every channel, real and complex;
* for the facet forms also my dense reference on facets (``_reference.facet_space_tables``: my facet
  geometry, outward normal and Whitney basis of the cell behind each facet), independent of the assemblers.

Skipped while ``from tensormesh.space import WavePort`` raises ImportError and neither
tensormesh/space/forms.py nor ports.py exists (feature not implemented yet).
"""
import inspect

import numpy as np
import pytest
import torch

from tensormesh.operator import Condenser

from . import _reference as R
from ._reference import DT, close

pytestmark = R.needs_em
space = R.space
TIGHT = dict(rtol=1e-12, atol=1e-12)
FORMS = ("CurlCurl", "VectorMass", "TimeHarmonicMaxwell", "TangentialMass", "FacetLoad")


def dim(name):
    return R.facts(name)[0]


def randn(gen, shape, dtype=DT):
    shape = tuple(shape)
    if dtype.is_complex:
        return (torch.randn(shape, generator=gen, dtype=DT) + 1j * torch.randn(shape, generator=gen, dtype=DT)).to(dtype)
    return torch.randn(shape, generator=gen, dtype=DT).to(dtype)


def hand_volume(forward, **attributes):
    return R.form_class([R.sfield("E", "F")], forward=forward, **attributes)


def hand_facet(forward=None, forward_vector=None, **attributes):
    return R.facet_form_class([R.sfield("E", "F")], forward=forward, forward_vector=forward_vector, **attributes)


# ======================================================================================
# test 1: tangential
# ======================================================================================
# catches (2.1, test 1): a tangential trace with the opposite sign or another rotation -- 2-D
# n[1] E[0] - n[0] E[1], 3-D E x n --, components mixed up, a batch [..., D] treated as one point (n[0]
# indexing the batch axis), a result of another shape or dtype; against the components written out for [D],
# [5, D] and [4, 3, D] in float64, float32 and complex128 (equal dtypes, item 10.12), under one and two levels
# of vmap (as inside an integrand), and explicit values that fix the sign
@pytest.mark.parametrize("D", [2, 3])
def test_tangential_against_components(D):
    tangential = R.em("tangential")
    gen = torch.Generator().manual_seed(401)
    for shape in [(D,), (5, D), (4, 3, D)]:
        for dtype in (torch.float64, torch.float32, torch.complex128):
            n, E = randn(gen, shape, dtype), randn(gen, shape, dtype)
            got = tangential(n, E)
            expected = R.tangential_components(n, E)
            assert got.dtype == dtype, (shape, dtype, got.dtype)
            tol = 1e-6 if dtype == torch.float32 else 1e-14
            close(got, expected, rtol=tol, atol=tol, what="tangential %s %s" % (shape, dtype))
    n, E = randn(gen, (6, D)), randn(gen, (6, D))
    close(torch.vmap(tangential)(n, E), R.tangential_components(n, E), rtol=1e-14, atol=1e-14, what="under vmap")
    n, E = randn(gen, (4, 3, D)), randn(gen, (4, 3, D))
    close(torch.vmap(torch.vmap(tangential))(n, E), R.tangential_components(n, E), rtol=1e-14, atol=1e-14,
          what="under two levels of vmap")
    if D == 2:
        cases = [((1.0, 0.0), (0.0, 1.0), 1.0), ((0.0, 1.0), (1.0, 0.0), -1.0), ((0.6, 0.8), (-0.8, 0.6), 1.0)]
    else:
        cases = [((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                 ((0.0, 1.0, 0.0), (0.0, 0.0, 2.0), (2.0, 0.0, 0.0))]
    for n, E, expected in cases:
        close(tangential(torch.tensor(n, dtype=DT), torch.tensor(E, dtype=DT)), torch.tensor(expected, dtype=DT),
              rtol=0, atol=1e-15, what="tangential(%s, %s)" % (n, E))


# catches (2.1, item 10.10, test 1, item 10.12): broadcastable but unequal shapes accepted ([3] with [4, 3],
# [1, 2] with [4, 2] -- torch.linalg.cross and * broadcast), other unequal shapes, two 0-d tensors, trailing
# sizes 1 and 4, unequal dtypes promoted (2-D, where * would promote, and 3-D; float32 with float64 and real with
# complex, both orders), non-tensors accepted; every input has a single fault; the error types of the design:
# ValueError for shapes, TypeError for dtypes and non-tensors
def test_tangential_errors():
    tangential = R.em("tangential")

    def ones(*shape, dtype=DT):
        return torch.ones(*shape, dtype=dtype)
    for n, E in [(ones(3), ones(4, 3)), (ones(4, 3), ones(3)), (ones(1, 2), ones(4, 2)), (ones(4, 2), ones(1, 2)),
                 (ones(2), ones(3)), (ones(5, 3), ones(4, 3)), (torch.tensor(1.0, dtype=DT), torch.tensor(2.0, dtype=DT)),
                 (ones(4), ones(4)), (ones(2, 4), ones(2, 4)), (ones(1), ones(1)), (ones(3, 1), ones(3, 1))]:
        with pytest.raises(ValueError):
            tangential(n, E)
    for D in (2, 3):
        for a, b in [(torch.float64, torch.float32), (torch.float32, torch.float64), (torch.float64, torch.complex128),
                     (torch.complex128, torch.float64), (torch.float32, torch.complex64),
                     (torch.complex64, torch.complex128)]:
            with pytest.raises(TypeError):
                tangential(ones(D, dtype=a), ones(D, dtype=b))
            with pytest.raises(TypeError):
                tangential(ones(4, D, dtype=a), ones(4, D, dtype=b))
    for n, E in [([1.0, 0.0], ones(2)), (ones(3), [1.0, 2.0, 3.0]), (np.ones(3), ones(3)), ((0.0, 1.0), (1.0, 0.0))]:
        with pytest.raises(TypeError):
            tangential(n, E)


# ======================================================================================
# test 2: each form equals the hand-written integrand
# ======================================================================================
def coefficients(name, asm, gen, cplx):
    """One coefficient per data channel of a volume assembler on fixture ``name``: label -> (channel, value)."""
    mesh = R.fixture(name)
    E, Q = mesh.entities.n_cell, asm.n_quadrature
    dtype = torch.complex128 if cplx else DT
    W = space(name, "Lagrange", 1)
    return {"scalar": ("scalar_data", (1.7 - 0.6j) if cplx else 1.7),
            "0-d tensor": ("scalar_data", randn(gen, (), dtype)),
            "element": ("element_data", randn(gen, (E,), dtype)),
            "quadrature": ("quadrature_data", randn(gen, (E, Q), dtype)),
            "point": ("point_data", randn(gen, (mesh.n_points,), dtype)),
            "field": ("field_data", (W, randn(gen, (W.n_dofs,), dtype)))}


def curlcurl_hand(self, curlE, curlF, nu):
    return nu * (curlE * curlF).sum()


def mass_hand(self, E, F, c):
    return c * (E * F).sum()


def maxwell_hand(self, curlE, curlF, E, F, mu_inv, eps, k0):
    return mu_inv * (curlE * curlF).sum() - k0 * k0 * eps * (E * F).sum()


# catches (2.1, test 2): a volume form that differs from its integrand -- a wrong sign or factor (+ k0^2,
# k0 instead of k0^2, mu_inv on the mass term, a lost factor nu or c), a coefficient taken from another
# channel or conjugated, the transposed matrix -- with each coefficient given in every data channel (scalar,
# 0-d tensor, element, quadrature, point and field data), real and complex, on N1curl in 2-D (scalar curl) and
# 3-D, straight and curved; built by from_spaces and called without func; and mu_inv S - k0^2 eps M for
# constants (k0 = 1.7, eps = 2.5, mu_inv = 0.6: none of the factors is 1)
@pytest.mark.parametrize("name", ["tri", "tri6c", "tet", "tet10c"])
@pytest.mark.parametrize("cplx", [False, True])
def test_volume_forms_equal_the_hand_written_integrands(name, cplx):
    V = space(name, "N1curl", 1)
    gen = torch.Generator().manual_seed(402)
    cc = R.em("CurlCurl").from_spaces({"E": V})
    ms = R.em("VectorMass").from_spaces({"E": V})
    mx = R.em("TimeHarmonicMaxwell").from_spaces({"E": V})
    hcc, hm, hmx = (hand_volume(f).from_spaces({"E": V}) for f in (curlcurl_hand, mass_hand, maxwell_hand))
    for label, (channel, value) in coefficients(name, cc, gen, cplx).items():
        for form, hand, key in ((cc, hcc, "nu"), (ms, hm, "c")):
            K, K_ref = form(**{channel: {key: value}}), hand(**{channel: {key: value}})
            assert K.values.dtype == K_ref.values.dtype, (label, K.values.dtype, K_ref.values.dtype)
            close(R.dense(K), R.dense(K_ref), what="%s with %s as %s" % (type(form).__name__, key, label), **TIGHT)
    d = {label: value for label, (_, value) in coefficients(name, mx, gen, cplx).items()}
    combos = [dict(point_data={"mu_inv": d["point"]}, element_data={"eps": d["element"]}, scalar_data={"k0": 1.7}),
              dict(scalar_data={"mu_inv": d["0-d tensor"], "k0": 1.7}, quadrature_data={"eps": d["quadrature"]}),
              dict(field_data={"mu_inv": d["field"]}, scalar_data={"eps": d["scalar"], "k0": torch.tensor(2.3, dtype=DT)}),
              dict(element_data={"mu_inv": d["element"]}, point_data={"eps": d["point"]}, scalar_data={"k0": 0.9})]
    for kwargs in combos:
        close(R.dense(mx(**kwargs)), R.dense(hmx(**kwargs)), what="TimeHarmonicMaxwell, %s" % kwargs.keys(), **TIGHT)
    k0, eps, mu_inv = 1.7, 2.5, 0.6
    S = R.dense(hcc(scalar_data={"nu": 1.0}))
    M = R.dense(hm(scalar_data={"c": 1.0}))
    close(R.dense(mx(scalar_data={"mu_inv": mu_inv, "eps": eps, "k0": k0})), mu_inv * S - k0 ** 2 * eps * M,
          what="mu_inv S - k0^2 eps M", **TIGHT)
    assert float(S.abs().max()) > 1e-2 and float(M.abs().max()) > 1e-3


# catches (2.1, test 2): VectorMass that is not c (E . F) for every space with value_shape [D] -- RT (the
# contravariant map) and, through func=VectorMass.forward, a Lagrange field with components = D declared with
# the names E / F (2.1); against the hand-written integrand on the same assembler, complex element data
@pytest.mark.parametrize("name", ["tri6c", "tet"])
def test_vector_mass_on_rt_and_vector_lagrange(name):
    mesh = R.fixture(name)
    D = dim(name)
    VectorMass = R.em("VectorMass")
    gen = torch.Generator().manual_seed(403)
    c = randn(gen, (mesh.entities.n_cell,), torch.complex128)
    VR = space(name, "RT", 1)
    close(R.dense(VectorMass.from_spaces({"E": VR})(element_data={"c": c})),
          R.dense(hand_volume(mass_hand).from_spaces({"E": VR})(element_data={"c": c})), what="VectorMass on RT", **TIGHT)
    VL = space(name, "Lagrange", 1)
    vec = R.form_class([R.sfield("E", "F", components=D)], forward=lambda self, E, F: (E * F).sum()).from_spaces({"E": VL})
    K = vec(func=VectorMass.forward, element_data={"c": c})
    assert tuple(K.shape) == (D * VL.n_dofs,) * 2
    close(R.dense(K), R.dense(vec(func=lambda E, F, c: c * (E * F).sum(), element_data={"c": c})),
          what="VectorMass.forward on Lagrange with %d components" % D, **TIGHT)


def tm_hand(self, E, F, n, gamma):
    return gamma * (R.tan_point(n, E) * R.tan_point(n, F)).sum()


def load_hand(self, F, g):
    return (g * F).sum()


def facet_dense_reference(mesh, V, facets, order, gamma_q, g_q):
    """My dense reference of the two facet forms on the given facets: sum FxW gamma (n x phi_j) . (n x phi_i) and
    sum FxW g . phi_i, with gamma [F, Q] and g [F, Q, D] at the library rule of the order."""
    D = mesh.entities.dim
    t = R.facet_space_tables(mesh, "N1curl", 1, facets, R.library_facet_rule(D, order))
    dt = torch.promote_types(gamma_q.dtype, g_q.dtype)              # einsum does not promote real with complex
    w, P, nrm = t["FxW"].to(dt), t["value"].to(dt), t["normal"].to(dt)
    gamma_q, g_q = gamma_q.to(dt), g_q.to(dt)
    T = R.tangential(nrm[:, :, None, :], P)
    if D == 2:
        local = torch.einsum("fq,fq,fqi,fqj->fij", w, gamma_q, T, T)
    else:
        local = torch.einsum("fq,fq,fqid,fqjd->fij", w, gamma_q, T, T)
    vec = torch.einsum("fq,fqd,fqid->fi", w, g_q, P)
    return (R.facet_place(local, V.cell_dofs, V.cell_dofs, t["cells"], (V.n_dofs, V.n_dofs)),
            R.facet_place_vector(vec, V.cell_dofs, t["cells"], V.n_dofs))


# catches (2.1, test 2): TangentialMass built from the full trace E . F (or with the normal part, or another
# sign of the 2-D trace in one factor only), a lost or conjugated gamma, FacetLoad not g . F (only the tangential
# part of g, a lost component), the facet forms not taking their data from facet_data, quadrature_data,
# point_data or scalar_data; against my dense reference on facets and the hand-written integrands, built by
# from_spaces on a side set and by from_assembler(vol) with like=K, 2-D and 3-D, straight and curved
@pytest.mark.parametrize("name", ["tri", "tri6c", "tet", "tet10c"])
def test_facet_forms_equal_their_integrands(name):
    mesh = R.fixture(name)
    D = dim(name)
    V = space(name, "N1curl", 1)
    TangentialMass, FacetLoad = R.em("TangentialMass"), R.em("FacetLoad")
    gen = torch.Generator().manual_seed(404)
    tm = TangentialMass.from_spaces({"E": V}, facets="boundary_part")
    facets = tm.facets.cpu()
    F_, Q = len(facets), tm.n_quadrature
    assert torch.equal(facets, mesh.entities.side_set_facets("boundary_part").cpu())
    gamma_f = randn(gen, (F_,), torch.complex128)
    g_q = randn(gen, (F_, Q, D), torch.complex128)
    A_ref, b_ref = facet_dense_reference(mesh, V, facets, tm.quadrature_order, gamma_f[:, None].expand(F_, Q), g_q)
    close(R.dense(tm(facet_data={"gamma": gamma_f})), A_ref, what="TangentialMass vs my dense reference", **TIGHT)
    fl = FacetLoad.from_spaces({"E": V}, facets="boundary_part")
    b = fl.assemble_vector(quadrature_data={"g": g_q})
    assert b.dtype == torch.complex128 and tuple(b.shape) == (V.n_dofs,)
    close(b, b_ref, what="FacetLoad vs my dense reference", **TIGHT)
    rho = randn(gen, (mesh.n_points,))
    htm = hand_facet(forward=tm_hand).from_spaces({"E": V}, facets="boundary_part")
    for kwargs in (dict(scalar_data={"gamma": 0.8 + 1.9j}), dict(scalar_data={"gamma": 2.0}),
                   dict(point_data={"gamma": rho}), dict(quadrature_data={"gamma": g_q[..., 0].real.contiguous()})):
        close(R.dense(tm(**kwargs)), R.dense(htm(**kwargs)), what="TangentialMass, %s" % list(kwargs), **TIGHT)
    hfl = hand_facet(forward_vector=load_hand).from_spaces({"E": V}, facets="boundary_part")
    for kwargs in (dict(scalar_data={"g": g_q[0, 0]}), dict(facet_data={"g": g_q[:, 0].real.contiguous()}),
                   dict(point_data={"g": randn(gen, (mesh.n_points, D))})):
        close(fl.assemble_vector(**kwargs), hfl.assemble_vector(**kwargs), what="FacetLoad, %s" % list(kwargs), **TIGHT)
    vol = R.em("CurlCurl").from_spaces({"E": V})
    K = vol(scalar_data={"nu": 1.0})
    B = TangentialMass.from_assembler(vol, facets="boundary_part")(scalar_data={"gamma": 1j}, like=K)
    assert B.row_indices is K.row_indices and B.col_indices is K.col_indices
    close(R.dense(B), 1j * R.dense(htm(scalar_data={"gamma": 1.0})), what="TangentialMass on the tensors of K", **TIGHT)
    full = R.dense(hand_facet(forward=lambda self, E, F, gamma: gamma * (E * F).sum()).from_spaces(
        {"E": V}, facets="boundary_part")(scalar_data={"gamma": 1.0}))
    assert float((full - R.dense(htm(scalar_data={"gamma": 1.0}))).abs().max()) > 1e-3, \
        "control: the full trace differs from the tangential one"


# ======================================================================================
# the declaration of the forms (2.1, items 10.9 and 10.12)
# ======================================================================================
REQUIRED = {"CurlCurl": ("forward", {"curlE", "curlF", "nu"}),
            "VectorMass": ("forward", {"E", "F", "c"}),
            "TimeHarmonicMaxwell": ("forward", {"curlE", "curlF", "E", "F", "mu_inv", "eps", "k0"}),
            "TangentialMass": ("forward", {"E", "F", "n", "gamma"}),
            "FacetLoad": ("forward_vector", {"F", "g"})}


# catches (2.1): an integrand that takes self (then func=Form.forward raises "'self' is not a valid argument",
# section 8), a default for a data name (the design: no defaults; the assembler never uses one, so only the
# signature shows it), *args / **kwargs, other data names, a class that is not the right kind of assembler or
# declares other fields than [SpaceField(trial="E", test="F")]
@pytest.mark.parametrize("form", FORMS)
def test_the_forms_are_declared_as_specified(form):
    cls = R.em(form)
    base = R.feature("SpaceAssembler") if form in ("CurlCurl", "VectorMass", "TimeHarmonicMaxwell") \
        else R.facet_feature()
    assert issubclass(cls, base), "%s is not a %s" % (form, base.__name__)
    method, names = REQUIRED[form]
    assert isinstance(inspect.getattr_static(cls, method), staticmethod), "%s.%s is not a staticmethod" % (form, method)
    params = inspect.signature(getattr(cls, method)).parameters
    assert "self" not in params, "%s.%s takes self" % (form, method)
    for p in params.values():
        assert p.default is inspect.Parameter.empty, "%s.%s: a default for %r" % (form, method, p.name)
        assert p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD), "%s.%s takes *%s" % (form, method, p.name)
    assert names <= set(params) <= names | {"x", "n"}, "%s.%s(%s)" % (form, method, list(params))
    fields = list(cls.fields)
    assert len(fields) == 1 and (fields[0].trial, fields[0].test, fields[0].components) == ("E", "F", 1)


# catches (2.1, test 2): a data name with a default (or taken from anywhere but the call): every data name of
# every form must be given at the call, a missing one raises ValueError as in SpaceAssembler -- also one of the
# three names of TimeHarmonicMaxwell
@pytest.mark.parametrize("name", ["tri", "tet"])
def test_a_missing_data_name_raises(name):
    V = space(name, "N1curl", 1)
    D = dim(name)
    for form, method, given in [("CurlCurl", "__call__", {}), ("VectorMass", "__call__", {}),
                                ("TimeHarmonicMaxwell", "__call__", {"mu_inv": 1.0, "eps": 1.0}),
                                ("TimeHarmonicMaxwell", "__call__", {"mu_inv": 1.0, "k0": 1.0}),
                                ("TimeHarmonicMaxwell", "__call__", {"eps": 1.0, "k0": 1.0}),
                                ("TangentialMass", "__call__", {}), ("FacetLoad", "assemble_vector", {})]:
        asm = R.em(form).from_spaces({"E": V})
        with pytest.raises(ValueError):
            getattr(asm, method)(scalar_data=given)
    ok = R.em("FacetLoad").from_spaces({"E": V}).assemble_vector(scalar_data={"g": torch.ones(D, dtype=DT)})
    assert float(ok.abs().max()) > 0


# catches (2.1, item 10.9, test 2): a curl form that accepts a space without curl (CurlCurl and
# TimeHarmonicMaxwell on RT or on a Lagrange field must raise as for any integrand asking for curlE); a
# forward_vector or forward invented where the design says the placeholder stays (FacetLoad() and
# TangentialMass.assemble_vector() and the volume forms' assemble_vector raise NotImplementedError)
@pytest.mark.parametrize("name", ["tri", "tet"])
def test_missing_derivatives_and_integrands_raise(name):
    D = dim(name)
    for family in ("RT", "Lagrange"):
        W = space(name, family, 1)
        with pytest.raises(ValueError):
            R.em("CurlCurl").from_spaces({"E": W})(scalar_data={"nu": 1.0})
        with pytest.raises(ValueError):
            R.em("TimeHarmonicMaxwell").from_spaces({"E": W})(scalar_data={"mu_inv": 1.0, "eps": 1.0, "k0": 1.0})
    V = space(name, "N1curl", 1)
    with pytest.raises(NotImplementedError):
        R.em("FacetLoad").from_spaces({"E": V})(scalar_data={"g": torch.ones(D, dtype=DT)})
    with pytest.raises(NotImplementedError):
        R.em("TangentialMass").from_spaces({"E": V}).assemble_vector(scalar_data={"gamma": 1.0})
    for form in ("CurlCurl", "VectorMass", "TimeHarmonicMaxwell"):
        with pytest.raises(NotImplementedError):
            R.em(form).from_spaces({"E": V}).assemble_vector()


# ======================================================================================
# func= with each static integrand (item 10.12) and complex_basis
# ======================================================================================
# catches (item 10.12, 2.1): an integrand that cannot be passed as func= (a method with self, section 8) or that
# assembles something else through func= than through its class -- each of the five static integrands on a
# hand-made assembler of my own (volume and facet), equal to the hand-written integrand; TangentialMass.forward on
# a class with complex_basis = True (n and E then arrive complex, and tangential must accept equal complex
# dtypes), equal to the real-basis form with a complex gamma
@pytest.mark.parametrize("name", ["tri6c", "tet10c"])
def test_func_with_each_static_integrand(name):
    mesh = R.fixture(name)
    D = dim(name)
    V = space(name, "N1curl", 1)
    gen = torch.Generator().manual_seed(405)
    vol = hand_volume(lambda self, E, F: (E * F).sum()).from_spaces({"E": V})
    eps = randn(gen, (mesh.entities.n_cell,), torch.complex128)
    pairs = [(R.em("CurlCurl").forward, curlcurl_hand, dict(scalar_data={"nu": 0.7})),
             (R.em("VectorMass").forward, mass_hand, dict(element_data={"c": eps})),
             (R.em("TimeHarmonicMaxwell").forward, maxwell_hand,
              dict(scalar_data={"mu_inv": 0.6, "k0": 1.7}, element_data={"eps": eps}))]
    for func, hand, kwargs in pairs:
        close(R.dense(vol(func=func, **kwargs)), R.dense(hand_volume(hand).from_spaces({"E": V})(**kwargs)),
              what="func=%s" % func.__qualname__, **TIGHT)
    bnd = hand_facet(forward=lambda self, E, F: (E * F).sum()).from_spaces({"E": V}, facets="boundary_part")
    F_, Q = int(bnd.facets.shape[0]), bnd.n_quadrature
    gamma = randn(gen, (F_,), torch.complex128)
    htm = hand_facet(forward=tm_hand).from_spaces({"E": V}, facets="boundary_part")
    close(R.dense(bnd(func=R.em("TangentialMass").forward, facet_data={"gamma": gamma})),
          R.dense(htm(facet_data={"gamma": gamma})), what="func=TangentialMass.forward", **TIGHT)
    g = randn(gen, (F_, Q, D), torch.complex128)
    close(bnd.assemble_vector(func=R.em("FacetLoad").forward_vector, quadrature_data={"g": g}),
          hand_facet(forward_vector=load_hand).from_spaces({"E": V}, facets="boundary_part").assemble_vector(
              quadrature_data={"g": g}), what="func=FacetLoad.forward_vector", **TIGHT)
    seen = {}

    def spy(self, E, F, n):
        seen["n"], seen["E"] = n.dtype, E.dtype
        return (E * F).sum()
    cb = hand_facet(forward=spy, complex_basis=True).from_spaces({"E": V}, facets="boundary_part")
    cb()
    assert seen["n"] == torch.complex128 and seen["E"] == torch.complex128, "control: complex_basis passes n complex"
    K = cb(func=R.em("TangentialMass").forward, scalar_data={"gamma": 0.7 - 1.1j})
    assert K.values.dtype == torch.complex128
    close(R.dense(K), R.dense(htm(scalar_data={"gamma": 0.7 - 1.1j})),
          what="TangentialMass.forward with complex_basis", **TIGHT)


# ======================================================================================
# test 3: one pattern for the volume forms, the port matrix on it, one Condenser for a sweep
# ======================================================================================
# catches (2.1, 2.3, test 3): S and M from func= on one assembler on different row / column tensors (the
# executed pair differs, or the pattern is rebuilt per integrand), S - k0^2 M + gamma T that loses the
# layout_signature of S (then a Condenser built on the first frequency rejects the next one: AssertionError);
# the sweep with one Condenser equals the same sweep with my hand-written integrands and a fresh Condenser per
# frequency
@pytest.mark.parametrize("name", ["tri", "tet"])
def test_one_pattern_and_one_condenser_for_a_sweep(name):
    mesh = R.fixture(name)
    V = space(name, "N1curl", 1)
    gen = torch.Generator().manual_seed(406)
    E_ = mesh.entities.n_cell
    eps = 1.0 + torch.rand(E_, generator=gen, dtype=DT) - 0.3j * torch.rand(E_, generator=gen, dtype=DT)
    vol = R.em("TimeHarmonicMaxwell").from_spaces({"E": V})
    S = vol(func=R.em("CurlCurl").forward, scalar_data={"nu": 1.0})
    M = vol(func=R.em("VectorMass").forward, element_data={"c": eps})
    assert S.row_indices is M.row_indices and S.col_indices is M.col_indices
    assert S.layout_signature == M.layout_signature
    T = R.em("TangentialMass").from_assembler(vol, facets="boundary_part")(scalar_data={"gamma": 1.0}, like=S)
    assert T.layout_signature == S.layout_signature and T.values.dtype == DT
    ports = set(mesh.entities.side_set_facets("boundary_part").tolist())
    walls = torch.tensor(sorted(set(mesh.entities.boundary_facets.tolist()) - ports))
    mask = vol.layout.boundary_mask("E", selector=walls)
    b = torch.randn(V.n_dofs, generator=gen, dtype=DT).to(torch.complex128)
    hvol = hand_volume(lambda self, curlE, curlF, E, F, eps, k2: (curlE * curlF).sum() - k2 * eps * (E * F).sum()
                       ).from_spaces({"E": V})
    htm = hand_facet(forward=tm_hand).from_assembler(hvol, facets="boundary_part")
    cond = Condenser(mask)
    for k0 in (0.8, 1.3, 2.1):
        gamma = 1j * k0
        A = S - k0 ** 2 * M + gamma * T
        assert A.layout_signature == S.layout_signature
        A_, b_ = cond(A, b)
        E = cond.recover(A_.solve(b_, method="lu"))
        K_ref = hvol(element_data={"eps": eps}, scalar_data={"k2": k0 ** 2})
        A_ref = K_ref + htm(scalar_data={"gamma": gamma}, like=K_ref)
        cref = Condenser(mask)
        Ar_, br_ = cref(A_ref, b)
        E_ref = cref.recover(Ar_.solve(br_, method="lu"))
        close(E, E_ref, rtol=1e-9, atol=1e-9, what="the sweep at k0 = %g" % k0)
        assert float(E.abs().max()) > 1e-3
