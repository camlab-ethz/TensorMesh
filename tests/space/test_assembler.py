"""Tests of ``SpaceAssembler``: equivalence with the existing assemblers and the mechanics.

Specification: sections 2 and 3 of the assembler design (draft 3), tests 1 to 3, 8 to 14, 18,
19 and 21 to 23 of its section 5. Every expected value comes from

* the existing assemblers (``ElementAssembler``, whose ``u`` is the test (row) function, so its
  integrands below are written with the roles swapped; ``NodeAssembler``;
  ``MixedElementAssembler``, whose trial argument indexes columns, as here), entry by entry on
  dense matrices;
* my own dense reference assembler of ``_reference.py`` (my geometry, my Whitney / RT / nodal
  bases and Piola maps, my quadrature or the library's points, placed with ``V.cell_dofs``),
  never from ``SpaceEvaluator.basis``;
* self-consistency where the specification states an identity (complex = real + i imaginary,
  chunked = unchunked, ``field_data`` = ``quadrature_data`` from ``ev.value``).

Every form used against a reference is non-symmetric (test 21), with an explicit control that its
reference matrix is far from its transpose. Skipped as a whole while ``from tensormesh.space
import SpaceAssembler`` raises ImportError (feature not implemented yet).
"""
import math

import pytest
import torch

from tensormesh.assemble import ElementAssembler, Field, MixedElementAssembler, NodeAssembler
from tensormesh.operator import Condenser

from . import _reference as R
from ._reference import DT, close

pytestmark = R.needs_assembler
space = R.space
TIGHT = dict(rtol=1e-12, atol=1e-12)
#: control of the orientation tests: ||A - A^T|| / ||A|| of every reference, far above the 1e-12 of
#: the comparisons, so that the transposed matrix (or block) fails them
ASYM = 1e-3


def FS(mesh, family, degree):
    return R.api("FunctionSpace")(mesh, family=family, degree=degree)


def randn(gen, *shape, cplx=False):
    t = torch.randn(*shape, generator=gen, dtype=DT)
    if cplx:
        t = t + 1j * torch.randn(*shape, generator=gen, dtype=DT)
    return t


def mesh_order(name):
    return R.facts(name)[1]


def dim(name):
    return R.facts(name)[0]


def coo_pairs(K):
    """Set of stored (row, col) pairs."""
    return set(zip(K.row_indices.cpu().tolist(), K.col_indices.cpu().tolist()))


# ======================================================================================
# test 1: scalar Lagrange forms against ElementAssembler / NodeAssembler (mesh order)
# ======================================================================================
def sa_scalar(self, u, v, gradu, gradv, x, rho, gradrho, beta, gradbeta, eps, J, kappa):
    # trial u -> columns, test v -> rows; every data channel; non-symmetric terms
    return (kappa * (gradu @ gradv) + (gradrho @ gradu) * v + eps * u * v + J * u * gradv[0]
            + x[1] * u * v + (beta @ gradu) * v + 0.5 * (gradbeta[0] @ gradu) * v)


def sa_scalar_vector(self, v, gradv, x, rho, gradrho, J, kappa):
    return J * v + kappa * (gradrho @ gradv) + x[0] * v + rho * v


KAPPA = 1.25      # baked into the references: ElementAssembler / NodeAssembler cannot take 0-d scalar_data


class EAScalar(ElementAssembler):
    """The same form for ElementAssembler, whose ``u`` is the test (row) function: roles swapped."""

    def forward(self, u, v, gradu, gradv, x, rho, gradrho, beta, gradbeta, eps, J):
        return (KAPPA * (gradv @ gradu) + (gradrho @ gradv) * u + eps * v * u + J * v * gradu[0]
                + x[1] * v * u + (beta @ gradv) * u + 0.5 * (gradbeta[0] @ gradv) * u)


class NAScalar(NodeAssembler):
    def forward(self, v, gradv, x, rho, gradrho, J):
        return J * v + KAPPA * (gradrho @ gradv) + x[0] * v + rho * v


def lagrange_data(mesh, Q, seed):
    gen = torch.Generator().manual_seed(seed)
    E, D, n = mesh.entities.n_cell, mesh.entities.dim, mesh.n_points
    return dict(rho=randn(gen, n), beta=randn(gen, n, D), eps=torch.rand(E, generator=gen, dtype=DT) + 0.5,
                J=randn(gen, E, Q))


# catches (test 1, constraint 3): a scalar Lagrange form that differs from ElementAssembler's at
# the mesh order, straight and curved, 2-D and 3-D, in any channel -- the transposed matrix (the
# form is non-symmetric), a missing JxW, point data interpolated with the wrong basis or its
# gradient with the transposed Jacobian (sheared cells), [*S, D] of a vector point datum's gradient
# read as [D, *S], element / quadrature data misplaced, x not the physical point; and an
# assemble_vector that differs from NodeAssembler's
@pytest.mark.parametrize("name", ["tri", "tri6c", "tri10", "tet", "tet10c", "gen-tri6c"])
def test_lagrange_at_the_mesh_order_equals_the_element_assembler(name):
    mesh = R.fixture(name)
    V = space(name, "Lagrange", mesh_order(name))
    asm = R.form_class([R.sfield("u", "v")], forward=sa_scalar, forward_vector=sa_scalar_vector).from_spaces(
        {"u": V}, quadrature_order=4)
    ea = EAScalar.from_mesh(mesh, quadrature_order=4)
    na = NAScalar.from_mesh(mesh, quadrature_order=4)
    d = lagrange_data(mesh, asm.n_quadrature, seed=11)
    assert asm.n_quadrature == next(iter(ea.transformation.values())).n_quadrature
    K = asm(scalar_data={"kappa": KAPPA}, element_data={"eps": d["eps"]}, quadrature_data={"J": d["J"]},
            point_data={"rho": d["rho"], "beta": d["beta"]})
    K_ref = ea(point_data={"rho": d["rho"], "beta": d["beta"]}, element_data={"eps": d["eps"]},
               quadrature_data={"J": d["J"]})
    A_ref = R.dense(K_ref)
    assert R.asymmetry(A_ref) > ASYM, "control: the form must be non-symmetric"
    assert tuple(K.shape) == (V.n_dofs, V.n_dofs) == (mesh.n_points, mesh.n_points)
    assert K.values.dtype == DT
    close(R.dense(K), A_ref, what="SpaceAssembler vs ElementAssembler", **TIGHT)
    b = asm.assemble_vector(scalar_data={"kappa": KAPPA}, quadrature_data={"J": d["J"]},
                            point_data={"rho": d["rho"]})
    b_ref = na(point_data={"rho": d["rho"]}, quadrature_data={"J": d["J"]})
    assert b.dtype == DT and tuple(b.shape) == (V.n_dofs,)
    close(b, b_ref, what="assemble_vector vs NodeAssembler", **TIGHT)


def mea_scalar(self, u, v, gradu, gradv, x, rho, gradrho, eps, kappa):
    return (kappa * (gradu @ gradv) + (gradrho @ gradu) * v + eps * u * v + x[1] * u * gradv[0]
            + 0.5 * x[0] * u * v)


def mea_scalar_vector(self, v, gradv, x, rho, gradrho, kappa):
    return kappa * (gradrho @ gradv) + x[0] * v + rho * v


# catches (test 1): Lagrange of another degree than the mesh order (lagrange_dofmap numbering,
# corner numbering of P1 on a curved P2 mesh) that differs from MixedElementAssembler's matrix or
# vector -- wrong numbering, geometry or point-data basis of the wrong order, transposes
@pytest.mark.parametrize("name, degree", [("tri", 2), ("tri", 3), ("tri6c", 1), ("tri6c", 3), ("tet", 2),
                                          ("tet10c", 1)])
def test_lagrange_of_another_degree_equals_the_mixed_assembler(name, degree):
    mesh = R.fixture(name)
    V = space(name, "Lagrange", degree)
    order = 2 * degree + 1
    asm = R.form_class([R.sfield("u", "v")], forward=mea_scalar, forward_vector=mea_scalar_vector).from_spaces(
        {"u": V}, quadrature_order=order)
    mea_cls = type("MEAScalar", (MixedElementAssembler,), {"fields": [Field(trial="u", test="v", order=degree)],
                                                           "forward": mea_scalar, "forward_vector": mea_scalar_vector})
    mea = mea_cls.from_mesh(mesh, quadrature_order=order)
    d = lagrange_data(mesh, asm.n_quadrature, seed=12)
    K = asm(scalar_data={"kappa": 1.25}, element_data={"eps": d["eps"]}, point_data={"rho": d["rho"]})
    K_ref = mea(scalar_data={"kappa": 1.25}, element_data={"eps": d["eps"]}, point_data={"rho": d["rho"]})
    A_ref = R.dense(K_ref)
    assert R.asymmetry(A_ref) > ASYM
    assert mea.n_dofs == V.n_dofs
    close(R.dense(K), A_ref, what="SpaceAssembler vs MixedElementAssembler", **TIGHT)
    b = asm.assemble_vector(scalar_data={"kappa": 1.25}, point_data={"rho": d["rho"]})
    b_ref = mea.assemble_vector(scalar_data={"kappa": 1.25}, point_data={"rho": d["rho"]})
    close(b, b_ref, what="assemble_vector vs MixedElementAssembler", **TIGHT)


def g_linear(x):
    c = torch.tensor([0.3, -0.2, 0.1][:x.shape[-1]], dtype=x.dtype)
    return 1.0 + x @ c


def qd_form(self, u, v, gradu, gradv, J):
    return J * (u * v + gradu @ gradv) + J * gradu[0] * v


def qd_vector(self, v, gradv, J):
    return J * v + J * gradv[-1]


# catches (test 1): quadrature_data not at the points asm.x, or the quadrature not exact for its
# order (another rule than Element.get_quadrature(quadrature_order), a missing JxW): against my own
# collapsed rule, exact for these polynomial integrands on straight cells (MixedElementAssembler
# has no quadrature_data)
@pytest.mark.parametrize("name, degree", [("tri", 1), ("tri", 2), ("tri", 3), ("tet", 1), ("tet", 2)])
def test_quadrature_data_against_my_own_quadrature(name, degree):
    mesh = R.fixture(name)
    D = dim(name)
    V = space(name, "Lagrange", degree)
    order = 2 * degree + 1
    asm = R.form_class([R.sfield("u", "v")], forward=qd_form, forward_vector=qd_vector).from_spaces(
        {"u": V}, quadrature_order=order)
    J = g_linear(asm.x)
    K = asm(quadrature_data={"J": J})
    t = R.tables(mesh, "Lagrange", degree, R.own_rule_for(D, order))
    g = g_linear(t["x"])
    phi, dphi, w = t["value"], t["der"], t["JxW"] * g
    local = (torch.einsum("eq,eqi,eqj->eij", w, phi, phi) + torch.einsum("eq,eqid,eqjd->eij", w, dphi, dphi)
             + torch.einsum("eq,eqi,eqj->eij", w, phi, dphi[..., 0]))            # i test, j trial
    A_ref = R.place(local, V.cell_dofs, V.cell_dofs, (V.n_dofs, V.n_dofs))
    assert R.asymmetry(A_ref) > ASYM
    close(R.dense(K), A_ref, what="quadrature_data form vs my exact quadrature", **TIGHT)
    b_ref = R.place_vector(torch.einsum("eq,eqi->ei", w, phi) + torch.einsum("eq,eqi->ei", w, dphi[..., -1]),
                           V.cell_dofs, V.n_dofs)
    close(asm.assemble_vector(quadrature_data={"J": J}), b_ref, what="vector", **TIGHT)


# catches (2.1): asm.x / asm.JxW / n_quadrature that are not the points and weights of
# Element.get_quadrature(quadrature_order) mapped by the mesh geometry (straight chords on curved
# cells, the evaluator of another order), a wrong default quadrature order -- max(1, 2 * max degree)
# over the spaces, raised to the lowest order whose rule has only positive weights: DG of degree 0
# alone gives 1, not 0, and Lagrange 2 on tetrahedra 5, not 4 (a negative weight) -- and dtype /
# device attributes
@pytest.mark.parametrize("name, families, expected", [
    ("tri", [("DG", 0)], 1), ("tet", [("DG", 0)], 1), ("tri6c", [("DG", 1)], 2), ("tri", [("DG", 2)], 4),
    ("tet10c", [("N1curl", 1)], 2), ("tri6c", [("RT", 1), ("DG", 0)], 2), ("tet", [("DG", 0), ("RT", 1)], 2),
    ("tri6c", [("Lagrange", 1), ("Lagrange", 2)], 4), ("tri", [("DG", 0), ("Lagrange", 3)], 6),
    ("tet10c", [("Lagrange", 2), ("N1curl", 1)], 5)])
def test_default_quadrature_order_and_geometry_attributes(name, families, expected):
    mesh = R.fixture(name)
    D = dim(name)
    names = ["a", "b"][:len(families)]
    spaces = {n: space(name, f, k) for n, (f, k) in zip(names, families)}
    fields = [R.sfield(n, n + "t") for n in names]

    def fwd(self, a, at):
        return a * at if a.dim() == 0 else (a * at).sum()
    asm = R.form_class(fields, forward=fwd).from_spaces(spaces)
    assert asm.quadrature_order == expected
    xi, w = R.library_rule(D, expected)
    assert asm.n_quadrature == xi.shape[0]
    geom = R.Geometry(mesh)
    x, J = geom.map(xi)
    assert tuple(asm.x.shape) == (mesh.entities.n_cell, xi.shape[0], D)
    close(asm.x, x, what="asm.x")
    close(asm.JxW, w * torch.linalg.det(J).abs(), what="asm.JxW")
    assert asm.dtype == DT and asm.device.type == "cpu"
    if families == [("DG", 0)]:
        M = R.dense(asm())
        close(M, torch.diag(R.cell_volumes(mesh)), what="DG0 mass = cell volumes")


# ======================================================================================
# test 2: vector Lagrange (components = D) against ElementAssembler's block matrix
# ======================================================================================
def elasticity_tensor(D, seed):
    return torch.randn(D, D, D, D, generator=torch.Generator().manual_seed(seed), dtype=DT)


def sa_elasticity(self, gradu, gradv, u, v, x, lam, mu, C):
    # trial u: [D] and [D, D] (component, direction); an asymmetric contraction of the gradients
    return (lam * torch.diagonal(gradu).sum() * torch.diagonal(gradv).sum()
            + mu * ((gradu + gradu.T) * gradv).sum()
            + (C * gradv[:, :, None, None] * gradu[None, None, :, :]).sum() + x[0] * (u * v).sum())


class EAElasticity(ElementAssembler):
    """The same form, block-valued: forward returns [a, b] = (test component, trial component) for
    the test node u (rows) and the trial node v (columns)."""

    def __post_init__(self, C=None, lam=0.0, mu=0.0):
        self.C, self.lam, self.mu = C, lam, mu

    def forward(self, gradu, gradv, u, v, x):
        D = gradu.shape[0]
        eye = torch.eye(D, dtype=gradu.dtype)
        return (self.lam * gradu[:, None] * gradv[None, :]
                + self.mu * (eye * (gradu @ gradv) + gradv[:, None] * gradu[None, :])
                + torch.einsum("akbl,k,l->ab", self.C, gradu, gradv) + x[0] * u * v * eye)


def sa_elasticity_vector(self, v, gradv, x, G):
    return (torch.sin(x) * v).sum() + (G * gradv).sum()


class NAElasticity(NodeAssembler):
    def __post_init__(self, G=None):
        self.G = G

    def forward(self, v, gradv, x):
        return torch.sin(x) * v + self.G @ gradv


# catches (test 2, constraint 3): components = D numbered component-major instead of node-major
# (dof = node * D + c), the transposed matrix or transposed component blocks (the elasticity-like
# tensor C has no major symmetry), the component axes of u [c] and gradu [c, D] swapped, a wrong
# identity in the one-hot extraction; assemble_vector of a vector field against NodeAssembler
@pytest.mark.parametrize("name", ["tri", "tri6c", "tet", "tet10c"])
def test_vector_lagrange_equals_the_element_assembler_block_matrix(name):
    mesh = R.fixture(name)
    D = dim(name)
    V = space(name, "Lagrange", mesh_order(name))
    C = elasticity_tensor(D, seed=21)
    G = torch.randn(D, D, generator=torch.Generator().manual_seed(22), dtype=DT)
    asm = R.form_class([R.sfield("u", "v", components=D)], forward=sa_elasticity,
                       forward_vector=sa_elasticity_vector).from_spaces({"u": V}, quadrature_order=4)
    ea = EAElasticity.from_mesh(mesh, quadrature_order=4, C=C, lam=0.8, mu=1.3)
    K = asm(scalar_data={"lam": 0.8, "mu": 1.3, "C": C})
    A_ref = R.dense(ea())
    assert R.asymmetry(A_ref) > ASYM
    assert tuple(K.shape) == (D * V.n_dofs, D * V.n_dofs)
    close(R.dense(K), A_ref, what="vector Lagrange vs the block matrix", **TIGHT)
    b = asm.assemble_vector(scalar_data={"G": G})
    b_ref = NAElasticity.from_mesh(mesh, quadrature_order=4, G=G)()
    close(b, b_ref, what="vector assemble_vector vs NodeAssembler", **TIGHT)
    lay = asm.layout
    nodes = torch.tensor([0, 3, V.n_dofs - 1])
    for c in range(D):
        assert lay.dof_index("u", int(nodes[1]), component=c) == int(nodes[1]) * D + c
        assert torch.equal(lay.dof_index("u", nodes, component=c).cpu(), nodes * D + c)
    u = torch.randn(V.n_dofs, D, generator=torch.Generator().manual_seed(23), dtype=DT)
    flat = lay.cat({"u": u})
    close(flat, u.reshape(-1), what="cat: node-major")
    close(lay.split(flat)["u"], u, what="split: [n, D]")


# ======================================================================================
# test 3: Taylor-Hood against MixedElementAssembler, block by block through the two layouts
# ======================================================================================
def sa_stokes(self, gradu, gradv, p, q, nu):
    return nu * (gradu * gradv).sum() - p * torch.diagonal(gradv).sum() - q * torch.diagonal(gradu).sum()


def sa_oseen(self, gradu, gradv, u, v, p, q, gradp, beta, nu):
    return (nu * (gradu * gradv).sum() - p * torch.diagonal(gradv).sum() - q * torch.diagonal(gradu).sum()
            + ((gradu @ beta) * v).sum() + 0.3 * (gradp * v).sum() + 0.2 * p * q + 0.1 * (u * v).sum())


def th_vector(self, v, q, x):
    return (torch.sin(x) * v).sum() + x[0] * x[-1] * q


def mea_oseen(self, gradu, gradv, u, v, p, q, gradp, nu):
    beta = self.beta
    return (nu * (gradu * gradv).sum() - p * torch.diagonal(gradv).sum() - q * torch.diagonal(gradu).sum()
            + ((gradu @ beta) * v).sum() + 0.3 * (gradp * v).sum() + 0.2 * p * q + 0.1 * (u * v).sum())


def _mea_post_init(self, beta=None):
    self.beta = beta


def blocks(A, offsets, sizes):
    return {(t, a): A[offsets[t]:offsets[t] + sizes[t], offsets[a]:offsets[a] + sizes[a]]
            for t in sizes for a in sizes}


def p1_pairs(cell_dofs):
    """Unique (row, col) pairs of a cell DOF table with itself."""
    cd = torch.as_tensor(cell_dofs).cpu()
    nb = cd.shape[1]
    r = cd[:, :, None].expand(-1, nb, nb).reshape(-1)
    c = cd[:, None, :].expand(-1, nb, nb).reshape(-1)
    return set(zip(r.tolist(), c.tolist()))


# catches (test 3): Taylor-Hood blocks that differ from MixedElementAssembler's, wrong block offsets
# when the field order differs from the order of the arguments or of the ``spaces`` mapping,
# values of executed pairs concatenated in signature order, component-major velocity, a transposed
# off-diagonal block (B vs B^T: the Oseen form is non-symmetric), the executed (q, p) block of the
# Stokes form not stored because its values are zero, assemble_vector segments misplaced
@pytest.mark.parametrize("name", ["tri", "tri6c", "tet", "tet10c"])
@pytest.mark.parametrize("field_order", ["up", "pu"])
def test_taylor_hood_equals_the_mixed_assembler(name, field_order):
    mesh = R.fixture(name)
    D = dim(name)
    V2, V1 = space(name, "Lagrange", 2), space(name, "Lagrange", 1)
    decl = {"u": R.sfield("u", "v", components=D), "p": R.sfield("p", "q")}
    order = list(field_order)
    spaces = {"p": V1, "u": V2} if field_order == "up" else {"u": V2, "p": V1}     # mapping order differs
    beta = torch.tensor([0.4, -0.7, 0.25][:D], dtype=DT)
    mea_cls = type("MEATaylorHood", (MixedElementAssembler,), {
        "fields": [Field(trial="u", test="v", order=2, components=D), Field(trial="p", test="q", order=1)],
        "forward": mea_oseen, "forward_vector": th_vector, "__post_init__": _mea_post_init})
    mea = mea_cls.from_mesh(mesh, quadrature_order=4, beta=beta)
    sizes = {"u": V2.n_dofs * D, "p": V1.n_dofs}
    lay_m = mea.layout
    off_m = lay_m.offsets
    assert {k: lay_m.n_nodes(k) * (D if k == "u" else 1) for k in "up"} == sizes
    for form_sa, form_name in ((sa_oseen, "oseen"), (sa_stokes, "stokes")):
        cls = R.form_class([decl[k] for k in order], forward=form_sa, forward_vector=th_vector)
        asm = cls.from_spaces(spaces, quadrature_order=4)
        lay = asm.layout
        assert lay.names == order
        assert lay.offsets == R.field_offsets(order, sizes)
        assert {k: lay.n_field_dofs(k) for k in "up"} == sizes and lay.n_dofs == sum(sizes.values())
        data = {"nu": 0.75, "beta": beta} if form_name == "oseen" else {"nu": 0.75}
        K = asm(scalar_data=data)
        if form_name == "oseen":
            ref = R.dense(mea(scalar_data={"nu": 0.75}))
        else:
            ref = R.dense(mea(func=lambda gradu, gradv, p, q: sa_stokes(None, gradu, gradv, p, q, 0.75)))
        A = R.dense(K)
        got, expected = blocks(A, lay.offsets, sizes), blocks(ref, off_m, sizes)
        for key in expected:
            close(got[key], expected[key], what="%s block %s, fields %s" % (form_name, key, field_order), **TIGHT)
        if form_name == "oseen":
            assert R.asymmetry(ref) > ASYM
        else:
            # the (q, p) pair is executed (p and q are arguments): stored, with zero values
            o = lay.offsets["p"]
            stored = {(r - o, c - o) for r, c in coo_pairs(K) if r >= o and c >= o
                      and r < o + sizes["p"] and c < o + sizes["p"]}
            assert stored == p1_pairs(V1.cell_dofs), "the executed (q, p) block must be stored, zeros included"
            assert float(got["p", "p"].abs().max()) == 0.0
        b = asm.assemble_vector(func=lambda v, q, x: th_vector(None, v, q, x))
        b_ref = mea.assemble_vector()
        for k in "up":
            close(b[lay.offsets[k]:lay.offsets[k] + sizes[k]], b_ref[off_m[k]:off_m[k] + sizes[k]],
                  what="vector segment %s" % k, **TIGHT)
        split = lay.split(b)
        assert tuple(split["u"].shape) == (V2.n_dofs, D) and tuple(split["p"].shape) == (V1.n_dofs,)


# ======================================================================================
# the N1curl / RT / DG forms of the mechanics tests and their references
# ======================================================================================
def n1_form(self, curlE, curlF, E, F, x, mu, A, eps, J, rho, gradrho):
    return (mu * (curlE * curlF).sum() + ((A @ E) * F).sum() + eps * (E * F).sum() + J * (E * F).sum()
            + rho * (E * F).sum() + (gradrho @ E) * (x @ F))


def n1_vector(self, F, x, Jv, eps):
    return (Jv * F).sum() + eps * (x * F).sum()


def n1_data(mesh, Q, seed, cplx=False):
    gen = torch.Generator().manual_seed(seed)
    E, D = mesh.entities.n_cell, mesh.entities.dim
    return dict(mu=1.0 + 0.5j if cplx else 1.5, A=randn(gen, D, D, cplx=cplx), eps=randn(gen, E, cplx=cplx),
                J=randn(gen, E, Q, cplx=cplx), rho=randn(gen, mesh.n_points, cplx=cplx),
                Jv=randn(gen, E, Q, D, cplx=cplx))


def n1_call(asm, d, **kw):
    return asm(scalar_data={"mu": d["mu"], "A": d["A"]}, element_data={"eps": d["eps"]},
               quadrature_data={"J": d["J"]}, point_data={"rho": d["rho"]}, **kw)


def n1_vector_call(asm, d, **kw):
    return asm.assemble_vector(quadrature_data={"Jv": d["Jv"]}, element_data={"eps": d["eps"]}, **kw)


def ref_n1(mesh, V, order, d, points=None):
    """My reference of n1_form and n1_vector at the library's points (curved cells too)."""
    D = mesh.entities.dim
    rule = R.library_rule(D, order)
    t = R.tables(mesh, "N1curl", 1, rule, points=points)
    rho, grho = R.point_data_tables(mesh, d["rho"], rule, points=points)
    P, C, x, w = t["value"], t["der"], t["x"], t["JxW"]
    dt = torch.complex128 if any(torch.is_tensor(v) and v.is_complex() for v in d.values()) \
        or isinstance(d["mu"], complex) else DT
    P, C, x, w, rho, grho = (a.to(dt) for a in (P, C, x, w, rho, grho))
    curl = torch.einsum("eqi,eqj->eqij", C, C) if D == 2 else torch.einsum("eqid,eqjd->eqij", C, C)
    mass = torch.einsum("eqid,eqjd->eqij", P, P)
    coef = d["eps"].to(dt)[:, None] + d["J"].to(dt) + rho                       # [E, Q]
    local = (d["mu"] * curl + torch.einsum("eqia,ab,eqjb->eqij", P, d["A"].to(dt), P) + coef[..., None, None] * mass
             + torch.einsum("eqd,eqjd,eqk,eqik->eqij", grho, P, x, P))
    A = R.place(torch.einsum("eq,eqij->eij", w, local), V.cell_dofs, V.cell_dofs, (V.n_dofs, V.n_dofs))
    bl = torch.einsum("eq,eqd,eqid->ei", w, d["Jv"].to(dt), P) + torch.einsum("eq,e,eqd,eqid->ei", w, d["eps"].to(dt),
                                                                              x, P)
    return A, R.place_vector(bl, V.cell_dofs, V.n_dofs)


def rt_form(self, u, v, divu, divv, p, q, A, eps):
    return ((A @ u) * v).sum() - p * divv + divu * q + eps * p * q


def ref_rt(mesh, VU, VP, dg_degree, order, A, eps):
    """Blocks of rt_form with my tables: {(test, trial): dense}."""
    D = mesh.entities.dim
    rule = R.library_rule(D, order)
    tu = R.tables(mesh, "RT", 1, rule)
    tp = R.tables(mesh, "DG", dg_degree, rule)
    w, U, divU, Pq = tu["JxW"], tu["value"], tu["der"], tp["value"]
    nu, npp = VU.n_dofs, VP.n_dofs
    return {("u", "u"): R.place(torch.einsum("eq,eqia,ab,eqjb->eij", w, U, A, U), VU.cell_dofs, VU.cell_dofs, (nu, nu)),
            ("u", "p"): R.place(-torch.einsum("eq,eqi,eqj->eij", w, divU, Pq), VU.cell_dofs, VP.cell_dofs, (nu, npp)),
            ("p", "u"): R.place(torch.einsum("eq,eqi,eqj->eij", w, Pq, divU), VP.cell_dofs, VU.cell_dofs, (npp, nu)),
            ("p", "p"): R.place(torch.einsum("eq,e,eqi,eqj->eij", w, eps, Pq, Pq), VP.cell_dofs, VP.cell_dofs,
                                (npp, npp))}


# catches (test 21 and the new families): an N1curl matrix or vector that differs from my reference
# (Whitney forms in the sorted frame, covariant Piola map with the signed determinant, the 2-D
# scalar curl), straight and curved, in any channel; the transposed matrix (A is not symmetric and
# the (gradrho . E)(x . F) term is not either)
@pytest.mark.parametrize("name", ["tri", "tri6c", "tet", "tet10c", "gen-tet"])
def test_n1curl_form_against_my_reference(name):
    mesh = R.fixture(name)
    V = space(name, "N1curl", 1)
    asm = R.form_class([R.sfield("E", "F")], forward=n1_form, forward_vector=n1_vector).from_spaces({"E": V})
    assert asm.quadrature_order == 2
    d = n1_data(mesh, asm.n_quadrature, seed=31)
    A_ref, b_ref = ref_n1(mesh, V, 2, d)
    assert R.asymmetry(A_ref) > ASYM
    close(R.dense(n1_call(asm, d)), A_ref, what="N1curl form", **TIGHT)
    close(n1_vector_call(asm, d), b_ref, what="N1curl vector", **TIGHT)


# catches (test 21 and the new families): RT x DG blocks that differ from my reference (contravariant
# Piola map, (-1)^k RT basis, DG numbering), a transposed off-diagonal block ((v, p) carries
# -p div v, (q, u) carries +div u q), wrong offsets with the fields declared as [p, u]
@pytest.mark.parametrize("name, dg", [("tri", 0), ("tri6c", 0), ("tet", 0), ("tet10c", 1)])
@pytest.mark.parametrize("field_order", ["up", "pu"])
def test_rt_dg_form_against_my_reference(name, dg, field_order):
    mesh = R.fixture(name)
    D = dim(name)
    VU, VP = space(name, "RT", 1), space(name, "DG", dg)
    decl = {"u": R.sfield("u", "v"), "p": R.sfield("p", "q")}
    order = list(field_order)
    asm = R.form_class([decl[k] for k in order], forward=rt_form).from_spaces({"u": VU, "p": VP})
    assert asm.quadrature_order == 2
    gen = torch.Generator().manual_seed(32)
    A = torch.randn(D, D, generator=gen, dtype=DT)
    eps = torch.rand(mesh.entities.n_cell, generator=gen, dtype=DT) + 0.5
    K = asm(scalar_data={"A": A}, element_data={"eps": eps})
    sizes = {"u": VU.n_dofs, "p": VP.n_dofs}
    ref = R.block_matrix(order, sizes, ref_rt(mesh, VU, VP, dg, 2, A, eps))
    assert R.asymmetry(ref) > ASYM
    assert asm.layout.offsets == R.field_offsets(order, sizes)
    close(R.dense(K), ref, what="RT x DG%d, fields %s" % (dg, field_order), **TIGHT)


# ======================================================================================
# test 8: complex coefficients and right-hand sides
# ======================================================================================
def maxwell(self, curlE, curlF, E, F, mu, k2, A):
    return mu * (curlE * curlF).sum() - k2 * (E * F).sum() + ((A @ E) * F).sum()


def maxwell_vector(self, F, J):
    return (J * F).sum()


# catches (test 8): the imaginary part of complex data dropped (cast to the real dtype), a complex
# matrix that is not the combination of two real assemblies, a Python complex scalar truncated to
# complex64 (k2 = 1/3 + i/7 is not representable), a complex right-hand side through
# assemble_vector that loses its imaginary part; the result dtype not what the integrand returns
@pytest.mark.parametrize("name", ["tri", "tri6c", "tet10c"])
def test_complex_coefficients(name):
    mesh = R.fixture(name)
    D = dim(name)
    V = space(name, "N1curl", 1)
    asm = R.form_class([R.sfield("E", "F")], forward=maxwell, forward_vector=maxwell_vector).from_spaces({"E": V})
    A = torch.randn(D, D, generator=torch.Generator().manual_seed(41), dtype=DT)
    a, b = 2.5, -1.75
    K_c = R.dense(asm(scalar_data={"mu": 1.0, "k2": complex(a, b), "A": A}))
    K_a = R.dense(asm(scalar_data={"mu": 1.0, "k2": a, "A": A}))
    K_0 = R.dense(asm(scalar_data={"mu": 1.0, "k2": 0.0, "A": A}))
    assert K_c.dtype == torch.complex128 and K_a.dtype == DT
    M = (K_0 - K_a) / a
    close(K_c, K_a - 1j * b * M, what="complex k2 = real assembly + i b M", **TIGHT)
    assert float(K_c.imag.abs().max()) > 0.01 * float(K_c.abs().max()), "control: a visible imaginary part"
    # the mass and the rest against my reference
    t = R.tables(mesh, "N1curl", 1, R.library_rule(D, 2))
    w, P = t["JxW"], t["value"]
    M_ref = R.place(torch.einsum("eq,eqid,eqjd->eij", w, P, P), V.cell_dofs, V.cell_dofs, (V.n_dofs, V.n_dofs))
    close(M, M_ref, what="N1curl mass", **TIGHT)
    k2 = 1 / 3 + 1j / 7
    K_p = R.dense(asm(scalar_data={"mu": 1.0, "k2": k2, "A": A}))
    close(K_p, K_0 - k2 * M_ref, rtol=1e-14, atol=1e-14, what="Python complex scalar in double precision")
    Q = asm.n_quadrature
    gen = torch.Generator().manual_seed(42)
    Jr, Ji = torch.randn(mesh.entities.n_cell, Q, D, generator=gen, dtype=DT), \
        torch.randn(mesh.entities.n_cell, Q, D, generator=gen, dtype=DT)
    b_c = asm.assemble_vector(quadrature_data={"J": torch.complex(Jr, Ji)})
    assert b_c.dtype == torch.complex128
    b_r = asm.assemble_vector(quadrature_data={"J": Jr})
    b_i = asm.assemble_vector(quadrature_data={"J": Ji})
    close(b_c, b_r + 1j * b_i, what="complex right-hand side", **TIGHT)
    b_ref = R.place_vector(torch.einsum("eq,eqd,eqid->ei", w.to(torch.complex128), torch.complex(Jr, Ji),
                                        P.to(torch.complex128)), V.cell_dofs, V.n_dofs)
    close(b_c, b_ref, what="complex right-hand side vs my reference", **TIGHT)


# ======================================================================================
# test 9: layout identity
# ======================================================================================
def mixed_n1_p1(self, curlE, curlF, E, F, gradphi, gradpsi, phi, psi, k2):
    return (curlE * curlF).sum() - k2 * (E * F).sum() + (gradphi * F).sum() + (E * gradpsi).sum() + 0.5 * phi * psi


# catches (test 9): row and column tensors rebuilt per call (a Condenser built on the first matrix
# then rejects the second), different index tensors for complex data, for another batch_size, for
# assemble calls interleaved with vectors, or after a cast or move to the device the assembler is
# already on (section 3: they are kept)
@pytest.mark.parametrize("name", ["tri", "tet10c"])
def test_layout_signature_is_stable(name):
    VE, VP = space(name, "N1curl", 1), space(name, "Lagrange", 1)
    asm = R.form_class([R.sfield("E", "F"), R.sfield("phi", "psi")], forward=mixed_n1_p1).from_spaces(
        {"E": VE, "phi": VP})
    E = R.fixture(name).entities.n_cell
    K1 = asm(scalar_data={"k2": 1.0})
    sig = K1.layout_signature
    b = torch.zeros(asm.layout.n_dofs, dtype=DT)
    mask = asm.layout.boundary_mask("E") | asm.layout.boundary_mask("phi")
    cond = Condenser(mask, torch.zeros(asm.layout.n_dofs, dtype=DT))
    cond(K1, b)
    for kwargs in ({}, {"batch_size": 5}, {"batch_size": E - 1}, {"batch_size": 1}):
        K = asm(scalar_data={"k2": 2.0}, **kwargs)
        assert K.layout_signature == sig, "repeated call %s: new index tensors" % kwargs
        cond(K, b)                                    # accepted (AssertionError otherwise)
    K_c = asm(scalar_data={"k2": 1.0 + 2.0j})
    assert K_c.values.dtype == torch.complex128
    assert K_c.layout_signature == sig, "complex data: new index tensors"
    asm.assemble_vector(func=lambda F, psi: F.sum() + psi)
    asm.double()
    asm.to("cpu")
    asm.to(DT)
    K = asm(scalar_data={"k2": 1.0})
    assert K.layout_signature == sig, "a no-op cast or move rebuilt the index tensors"
    cond(K, b)


# ======================================================================================
# test 10: chunked and unchunked assemblies agree
# ======================================================================================
def chunk_form(self, curlE, curlF, E, F, x, mu, A, eps, J, rho, gradrho, w, divw):
    return n1_form(self, curlE, curlF, E, F, x, mu, A, eps, J, rho, gradrho) + (w * E).sum() * (w * F).sum() \
        + divw * (E * F).sum()


# catches (test 10): the last, smaller chunk dropped, element_data / quadrature_data / point_data /
# field_data not sliced with the chunk, values scattered with the edge ids of another chunk, a chunk
# loop that evaluates the probe or the data of the first chunk only -- for every batch_size, also
# sizes that do not divide the number of cells and sizes beyond it
@pytest.mark.parametrize("name", ["tri", "tet10c"])
def test_chunked_and_unchunked_agree(name):
    mesh = R.fixture(name)
    E = mesh.entities.n_cell
    V, W = space(name, "N1curl", 1), space(name, "RT", 1)
    asm = R.form_class([R.sfield("E", "F")], forward=chunk_form, forward_vector=n1_vector).from_spaces({"E": V})
    d = n1_data(mesh, asm.n_quadrature, seed=51)
    w = torch.randn(W.n_dofs, generator=torch.Generator().manual_seed(52), dtype=DT)
    ref = R.dense(n1_call(asm, d, field_data={"w": (W, w)}))
    ref_b = n1_vector_call(asm, d)
    for bs in (1, 5, 7, E // 2 + 1, E - 1, E, E + 3, 10 * E):
        close(R.dense(n1_call(asm, d, field_data={"w": (W, w)}, batch_size=bs)), ref,
              what="batch_size %d of %d cells" % (bs, E), **TIGHT)
        close(n1_vector_call(asm, d, batch_size=bs), ref_b, what="vector, batch_size %d" % bs, **TIGHT)


# ======================================================================================
# test 11 / 19: field_data
# ======================================================================================
def conv_form(self, gradu, v, u, w):
    return (w @ gradu) * v + 0.3 * u * v


def conv_form_q(self, gradu, v, u, wq):
    return (wq @ gradu) * v + 0.3 * u * v


# catches (test 11): field_data on another space (N1curl, RT, vector DG through components is test
# 19) that is not the same form written with quadrature_data from ev.value: the wrong evaluator
# (another quadrature order, the declared field's basis), values not sliced per cell, a transposed
# matrix (convection is non-symmetric); and my own reference of the field
@pytest.mark.parametrize("name, wfam", [("tri", "N1curl"), ("tri6c", "RT"), ("tet", "RT"), ("tet10c", "N1curl")])
def test_field_data_on_another_space_equals_quadrature_data(name, wfam):
    mesh = R.fixture(name)
    D = dim(name)
    V, W = space(name, "Lagrange", 2), space(name, wfam, 1)
    asm = R.form_class([R.sfield("u", "v")], forward=conv_form).from_spaces({"u": V})
    w = torch.randn(W.n_dofs, generator=torch.Generator().manual_seed(61), dtype=DT)
    K = R.dense(asm(field_data={"w": (W, w)}))
    ev = W.evaluator(quadrature_order=asm.quadrature_order)
    K_q = R.dense(asm(func=lambda gradu, v, u, wq: conv_form_q(None, gradu, v, u, wq),
                      quadrature_data={"wq": ev.value(w)}))
    assert R.asymmetry(K_q) > ASYM
    close(K, K_q, what="field_data vs quadrature_data from ev.value", **TIGHT)
    rule = R.library_rule(D, asm.quadrature_order)
    wq = R.field_tables(R.tables(mesh, wfam, 1, rule)["value"], w, W.cell_dofs)
    t = R.tables(mesh, "Lagrange", 2, rule)
    local = torch.einsum("eq,eqd,eqjd,eqi->eij", t["JxW"], wq, t["der"], t["value"]) \
        + 0.3 * torch.einsum("eq,eqi,eqj->eij", t["JxW"], t["value"], t["value"])
    close(K, R.place(local, V.cell_dofs, V.cell_dofs, (V.n_dofs, V.n_dofs)), what="vs my reference", **TIGHT)


def picard(self, gradu, v, w, p, q, nu):
    # Oseen convection (grad u) w . v with w the previous iterate, coupled to a pressure field
    return nu * ((gradu @ w) * v).sum() + q * torch.diagonal(gradu).sum() + p * (w * v).sum() + p * q


def picard_q(self, gradu, v, wq, p, q, nu):
    return nu * ((gradu @ wq) * v).sum() + q * torch.diagonal(gradu).sum() + p * (wq * v).sum() + p * q


# catches (test 11): field_data on a declared field given as (name, values) -- a Picard
# linearisation -- that differs from quadrature_data built from ev.value per component: the wrong
# field's basis, [c] read as [n] values, offsets of the field ignored; with a second field declared
# before the one the data lives on
@pytest.mark.parametrize("name", ["tri6c", "tet"])
def test_field_data_on_a_declared_field(name):
    mesh = R.fixture(name)
    D = dim(name)
    V2, V1 = space(name, "Lagrange", 2), space(name, "Lagrange", 1)
    fields = [R.sfield("p", "q"), R.sfield("u", "v", components=D)]
    asm = R.form_class(fields, forward=picard).from_spaces({"u": V2, "p": V1})
    w = torch.randn(V2.n_dofs, D, generator=torch.Generator().manual_seed(62), dtype=DT)
    K = R.dense(asm(scalar_data={"nu": 0.5}, field_data={"w": ("u", w)}))
    ev = V2.evaluator(quadrature_order=asm.quadrature_order)
    wq = torch.stack([ev.value(w[:, k]) for k in range(D)], -1)                    # [E, Q, D]
    K_q = R.dense(asm(func=lambda gradu, v, wq, p, q, nu: picard_q(None, gradu, v, wq, p, q, nu),
                      scalar_data={"nu": 0.5}, quadrature_data={"wq": wq}))
    assert R.asymmetry(K_q) > ASYM
    close(K, K_q, what="field_data on a declared field with components", **TIGHT)
    # a scalar declared field, values [n]
    s = torch.randn(V1.n_dofs, generator=torch.Generator().manual_seed(63), dtype=DT)
    K = R.dense(asm(func=lambda gradu, v, p, q, s: (gradu[0] * v).sum() * s + p * q * s,
                    field_data={"s": ("p", s)}))
    ev1 = V1.evaluator(quadrature_order=asm.quadrature_order)
    K_q = R.dense(asm(func=lambda gradu, v, p, q, sq: (gradu[0] * v).sum() * sq + p * q * sq,
                      quadrature_data={"sq": ev1.value(s)}))
    close(K, K_q, what="field_data on a scalar declared field", **TIGHT)


# catches (test 19): derivatives of field data that are not d + name with d the space's derivative
# (gradw of Lagrange, curlw of N1curl in 2-D and 3-D, divw of RT), or that are wrong: against
# quadrature_data from ev.grad / ev.curl / ev.div and my own reference
@pytest.mark.parametrize("name, wfam", [("tri6c", "Lagrange"), ("tri", "N1curl"), ("tet10c", "N1curl"),
                                        ("tri6c", "RT"), ("tet", "RT"), ("tet", "DG")])
def test_field_data_derivatives(name, wfam):
    mesh = R.fixture(name)
    D = dim(name)
    deg = 2 if wfam in ("Lagrange", "DG") else 1
    W = space(name, wfam, deg)
    V = space(name, "N1curl", 1)
    der = W.derivative
    dname = der + "w"
    w = torch.randn(W.n_dofs, generator=torch.Generator().manual_seed(64), dtype=DT)
    shape = tuple(W.derivative_shape)
    seen = []

    def coef(dw):
        if dw.dim() == 0:
            return dw * (1.0 + 0.1 * dw)
        return (dw * torch.arange(1, dw.shape[0] + 1, dtype=dw.dtype)).sum() + 0.2 * (dw @ dw)

    def body(E, F, w, dw):
        seen.append((tuple(w.shape), tuple(dw.shape)))
        return coef(dw) * (E * F).sum() + (E * F).sum() * (w.sum() if w.dim() else w)
    funcs = {"gradw": lambda E, F, w, gradw: body(E, F, w, gradw),       # parameters by name: one per derivative
             "curlw": lambda E, F, w, curlw: body(E, F, w, curlw),
             "divw": lambda E, F, w, divw: body(E, F, w, divw)}
    asm = R.form_class([R.sfield("E", "F")], forward=maxwell).from_spaces({"E": V})
    K = R.dense(asm(func=funcs[dname], field_data={"w": (W, w)}))
    assert seen and seen[-1] == (tuple(W.value_shape), shape), seen[-1]
    ev = W.evaluator(quadrature_order=asm.quadrature_order)
    wq, dq = ev.value(w), getattr(ev, der)(w)
    K_q = R.dense(asm(func=lambda E, F, wq, dq: body(E, F, wq, dq), quadrature_data={"wq": wq, "dq": dq}))
    close(K, K_q, what="field_data %s vs quadrature_data from ev.%s" % (dname, der), **TIGHT)
    rule = R.library_rule(D, asm.quadrature_order)
    tw = R.tables(mesh, wfam, deg, rule)
    close(R.field_tables(tw["der"], w, W.cell_dofs), dq, what="ev.%s vs my reference (control)" % der)


def comp_form(self, gradu, u, v, w, gradw, A):
    return ((gradu @ w) * v).sum() + (A * gradw).sum() * (u * v).sum()


def comp_form_q(self, gradu, u, v, wq, gwq, A):
    return ((gradu @ wq) * v).sum() + (A * gwq).sum() * (u * v).sum()


# catches (test 19): field_data on a field with components that does not reach forward as [c] and
# [c, D] (component, then spatial direction): [D, c] (indistinguishable in shape when c = D, hence
# the asymmetric contraction with A), [n * c] values misread, vector DG and Lagrange
@pytest.mark.parametrize("name, fam, deg", [("tri6c", "Lagrange", 2), ("tet", "Lagrange", 1), ("tri", "DG", 1)])
def test_field_data_with_components(name, fam, deg):
    mesh = R.fixture(name)
    D = dim(name)
    V = space(name, fam, deg)
    seen = []

    def fwd(self, gradu, u, v, w, gradw, A):
        seen.append((tuple(w.shape), tuple(gradw.shape)))
        return comp_form(self, gradu, u, v, w, gradw, A)
    asm = R.form_class([R.sfield("u", "v", components=D)], forward=fwd).from_spaces({"u": V})
    gen = torch.Generator().manual_seed(65)
    w = torch.randn(V.n_dofs, D, generator=gen, dtype=DT)
    A = torch.randn(D, D, generator=gen, dtype=DT)
    K = R.dense(asm(scalar_data={"A": A}, field_data={"w": ("u", w)}))
    assert seen[-1] == ((D,), (D, D))
    ev = V.evaluator(quadrature_order=asm.quadrature_order)
    wq = torch.stack([ev.value(w[:, k]) for k in range(D)], -1)                    # [E, Q, c]
    gwq = torch.stack([ev.grad(w[:, k]) for k in range(D)], -2)                    # [E, Q, c, D]
    K_q = R.dense(asm(func=lambda gradu, u, v, wq, gwq, A: comp_form_q(None, gradu, u, v, wq, gwq, A),
                      scalar_data={"A": A}, quadrature_data={"wq": wq, "gwq": gwq}))
    assert R.asymmetry(K_q) > ASYM
    close(K, K_q, what="field_data with components", **TIGHT)
    rule = R.library_rule(D, asm.quadrature_order)
    t = R.tables(mesh, fam, deg, rule)
    close(gwq, torch.stack([R.field_tables(t["der"], w[:, k], V.cell_dofs) for k in range(D)], -2),
          what="control: ev.grad per component vs my reference")


# ======================================================================================
# test 12: gradients against finite differences; points=
# ======================================================================================
def functional(K, weights):
    """sum of weights[row, col] * value over the stored entries (no dependence on the COO order)."""
    return (K.values * weights[K.row_indices, K.col_indices]).sum()


# catches (test 12): gradients with respect to every floating data argument (scalar tensor, element,
# quadrature, point data and its gradient, field_data on another space) and to the points that are
# lost or wrong -- against central finite differences in random directions; matrix and vector
def gradient_check(asm, W, base, batch_size, seed):
    """Autograd gradients of a matrix and a vector functional with respect to every data argument and
    the points, against central finite differences in two random directions each."""
    gen = torch.Generator().manual_seed(seed)
    N = asm.layout.n_dofs
    weights = torch.randn(N, N, generator=gen, dtype=DT)
    wvec = torch.randn(N, generator=gen, dtype=DT)

    def matrix(t):
        K = asm(points=t["points"], scalar_data={"mu": t["mu"], "A": t["A"]}, element_data={"eps": t["eps"]},
                quadrature_data={"J": t["J"]}, point_data={"rho": t["rho"]}, field_data={"w": (W, t["w"])},
                batch_size=batch_size)
        return functional(K, weights)

    def vector(t):
        b = asm.assemble_vector(points=t["points"], quadrature_data={"Jv": t["Jv"]}, element_data={"eps": t["eps"]},
                                batch_size=batch_size)
        return (b * wvec).sum()
    for run, keys in ((matrix, ["mu", "A", "eps", "J", "rho", "w", "points"]), (vector, ["Jv", "eps", "points"])):
        theta = {k: v.detach().clone().requires_grad_(k in keys) for k, v in base.items()}
        grads = torch.autograd.grad(run(theta), [theta[k] for k in keys], allow_unused=True)
        for key, g in zip(keys, grads):
            assert g is not None, "no gradient with respect to %s (%s, batch_size %s)" % (key, run.__name__, batch_size)
            for _ in range(2):
                direction = torch.randn(base[key].shape, generator=gen, dtype=DT)
                h = 1e-7 if key == "points" else 1e-5
                with torch.no_grad():
                    fd = (run(dict(base, **{key: base[key] + h * direction}))
                          - run(dict(base, **{key: base[key] - h * direction}))) / (2 * h)
                close((g * direction).sum(), fd, rtol=1e-5, atol=1e-7,
                      what="d/d%s of the %s functional, batch_size %s" % (key, run.__name__, batch_size))


def gradient_base(mesh, asm, W, seed):
    d0 = n1_data(mesh, asm.n_quadrature, seed=seed)
    gen = torch.Generator().manual_seed(seed + 1)
    return {"mu": torch.tensor(1.5, dtype=DT), "A": d0["A"], "eps": d0["eps"], "J": d0["J"], "rho": d0["rho"],
            "w": torch.randn(W.n_dofs, generator=gen, dtype=DT), "Jv": d0["Jv"],
            "points": mesh.points.detach().clone()}


# catches (test 12): gradients with respect to every floating data argument (scalar tensors,
# element, quadrature and point data, field_data on another space) and to the points that are lost
# or wrong -- against central finite differences in random directions; matrix and vector
@pytest.mark.parametrize("name", ["small-tri6c", "small-tet"])
def test_gradients_against_finite_differences(name):
    mesh = R.fresh(name)
    V, W = FS(mesh, "N1curl", 1), FS(mesh, "RT", 1)
    asm = R.form_class([R.sfield("E", "F")], forward=chunk_form, forward_vector=n1_vector).from_spaces({"E": V})
    gradient_check(asm, W, gradient_base(mesh, asm, W, seed=71), batch_size=-1, seed=72)


# catches (test 12, 2.3): points= that does not give the matrix (and vector) of the moved mesh, is not
# kept for later calls, or leaves asm.x / asm.JxW at the old geometry
@pytest.mark.parametrize("name", ["tri6c", "tet"])
def test_points_argument_gives_the_moved_mesh(name):
    mesh = R.fresh(name)
    D = dim(name)
    V = FS(mesh, "N1curl", 1)
    asm = R.form_class([R.sfield("E", "F")], forward=n1_form, forward_vector=n1_vector).from_spaces({"E": V})
    d = n1_data(mesh, asm.n_quadrature, seed=73)
    moved = mesh.points + 0.02 * torch.randn(mesh.points.shape, generator=torch.Generator().manual_seed(74), dtype=DT)
    A_ref, b_ref = ref_n1(mesh, V, 2, d, points=moved)
    close(R.dense(n1_call(asm, d, points=moved)), A_ref, what="points=", **TIGHT)
    close(R.dense(n1_call(asm, d)), A_ref, what="the moved points are kept", **TIGHT)
    close(n1_vector_call(asm, d), b_ref, what="vector after points=", **TIGHT)
    xi, w = R.library_rule(D, 2)
    x, J = R.Geometry(mesh, points=moved).map(xi)
    close(asm.x, x, what="asm.x after points=")
    close(asm.JxW, w * torch.linalg.det(J).abs(), what="asm.JxW after points=")


# ======================================================================================
# test 13: inhomogeneous essential data end to end
# ======================================================================================
def linear_curl_field(D, seed, cplx=False):
    """E(x) = a + B x with B skew (a + b x x in 3-D, a + b (-y, x) in 2-D): in lowest-order N1curl on
    straight cells, curl E = constant, curl curl E = 0."""
    gen = torch.Generator().manual_seed(seed)
    a = randn(gen, D, cplx=cplx)
    if D == 2:
        s = randn(gen, 1, cplx=cplx)[0]
        B = torch.stack([torch.stack([0 * s, -s]), torch.stack([s, 0 * s])])
    else:
        b = randn(gen, 3, cplx=cplx)
        z = 0 * b[0]
        B = torch.stack([torch.stack([z, -b[2], b[1]]), torch.stack([b[2], z, -b[0]]),
                         torch.stack([-b[1], b[0], z])])
    return a, B


def maxwell_source(self, F, x, a, B, k2, A):
    Ex = a + B @ x.to(B.dtype)
    return ((-k2 * Ex + A.to(Ex.dtype) @ Ex) * F).sum()


# catches (test 13): the end-to-end route of section 2.4 broken -- boundary_mask not the closure of
# the boundary facets (missing DOFs leave natural conditions, the solution then differs), cat
# misplacing the data, a matrix that the Condenser built on it rejects, a vector inconsistent with
# the matrix; real, and complex with a complex matrix (complex k2) and complex boundary data. The
# exact solution a + B x lies in the space (straight cells), so the discrete solution is its
# interpolant (my own circulations) to solver precision
@pytest.mark.parametrize("name", ["tri", "tet", "gen-tri", "gen-tet"])
@pytest.mark.parametrize("cplx", [False, True])
def test_essential_data_end_to_end_n1curl(name, cplx):
    mesh = R.fixture(name)
    D = dim(name)
    V = space(name, "N1curl", 1)
    asm = R.form_class([R.sfield("E", "F")], forward=maxwell, forward_vector=maxwell_source).from_spaces({"E": V})
    a, B = linear_curl_field(D, seed=81, cplx=cplx)
    A = torch.randn(D, D, generator=torch.Generator().manual_seed(82), dtype=DT)
    k2 = 2.0 + 0.5j if cplx else 2.0

    def exact(x):
        return a.to(torch.promote_types(x.dtype, a.dtype)) + x.to(B.dtype) @ B.T
    K = asm(scalar_data={"mu": 1.0, "k2": k2, "A": A})
    b = asm.assemble_vector(scalar_data={"a": a, "B": B, "k2": k2, "A": A})
    assert K.values.dtype == b.dtype == (torch.complex128 if cplx else DT)
    lay = asm.layout
    mask = lay.boundary_mask("E")
    g = lay.cat({"E": V.interpolate(exact)})
    cond = Condenser(mask, g)
    K_, b_ = cond(K, b)
    u = cond.recover(K_.solve(b_))
    r, wr = R.gauss_01(3)
    expected = R.circulations(mesh, exact, r, wr)
    close(u, expected, rtol=1e-9, atol=1e-9, what="recovered solution = interpolant of the exact field")
    assert torch.equal(mask.cpu(), V.boundary_dofs()), "boundary_mask of a single field"


def grad_div(self, u, v, divu, divv, A):
    return divu * divv + (u * v).sum() + ((A @ u) * v).sum()


def grad_div_source(self, v, x, a, c, A):
    ux = a + c * x
    return ((ux + A @ ux) * v).sum()


# catches (test 13): the same route for RT (normal-flux data on the boundary facets): grad-div +
# mass with u = a + c x in the space, f = u + A u (grad div u = 0)
@pytest.mark.parametrize("name", ["tri", "tet"])
def test_essential_data_end_to_end_rt(name):
    mesh = R.fixture(name)
    D = dim(name)
    V = space(name, "RT", 1)
    asm = R.form_class([R.sfield("u", "v")], forward=grad_div, forward_vector=grad_div_source).from_spaces({"u": V})
    gen = torch.Generator().manual_seed(83)
    a, c = torch.randn(D, generator=gen, dtype=DT), 0.7
    A = torch.randn(D, D, generator=gen, dtype=DT)

    def exact(x):
        return a.to(x.dtype) + c * x
    K = asm(scalar_data={"A": A})
    b = asm.assemble_vector(scalar_data={"a": a, "c": c, "A": A})
    lay = asm.layout
    cond = Condenser(lay.boundary_mask("u"), lay.cat({"u": V.interpolate(exact)}))
    K_, b_ = cond(K, b)
    u = cond.recover(K_.solve(b_))
    if D == 2:
        r, wr = R.gauss_01(3)
        r = r[:, None]
    else:
        r, wr = R.triangle_rule(3)
    close(u, R.fluxes(mesh, exact, r, wr), rtol=1e-9, atol=1e-9, what="RT: recovered = exact fluxes")


def vector_poisson(self, gradu, gradv, u, v, beta):
    return (gradu * gradv).sum() + ((gradu @ beta) * v).sum()


def vector_poisson_source(self, v, x, H, beta, c0):
    # u = c0 + H : (x x^T) componentwise quadratic; -lap u + (grad u) beta
    lap = torch.stack([2 * torch.diagonal(H[k]).sum() for k in range(H.shape[0])])
    grad = torch.stack([(H[k] + H[k].T) @ x for k in range(H.shape[0])])              # [c, D]
    return ((-lap + grad @ beta) * v).sum()


# catches (test 13): the route for a Lagrange field with components: boundary_mask of all
# components, cat of [n, c] values, node-major numbering in the condensed system; u quadratic in
# P2 (straight cells), the discrete solution is its nodal interpolant
@pytest.mark.parametrize("name", ["tri", "tet"])
def test_essential_data_end_to_end_vector_lagrange(name):
    mesh = R.fixture(name)
    D = dim(name)
    V = space(name, "Lagrange", 2)
    asm = R.form_class([R.sfield("u", "v", components=D)], forward=vector_poisson,
                       forward_vector=vector_poisson_source).from_spaces({"u": V})
    gen = torch.Generator().manual_seed(84)
    H = torch.randn(D, D, D, generator=gen, dtype=DT)
    c0 = torch.randn(D, generator=gen, dtype=DT)
    beta = torch.randn(D, generator=gen, dtype=DT)

    def exact_k(k):
        return lambda x: c0[k].to(x.dtype) + torch.einsum("ni,ij,nj->n", x, H[k].to(x.dtype), x)
    K = asm(scalar_data={"beta": beta})
    b = asm.assemble_vector(scalar_data={"H": H, "beta": beta, "c0": c0})
    lay = asm.layout
    vals = torch.stack([V.interpolate(exact_k(k)) for k in range(D)], -1)          # [n, D]
    cond = Condenser(lay.boundary_mask("u"), lay.cat({"u": vals}))
    K_, b_ = cond(K, b)
    u = cond.recover(K_.solve(b_))
    nodes = R.lagrange_nodes(D, 2)
    x = R.Geometry(mesh).map(nodes)[0].reshape(-1, D)
    expected = torch.zeros(V.n_dofs, D, dtype=DT)
    expected[V.cell_dofs.reshape(-1)] = torch.stack([exact_k(k)(x) for k in range(D)], -1)
    close(lay.split(u)["u"], expected, rtol=1e-9, atol=1e-9, what="P2 vector: recovered = nodal interpolant")


# ======================================================================================
# test 14: errors
# ======================================================================================
def _raises(exc, fn, what):
    with pytest.raises(exc):
        fn()


# catches (test 14, 2.1 to 2.3): invalid declarations accepted or raising anything but ValueError
def test_declaration_errors():
    V = space("tri", "N1curl", 1)
    P = space("tri", "Lagrange", 1)
    other = FS(R.fresh("tri"), "Lagrange", 1)                       # same geometry, another Mesh object

    def fwd(self, E, F):
        return (E * F).sum()

    def build(fields, spaces, **kw):
        return R.form_class(fields, forward=fwd, **kw).from_spaces(spaces)
    SF = R.feature("SpaceField")
    bad_fields = [lambda: SF("u", "u"), lambda: SF("x", "v"), lambda: SF("u", "x"), lambda: SF("gradu", "v"),
                  lambda: SF("u", "curlv"), lambda: SF("divu", "v"), lambda: SF("1u", "v"), lambda: SF("u v", "w"),
                  lambda: SF(3, "v"), lambda: SF("u", "v", components=True), lambda: SF("u", "v", components=0),
                  lambda: SF("u", "v", components=1.5)]
    for make in bad_fields:
        with pytest.raises(ValueError):
            build([make()], {"u": P})
    cases = [
        ([], {}),                                                                  # empty fields
        ([SF("E", "F")], {}),                                                      # missing key
        ([SF("E", "F")], {"E": V, "G": P}),                                        # unknown key
        ([SF("E", "F")], {"F": V}),                                                # test name as key
        ([SF("E", "F"), SF("E", "G")], {"E": V}),                                  # duplicate trial
        ([SF("E", "F"), SF("G", "F")], {"E": V, "G": P}),                          # duplicate test
        ([SF("E", "F"), SF("F", "G")], {"E": V, "F": P}),                          # trial = other test
        ([SF("E", "F"), SF("p", "q")], {"E": V, "p": other}),                      # different mesh objects
        ([SF("E", "F", components=2)], {"E": V}),                                  # components on N1curl
        ([SF("E", "F", components=3)], {"E": space("tri", "RT", 1)}),              # components on RT
    ]
    for fields, spaces in cases:
        with pytest.raises(ValueError):
            build(fields, spaces)


def err_form(self, u, v, gradu, gradv):
    return (gradu @ gradv) + u * v


# catches (test 14, 2.2, 2.3): unknown argument names and derivatives the space does not have
# (ValueError when called, naming the derivative the space has), data name collisions with fields,
# derived field names, x, other channels and derived data names (checked for every key passed, used
# or not), field_data on another mesh, an unknown field name in field_data (KeyError), invalid
# batch_size (bool, None, 0, negative, float), data of a wrong shape -- ValueError, never
# AssertionError
def test_call_errors():
    mesh = R.fixture("tri")
    E = mesh.entities.n_cell
    P, VN = space("tri", "Lagrange", 1), space("tri", "N1curl", 1)
    asm = R.form_class([R.sfield("u", "v"), R.sfield("E", "F")], forward=err_form).from_spaces({"u": P, "E": VN})
    Q = asm.n_quadrature
    ok = asm()
    assert tuple(ok.shape) == (asm.layout.n_dofs,) * 2
    for func in (lambda u, v, nope: u * v, lambda u, v, curlu: u * v, lambda u, v, divv: u * v,
                 lambda E, F, gradE: (E * F).sum(), lambda E, F, divF: (E * F).sum(), lambda u, v, gradx: u * v,
                 lambda u, v, rho: u * v):
        with pytest.raises(ValueError):
            asm(func=func)
    with pytest.raises(ValueError) as info:
        asm(func=lambda u, v, curlu: u * v)
    assert "grad" in str(info.value), "the message names the derivative the space has"
    with pytest.raises(ValueError) as info:
        asm(func=lambda E, F, gradE: (E * F).sum())
    assert "curl" in str(info.value)
    W = space("tri", "RT", 1)
    w = torch.zeros(W.n_dofs, dtype=DT)
    collisions = [dict(scalar_data={"u": 1.0}), dict(scalar_data={"v": 1.0}), dict(element_data={"E": torch.ones(E)}),
                  dict(scalar_data={"gradu": 1.0}), dict(scalar_data={"curlE": 1.0}), dict(scalar_data={"curlu": 1.0}),
                  dict(scalar_data={"divF": 1.0}), dict(scalar_data={"gradF": 1.0}), dict(scalar_data={"x": 1.0}),
                  dict(scalar_data={"k": 1.0}, element_data={"k": torch.ones(E)}),
                  dict(point_data={"rho": torch.ones(mesh.n_points)}, scalar_data={"gradrho": 1.0}),
                  dict(field_data={"w": (W, w)}, element_data={"divw": torch.ones(E)}),
                  dict(field_data={"w": (W, w)}, quadrature_data={"w": torch.ones(E, Q)}),
                  dict(point_data={"k": torch.ones(mesh.n_points)}, quadrature_data={"k": torch.ones(E, Q)})]
    for kwargs in collisions:
        with pytest.raises(ValueError):
            asm(**kwargs)                                # the form uses none of these keys
    with pytest.raises(ValueError):
        asm(field_data={"w": (FS(R.fresh("tri"), "RT", 1), w)})
    for func in (lambda u, v, w, gradw: u * v * w.sum(), lambda u, v, curlw: u * v * curlw,
                 lambda u, v, s, curls: u * v * s):         # field data: only d + name with d = W.derivative
        with pytest.raises(ValueError):
            asm(func=func, field_data={"w": (W, w), "s": ("u", torch.zeros(P.n_dofs, dtype=DT))})
    with pytest.raises(KeyError):
        asm(field_data={"w": ("nofield", torch.zeros(P.n_dofs, dtype=DT))})
    for bs in (True, False, None, 0, -2, 1.5, 2.0):
        with pytest.raises(ValueError):
            asm(batch_size=bs)
        with pytest.raises(ValueError):
            asm.assemble_vector(func=lambda v: v, batch_size=bs)
    wrong = [dict(element_data={"k": torch.ones(E + 1)}), dict(quadrature_data={"k": torch.ones(E, Q + 1)}),
             dict(quadrature_data={"k": torch.ones(E + 1, Q)}), dict(point_data={"k": torch.ones(mesh.n_points + 1)}),
             dict(field_data={"k": (W, torch.ones(W.n_dofs + 1, dtype=DT))}),
             dict(field_data={"k": ("u", torch.ones(P.n_dofs + 1, dtype=DT))})]
    for kwargs in wrong:
        with pytest.raises(ValueError):
            asm(func=lambda u, v, k: k.sum() * u * v if k.dim() else k * u * v, **kwargs)


# catches (test 14, 2.3): a non-bilinear forward or a forward_vector with a trial argument accepted;
# an integrand without a trial or a test argument accepted; ValueError expected
def test_form_errors():
    P = space("tri", "Lagrange", 1)
    asm = R.form_class([R.sfield("u", "v")], forward=err_form).from_spaces({"u": P})
    for func in (lambda u, v: u * u * v, lambda u, v: u * v + v, lambda u, v: u * v * v,
                 lambda u, k: u * k, lambda v: v, lambda gradu, gradv: gradu * gradv):
        with pytest.raises(ValueError):
            asm(func=func, scalar_data={"k": 1.0} if "k" in func.__code__.co_varnames else None)
    for func in (lambda u, v: u * v, lambda gradu, v: gradu[0] * v, lambda v, k: v * v * k, lambda k: k):
        with pytest.raises(ValueError):
            asm.assemble_vector(func=func, scalar_data={"k": 1.0} if "k" in func.__code__.co_varnames else None)


# ======================================================================================
# test 18: complex data in every channel; a complex constant inside forward
# ======================================================================================
def all_channels(self, u, v, gradu, gradv, rho, gradrho, eps, J, s, w, gradw):
    # complex data against real bases: contractions written elementwise (2.2; `@` does not promote)
    return (rho * u * v + (gradrho * gradu).sum() * v + eps * (gradu @ gradv) + J * u * v + s * u * gradv[0]
            + w * u * v + (gradw * gradu).sum() * v)


# catches (test 18): complex data in one channel cast to the real dtype or losing its imaginary
# part: point_data and its gradient, element_data, quadrature_data, scalar_data (tensor),
# field_data on another space and its gradient; a complex constant inside forward giving a real
# result; complex assemble_vector in every channel. K is linear in the data: K(c) = K(Re c) + i K(Im c)
@pytest.mark.parametrize("name", ["tri6c", "tet"])
def test_complex_data_in_every_channel(name):
    mesh = R.fixture(name)
    E, n = mesh.entities.n_cell, mesh.n_points
    V, W = space(name, "Lagrange", 1), space(name, "Lagrange", 2)
    asm = R.form_class([R.sfield("u", "v")], forward=all_channels).from_spaces({"u": V})
    Q = asm.n_quadrature
    gen = torch.Generator().manual_seed(91)
    c = dict(rho=randn(gen, n, cplx=True), eps=randn(gen, E, cplx=True), J=randn(gen, E, Q, cplx=True),
             s=randn(gen, (), cplx=True), w=randn(gen, W.n_dofs, cplx=True))

    def call(d):
        return R.dense(asm(point_data={"rho": d["rho"]}, element_data={"eps": d["eps"]},
                           quadrature_data={"J": d["J"]}, scalar_data={"s": d["s"]},
                           field_data={"w": (W, d["w"])}))
    K = call(c)
    assert K.dtype == torch.complex128
    K_re = call({k: v.real.contiguous() for k, v in c.items()})
    K_im = call({k: v.imag.contiguous() for k, v in c.items()})
    close(K, K_re + 1j * K_im, what="complex data = real + i imaginary", **TIGHT)
    for key in c:                                      # every channel on its own carries its imaginary part
        one = {k: (v if k == key else v.real.contiguous()) for k, v in c.items()}
        assert float((call(one) - K_re).imag.abs().max()) > 1e-6, "imaginary part of %s lost" % key
    M = R.dense(asm(func=lambda u, v: u * v))
    Kc = R.dense(asm(func=lambda u, v: (1.0 + 2.0j) * u * v))
    assert Kc.dtype == torch.complex128
    close(Kc, (1.0 + 2.0j) * M, what="complex constant inside forward", **TIGHT)

    def vec(d):
        return asm.assemble_vector(func=lambda v, gradv, rho, gradrho, eps, J, s, w, gradw:
                                   rho * v + (gradrho * gradv).sum() + eps * v + J * v + s * gradv[0] + w * v
                                   + (gradw * gradv).sum(),
                                   point_data={"rho": d["rho"]}, element_data={"eps": d["eps"]},
                                   quadrature_data={"J": d["J"]}, scalar_data={"s": d["s"]},
                                   field_data={"w": (W, d["w"])})
    b = vec(c)
    assert b.dtype == torch.complex128
    close(b, vec({k: v.real.contiguous() for k, v in c.items()}) + 1j * vec({k: v.imag.contiguous()
                                                                            for k, v in c.items()}),
          what="complex vector", **TIGHT)


# ======================================================================================
# test 21: orientation of every pair
# ======================================================================================
def three_fields(self, E, F, curlE, curlF, phi, psi, gradphi, gradpsi, p, q, A, b):
    return ((curlE * curlF).sum() + ((A @ E) * F).sum() + (gradphi * F).sum() * 0.7 - 0.2 * (E @ b) * psi
            + (gradphi @ gradpsi) + 0.4 * phi * (b @ gradpsi) + p * psi * 0.3 + 1.1 * q * phi + p * q)


# catches (test 21): one transposed off-diagonal pair (rows and columns swapped for one block), values
# of executed pairs concatenated in signature order instead of field order (the parameters are
# deliberately not in field order), offsets from the spaces mapping instead of fields; every block
# against my reference
@pytest.mark.parametrize("name", ["tri", "tet10c"])
def test_every_block_of_a_three_field_form(name):
    mesh = R.fixture(name)
    D = dim(name)
    VE, VP, VQ = space(name, "N1curl", 1), space(name, "Lagrange", 1), space(name, "DG", 0)
    fields = [R.sfield("phi", "psi"), R.sfield("p", "q"), R.sfield("E", "F")]
    asm = R.form_class(fields, forward=three_fields).from_spaces({"E": VE, "p": VQ, "phi": VP})
    gen = torch.Generator().manual_seed(101)
    A, b = torch.randn(D, D, generator=gen, dtype=DT), torch.randn(D, generator=gen, dtype=DT)
    K = R.dense(asm(scalar_data={"A": A, "b": b}))
    rule = R.library_rule(D, asm.quadrature_order)
    tE, tP, tQ = (R.tables(mesh, f, k, rule) for f, k in (("N1curl", 1), ("Lagrange", 1), ("DG", 0)))
    w = tE["JxW"]
    PE, CE, PP, GP, PQ = tE["value"], tE["der"], tP["value"], tP["der"], tQ["value"]
    curl = torch.einsum("eq,eqi,eqj->eij", w, CE, CE) if D == 2 else torch.einsum("eq,eqid,eqjd->eij", w, CE, CE)
    n = {"E": VE.n_dofs, "phi": VP.n_dofs, "p": VQ.n_dofs}
    cd = {"E": VE.cell_dofs, "phi": VP.cell_dofs, "p": VQ.cell_dofs}

    def pl(local, t, a):
        return R.place(local, cd[t], cd[a], (n[t], n[a]))
    blocks_ref = {
        ("E", "E"): pl(curl + torch.einsum("eq,eqia,ab,eqjb->eij", w, PE, A, PE), "E", "E"),
        ("E", "phi"): pl(0.7 * torch.einsum("eq,eqjd,eqid->eij", w, GP, PE), "E", "phi"),
        ("phi", "E"): pl(-0.2 * torch.einsum("eq,eqjd,d,eqi->eij", w, PE, b, PP), "phi", "E"),
        ("phi", "phi"): pl(torch.einsum("eq,eqjd,eqid->eij", w, GP, GP)
                           + 0.4 * torch.einsum("eq,eqj,d,eqid->eij", w, PP, b, GP), "phi", "phi"),
        ("phi", "p"): pl(0.3 * torch.einsum("eq,eqj,eqi->eij", w, PQ, PP), "phi", "p"),
        ("p", "phi"): pl(1.1 * torch.einsum("eq,eqj,eqi->eij", w, PP, PQ), "p", "phi"),
        ("p", "p"): pl(torch.einsum("eq,eqj,eqi->eij", w, PQ, PQ), "p", "p"),
    }
    order = ["phi", "p", "E"]
    ref = R.block_matrix(order, n, blocks_ref)
    assert R.asymmetry(ref) > ASYM
    close(K, ref, what="three-field form", **TIGHT)
    # every test field (F, psi, q) and every trial field (E, phi, p) has an argument, so all nine
    # pairs are executed and stored, (F, p) and (q, E) with zero values included
    stored = coo_pairs(asm(scalar_data={"A": A, "b": b}))
    off = R.field_offsets(order, n)
    for t in order:
        for a in order:
            region = {(r, c) for r, c in stored if off[t] <= r < off[t] + n[t] and off[a] <= c < off[a] + n[a]}
            assert region, "pair (%s, %s) is executed (both arguments appear) and must be stored" % (t, a)


# ======================================================================================
# test 22: precision of scalars and data; complex_basis
# ======================================================================================
def mass_k(self, E, F, k2):
    return k2 * (E * F).sum()


def matmul_form(self, E, F, J):
    return (J @ E) * (F @ J)


# catches (test 22): a Python float scalar truncated to float32 (1/3), data in another precision not
# converted (float32 data with `@` raises or keeps single precision), a float32 assembler that
# returns float64 for float64 data, Python scalars on a float32 mesh not in float32
@pytest.mark.parametrize("name", ["tri6c", "tet"])
def test_precision_of_scalars_and_data(name):
    mesh = R.fresh(name)
    D = dim(name)
    V = FS(mesh, "N1curl", 1)
    asm = R.form_class([R.sfield("E", "F")], forward=mass_k).from_spaces({"E": V})
    M = R.dense(asm(scalar_data={"k2": 1.0}))
    close(R.dense(asm(scalar_data={"k2": 1 / 3})), M / 3, rtol=1e-15, atol=1e-15, what="Python float 1/3")
    close(R.dense(asm(scalar_data={"k2": 3})), 3 * M, rtol=1e-15, atol=1e-15, what="Python int")
    Q = asm.n_quadrature
    J32 = torch.randn(mesh.entities.n_cell, Q, D, generator=torch.Generator().manual_seed(111)).float()
    K = asm(func=lambda E, F, J: matmul_form(None, E, F, J), quadrature_data={"J": J32})
    assert K.values.dtype == DT, "float32 data converted to the assembler's precision"
    K64 = asm(func=lambda E, F, J: matmul_form(None, E, F, J), quadrature_data={"J": J32.double()})
    close(R.dense(K), R.dense(K64), what="float32 data, widened", **TIGHT)
    asm.float()
    assert asm.dtype == torch.float32
    K32 = asm(func=lambda E, F, J: matmul_form(None, E, F, J), quadrature_data={"J": J32.double()})
    assert K32.values.dtype == torch.float32, "float64 data on a float32 assembler gives float32"
    Kk = asm(scalar_data={"k2": 1 / 3})
    assert Kk.values.dtype == torch.float32
    close(R.dense(Kk), M / 3, rtol=2e-5, atol=2e-5, what="float32 assembler")
    Kc = asm(scalar_data={"k2": 1 / 3 + 1j})
    assert Kc.values.dtype == torch.complex64
    asm.double()
    asm.update_points(mesh.points)
    assert asm(scalar_data={"k2": 1.0}).values.dtype == DT


def eps_form_basis(self, E, F, eps):
    return F @ (eps @ E)


def eps_form_elementwise(self, E, F, eps):
    return (F * (eps * E[None, :]).sum(-1)).sum()


# catches (2.2, test 22): complex_basis = True not honoured (`F @ (eps @ E)` with a complex tensor eps
# raises for real bases: measured, torch 2.14 `@` does not promote), the zeros of inactive fields or
# the identity of a field with components left real, a different result than the elementwise form
@pytest.mark.parametrize("name", ["tri", "tet10c"])
def test_complex_basis(name):
    D = dim(name)
    V, P = space(name, "N1curl", 1), space(name, "Lagrange", 1)
    gen = torch.Generator().manual_seed(112)
    eps = randn(gen, D, D, cplx=True)
    plain = R.form_class([R.sfield("E", "F")], forward=eps_form_elementwise).from_spaces({"E": V})
    cb = R.form_class([R.sfield("E", "F")], forward=eps_form_basis, complex_basis=True).from_spaces({"E": V})
    K = cb(scalar_data={"eps": eps})
    assert K.values.dtype == torch.complex128
    close(R.dense(K), R.dense(plain(scalar_data={"eps": eps})), what="complex_basis vs elementwise", **TIGHT)
    with pytest.raises(RuntimeError):
        R.form_class([R.sfield("E", "F")], forward=eps_form_basis).from_spaces({"E": V})(scalar_data={"eps": eps})

    # two fields (inactive zeros) and a field with components (identity), all through @
    def two(self, E, F, u, v, eps, B):
        return F @ (eps @ E) + v @ (B @ u) + F[:D] @ (B @ u)

    def two_plain(self, E, F, u, v, eps, B):
        return ((F * (eps * E[None, :]).sum(-1)).sum() + (v * (B * u[None, :]).sum(-1)).sum()
                + (F[:D] * (B * u[None, :]).sum(-1)).sum())
    B = randn(gen, D, D, cplx=True)
    spaces = {"E": V, "u": P}
    fields = [R.sfield("E", "F"), R.sfield("u", "v", components=D)]
    K = R.form_class(fields, forward=two, complex_basis=True).from_spaces(spaces)(scalar_data={"eps": eps, "B": B})
    K_ref = R.form_class(fields, forward=two_plain).from_spaces(spaces)(scalar_data={"eps": eps, "B": B})
    close(R.dense(K), R.dense(K_ref), what="complex_basis with an inactive field and components", **TIGHT)


# ======================================================================================
# test 23: func=, executed pairs and shared patterns
# ======================================================================================
def two_field(self, E, F, curlE, curlF, gradphi, gradpsi, k2):
    return (curlE * curlF).sum() - k2 * (E * F).sum() + (gradphi * F).sum() + (E * gradpsi).sum()


# catches (test 23, 2.3, section 3): func= ignored positionally or by keyword, for the matrix and the
# vector; two integrands with the same executed pairs and permuted parameters that do not share the
# row and column tensors (pairs ordered by signature instead of (test, trial) in field order); a
# different set of executed pairs that shares them; unexecuted pairs stored; the COO not grouped by
# executed pair in (test field, trial field) order
@pytest.mark.parametrize("name", ["tri", "tet"])
def test_func_and_shared_patterns(name):
    VE, VP = space(name, "N1curl", 1), space(name, "Lagrange", 1)
    fields = [R.sfield("E", "F"), R.sfield("phi", "psi")]
    asm = R.form_class(fields, forward=two_field,
                       forward_vector=lambda self, F, psi: F.sum() + psi).from_spaces({"E": VE, "phi": VP})
    K = asm(scalar_data={"k2": 1.0})

    def permuted(gradpsi, k2, curlF, E, gradphi, F, curlE):
        return two_field(None, E, F, curlE, curlF, gradphi, gradpsi, k2)
    for Kp in (asm(None, permuted, scalar_data={"k2": 1.0}), asm(func=permuted, scalar_data={"k2": 1.0})):
        close(R.dense(Kp), R.dense(K), what="func= with permuted parameters", **TIGHT)
        assert Kp.layout_signature == K.layout_signature, "same executed pairs: same index tensors"
    nE = VE.n_dofs
    only_E = asm(func=lambda E, F: (E * F).sum())
    assert only_E.layout_signature != K.layout_signature, "another set of executed pairs, other index tensors"
    assert bool(((only_E.row_indices < nE) & (only_E.col_indices < nE)).all()), "only the (F, E) pair is stored"
    off = asm(func=lambda E, psi: E.sum() * psi)
    assert off.layout_signature not in (K.layout_signature, only_E.layout_signature)
    assert bool(((off.row_indices >= nE) & (off.col_indices < nE)).all()), "only the (psi, E) pair is stored"
    again = asm(func=lambda psi, E: psi * E.sum())
    assert again.layout_signature == off.layout_signature, "the same executed pair through another func"
    # COO grouped by executed pair in (test, trial) field order: (F,E), (F,phi), (psi,E), (psi,phi)
    rb, cb = (K.row_indices.cpu() >= nE).long(), (K.col_indices.cpu() >= nE).long()
    seq = 2 * rb + cb
    assert bool((seq[1:] >= seq[:-1]).all()), "pairs not concatenated in (test, trial) field order"
    assert set(seq.tolist()) == {0, 1, 2, 3}
    b = asm.assemble_vector()
    vfunc = lambda F, psi: 2 * F.sum() + psi            # noqa: E731
    close(asm.assemble_vector(None, vfunc), 2 * b - torch.cat([torch.zeros(nE, dtype=DT), b[nE:]]),
          what="assemble_vector func= positional", **TIGHT)
    close(asm.assemble_vector(func=vfunc), asm.assemble_vector(None, vfunc), what="func= by keyword", **TIGHT)
    only = asm.assemble_vector(func=lambda psi: psi)
    assert float(only[:nE].abs().max()) == 0.0, "a field without its test argument gives a zero segment"
    close(only[nE:], b[nE:], what="the psi segment", **TIGHT)


# catches (2.1): extra arguments of from_spaces not reaching __post_init__
def test_post_init_receives_the_extra_arguments():
    seen = {}

    def post(self, a, scale=1.0):
        seen.update(a=a, scale=scale)
        self.scale = scale
    cls = R.form_class([R.sfield("u", "v")], forward=lambda self, u, v: self.scale * u * v, __post_init__=post)
    asm = cls.from_spaces({"u": space("tri", "Lagrange", 1)}, None, 3.0, scale=2.0)
    assert seen == {"a": 3.0, "scale": 2.0}
    M = R.dense(R.form_class([R.sfield("u", "v")], forward=lambda self, u, v: u * v).from_spaces(
        {"u": space("tri", "Lagrange", 1)})())
    close(R.dense(asm()), 2.0 * M, **TIGHT)


# catches (2.2): arguments that do not reach forward with the documented shapes and dtypes: values in
# V.value_shape and derivatives in V.derivative_shape (the curl [] in 2-D and [3] in 3-D, div []),
# [c] and [c, D] for a field with components, x [D], scalar data unchanged, element data t[e],
# quadrature data t[e, q], point data [*S] with its gradient [*S, D]; basis arguments real (the
# assembler's precision) also when the data is complex, and complex with complex_basis = True
@pytest.mark.parametrize("name", ["tri", "tet"])
@pytest.mark.parametrize("complex_basis", [False, True])
def test_argument_shapes_and_dtypes(name, complex_basis):
    mesh = R.fixture(name)
    D = dim(name)
    E, n = mesh.entities.n_cell, mesh.n_points
    spaces = {"E": space(name, "N1curl", 1), "u": space(name, "RT", 1), "p": space(name, "DG", 1),
              "w": space(name, "Lagrange", 2)}
    fields = [R.sfield("E", "F"), R.sfield("u", "v"), R.sfield("p", "q"), R.sfield("w", "z", components=D)]
    seen = {}

    def fwd(self, E, F, curlE, u, v, divu, p, q, gradp, w, z, gradw, gradz, x, s, el, qd, pd, gradpd):
        for key, t in (("E", E), ("F", F), ("curlE", curlE), ("u", u), ("v", v), ("divu", divu), ("p", p),
                       ("q", q), ("gradp", gradp), ("w", w), ("z", z), ("gradw", gradw), ("gradz", gradz),
                       ("x", x), ("s", s), ("el", el), ("qd", qd), ("pd", pd), ("gradpd", gradpd)):
            seen[key] = (tuple(t.shape), t.dtype)
        data = x[0] + s.sum() + el.sum() + qd.sum() + pd.sum() + gradpd.sum()
        return ((E * F).sum() + curlE.sum() * q + (u * v).sum() + divu * q + p * q * (1.0 + 0.01 * data)
                + (gradp * v).sum() + (w * z).sum() + (gradw * gradz).sum())
    asm = R.form_class(fields, forward=fwd, complex_basis=complex_basis).from_spaces(spaces)
    Q = asm.n_quadrature
    gen = torch.Generator().manual_seed(121)
    s = randn(gen, D, cplx=True)
    K = asm(scalar_data={"s": s}, element_data={"el": randn(gen, E, D)}, quadrature_data={"qd": randn(gen, E, Q, 2)},
            point_data={"pd": randn(gen, n, 3)})
    assert K.values.dtype == torch.complex128
    basis = torch.complex128 if complex_basis else DT
    curl = () if D == 2 else (3,)
    expected = {"E": (D,), "F": (D,), "curlE": curl, "u": (D,), "v": (D,), "divu": (), "p": (), "q": (),
                "gradp": (D,), "w": (D,), "z": (D,), "gradw": (D, D), "gradz": (D, D), "x": (D,), "s": (D,),
                "el": (D,), "qd": (2,), "pd": (3,), "gradpd": (3, D)}
    for key, shape in expected.items():
        assert seen[key][0] == shape, "%s reaches forward as %s, expected %s" % (key, seen[key][0], shape)
    for key in ("E", "F", "curlE", "u", "v", "divu", "p", "q", "gradp", "w", "z", "gradw", "gradz"):
        assert seen[key][1] == basis, "%s has dtype %s, expected %s" % (key, seen[key][1], basis)
    assert seen["x"][1] == DT and seen["s"][1] == torch.complex128 and seen["el"][1] == DT
