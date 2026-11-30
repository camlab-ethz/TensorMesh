"""Tests of ``SpaceFacetAssembler``: equivalence, identities with the volume assembler, data channels,
derivatives on facets, errors and the probe.

Specification: sections 1 to 4 and 9 (normative) of the facet-forms design (draft 3), with the parts of
the assembler design it inherits; tests 1 to 6, 13 and 18 of its section 5 and the further tests of its
section 9 item 9 (derivatives on facets, complex_basis, boolean data, the probe and errors). Every
expected value comes from

* the existing assemblers ``FacetBilinearAssembler`` (whose ``u`` indexes the rows, the opposite of a
  field declared ``SpaceField(trial="u", test="v")``, so its integrands below are written with the roles
  exchanged -- established by my own control in test_reference.py) and ``FacetAssembler``, entry by
  entry on dense matrices, with the same quadrature order on both sides;
* my own dense reference assembler on facets (``_reference.py``: my facet geometry from the facet's own
  nodes, the curved surface measure, the outward normal at every point, my Whitney / RT / nodal bases
  and Piola maps at the matching points of the cell behind the facet, placed with ``V.cell_dofs``),
  never from ``TraceEvaluator.basis``;
* the volume assembler ``SpaceAssembler`` (already tested) on one side of the identities of tests 3 to 6.

Every form used against a reference is non-symmetric, with an explicit control that its reference is far
from its transpose. Skipped as a whole while ``from tensormesh.space import SpaceFacetAssembler`` raises
ImportError (feature not implemented yet).
"""
import pytest
import torch

from tensormesh.assemble import FacetAssembler, FacetBilinearAssembler

from . import _reference as R
from ._reference import DT, close

pytestmark = R.needs_facet
space = R.space
TIGHT = dict(rtol=1e-12, atol=1e-12)
#: control of the orientation tests: ||A - A^T|| / ||A|| of every reference, far above the tolerances
ASYM = 1e-3


def FS(mesh, family, degree):
    return R.api("FunctionSpace")(mesh, family=family, degree=degree)


def dim(name):
    return R.facts(name)[0]


def mesh_order(name):
    return R.facts(name)[1]


def randn(gen, *shape, cplx=False):
    t = torch.randn(*shape, generator=gen, dtype=DT)
    if cplx:
        t = t + 1j * torch.randn(*shape, generator=gen, dtype=DT)
    return t


def facet_class(fields, forward=None, forward_vector=None, **attributes):
    return R.facet_form_class(fields, forward=forward, forward_vector=forward_vector, **attributes)


def tan(n, E):
    """The tangential trace of section 1 inside an integrand: n[0] E[1] - n[1] E[0] (2-D), n x E (3-D)."""
    if E.shape[-1] == 2:
        return n[0] * E[1] - n[1] * E[0]
    return torch.linalg.cross(n, E)


def lib_rule(asm_or_order, D):
    order = asm_or_order if isinstance(asm_or_order, int) else asm_or_order.quadrature_order
    return R.library_facet_rule(D, order)


def some_boundary_facets(mesh, seed, fraction=2):
    """A shuffled (non-ascending) subset of the boundary facets."""
    bf = mesh.entities.boundary_facets.cpu()
    out = R.shuffled(bf, seed=seed, repeats=0)[:max(3, len(bf) // fraction)]
    assert not bool((out[1:] > out[:-1]).all()), "control: the ids are not ascending"
    return out


# ======================================================================================
# test 1: Lagrange at the mesh order against FacetBilinearAssembler / FacetAssembler
# ======================================================================================
C1 = 1.0 / 3.0          # a Python float that float32 cannot hold: its precision is checked too


def sfa_lagrange(self, u, v, gradu, gradv, n, x, rho, gradrho, c):
    # trial u -> columns, test v -> rows; non-symmetric: (gradu . n) v, (gradrho . gradu) v, x0 u (gradv . n)
    return c * rho * u * v + (gradu @ n) * v + (gradrho @ gradu) * v + 0.5 * x[0] * u * (gradv @ n)


class FBALagrange(FacetBilinearAssembler):
    """The same form for FacetBilinearAssembler, whose u indexes the rows: u and v exchanged."""

    def forward(self, u, v, gradu, gradv, n, x, rho, gradrho):
        return C1 * rho * v * u + (gradv @ n) * u + (gradrho @ gradv) * u + 0.5 * x[0] * v * (gradu @ n)


def sfa_lagrange_vector(self, v, gradv, n, x, rho, gradrho):
    return rho * v + (gradrho @ n) * v + x[1] * (gradv @ n)


class FALagrange(FacetAssembler):
    def forward(self, v, gradv, n, x, rho, gradrho):
        return rho * v + (gradrho @ n) * v + x[1] * (gradv @ n)


# catches (test 1, constraint 3): a Lagrange form at the mesh order that differs from
# FacetBilinearAssembler's -- the transposed matrix (the form is non-symmetric), the inward normal, a
# normal constant along a curved facet, FxW without the curved surface measure, point data or its
# gradient wrong, x not the physical point, another cell's tables -- and a vector that differs from
# FacetAssembler's; on the whole boundary and on a side set, straight and curved, 2-D and 3-D
@pytest.mark.parametrize("name", ["tri", "tri6c", "tri10", "tet", "tet10c", "gen-tri6c"])
@pytest.mark.parametrize("selector", [None, "boundary_part"])
def test_lagrange_at_the_mesh_order_equals_the_facet_assemblers(name, selector):
    mesh = R.fixture(name)
    V = space(name, "Lagrange", mesh_order(name))
    order = 4
    bnd = facet_class([R.sfield("u", "v")], forward=sfa_lagrange, forward_vector=sfa_lagrange_vector).from_spaces(
        {"u": V}, facets=selector, quadrature_order=order)
    rho = torch.randn(mesh.n_points, generator=torch.Generator().manual_seed(11), dtype=DT)
    K = bnd(scalar_data={"c": C1}, point_data={"rho": rho})
    A_ref = R.dense(FBALagrange.from_mesh(mesh, boundary_mask=selector, quadrature_order=order)(
        point_data={"rho": rho}))
    assert R.asymmetry(A_ref) > ASYM, "control: the form must be non-symmetric"
    assert tuple(K.shape) == (V.n_dofs, V.n_dofs) == (mesh.n_points, mesh.n_points) and K.values.dtype == DT
    close(R.dense(K), A_ref, what="SpaceFacetAssembler vs FacetBilinearAssembler", **TIGHT)
    b = bnd.assemble_vector(point_data={"rho": rho})
    b_ref = FALagrange.from_mesh(mesh, boundary_mask=selector, quadrature_order=order)(point_data={"rho": rho})
    assert b.dtype == DT and tuple(b.shape) == (V.n_dofs,)
    close(b, b_ref, what="assemble_vector vs FacetAssembler", **TIGHT)


# catches (2.1): facets, x, FxW, normal and n_quadrature that are not the boundary facets (ascending)
# and the library rule of the order mapped by the curved geometry (straight chords, a normal constant
# along a curved facet, the inward normal), a wrong default quadrature order -- max(1, 2 * max degree):
# DG of degree 0 alone gives 1 -- and the dtype, device, mesh and n_dofs attributes; the DG0 boundary
# mass equals the measures of the boundary facets of each cell
@pytest.mark.parametrize("name, families, expected", [
    ("tri", [("DG", 0)], 1), ("tet", [("DG", 0)], 1), ("tri6c", [("DG", 0)], 1), ("tet10c", [("DG", 0)], 1),
    ("tri6c", [("N1curl", 1)], 2), ("tet10c", [("RT", 1), ("DG", 0)], 2), ("tri", [("DG", 0), ("Lagrange", 3)], 6),
    ("gen-tri6c", [("Lagrange", 2)], 4)])
def test_default_quadrature_order_and_attributes(name, families, expected):
    mesh = R.fixture(name)
    ent = mesh.entities
    D = dim(name)
    names = ["a", "b"][:len(families)]
    spaces = {n: space(name, f, k) for n, (f, k) in zip(names, families)}
    fields = [R.sfield(n, n + "t") for n in names]

    def fwd(self, a, at):
        return a * at if a.dim() == 0 else (a * at).sum()
    bnd = facet_class(fields, forward=fwd).from_spaces(spaces)
    assert bnd.quadrature_order == expected
    rule = R.library_facet_rule(D, expected)
    assert bnd.n_quadrature == len(rule[1])
    facets = ent.boundary_facets.cpu()
    assert bnd.facets.dtype == torch.long and torch.equal(bnd.facets.cpu(), facets)
    geo = R.facet_geometry(mesh, facets, rule)
    close(bnd.x, geo["x"], what="asm.x")
    close(bnd.FxW, geo["FxW"], what="asm.FxW")
    close(bnd.normal, geo["normal"], what="asm.normal")
    assert bnd.dtype == DT and bnd.device.type == "cpu" and bnd.mesh is mesh
    assert bnd.n_dofs == bnd.layout.n_dofs == sum(V.n_dofs for V in spaces.values())
    if families[0] == ("DG", 0):
        M = R.dense(bnd(func=lambda a, at: a * at))
        per_cell = torch.zeros(ent.n_cell, dtype=DT).index_add_(0, ent.facet_cells.cpu()[facets, 0], geo["FxW"].sum(1))
        nE = spaces["a"].n_dofs
        expected_M = torch.zeros(M.shape, dtype=DT)
        expected_M[:nE, :nE] = torch.diag(per_cell)
        close(M, expected_M, what="DG0 boundary mass = sum of FxW of the boundary facets of each cell", **TIGHT)
        if not R.is_curved(name):
            close(geo["FxW"].sum(1), R.facet_measures(mesh)[facets], what="= the facet measures (straight)", **TIGHT)


# ======================================================================================
# test 2: N1curl, RT, DG and fields with components against my dense reference on facets
# ======================================================================================
def n1_facet(self, E, F, n, x, A, Z, g):
    # the full one-sided trace (not only its tangential part); non-symmetric through A and (n . E)(x . F);
    # contractions with data written elementwise, so that complex data works with real bases
    return ((A * E).sum(-1) * F).sum() + Z * (tan(n, E) * tan(n, F)).sum() + (n @ E) * (x @ F) + g * (E * F).sum()


def n1_facet_vector(self, F, n, x, h):
    return (h * F).sum() + (n @ F) * x[0]


def ref_n1_facet(mesh, V, facets, rule, A, Z, g, h, points=None):
    D = mesh.entities.dim
    t = R.facet_space_tables(mesh, "N1curl", 1, facets, rule, points=points)
    w, P, nrm, x = t["FxW"], t["value"], t["normal"], t["x"]
    T = R.tangential(nrm[:, :, None, :], P)
    tt = torch.einsum("fq,f,fqi,fqj->fij", w, Z, T, T) if D == 2 else torch.einsum("fq,f,fqid,fqjd->fij", w, Z, T, T)
    local = (torch.einsum("fq,fqib,ba,fqja->fij", w, P, A, P) + tt
             + torch.einsum("fq,fqd,fqjd,fqk,fqik->fij", w, nrm, P, x, P)
             + torch.einsum("fq,fq,fqid,fqjd->fij", w, g, P, P))
    vec = torch.einsum("fq,fqd,fqid->fi", w, h, P) + torch.einsum("fq,fqd,fqid,fq->fi", w, nrm, P, x[..., 0])
    return (R.facet_place(local, V.cell_dofs, V.cell_dofs, t["cells"], (V.n_dofs, V.n_dofs)),
            R.facet_place_vector(vec, V.cell_dofs, t["cells"], V.n_dofs))


# catches (test 2): an N1curl facet form or vector that differs from my reference -- only the
# tangential part of the trace used, the DOFs of the edges off the facet dropped (their full trace does
# not vanish), the covariant map with the sorted-frame Jacobian missing or transposed, the inward normal,
# FxW without the curved measure, facet_data / quadrature_data in ascending instead of the given facet
# order, the transposed matrix; straight and curved, 2-D and 3-D, facets given as shuffled ids
@pytest.mark.parametrize("name", ["tri", "tri6c", "tet", "tet10c", "gen-tet10c"])
def test_n1curl_facet_form_against_my_reference(name):
    mesh = R.fixture(name)
    D = dim(name)
    V = space(name, "N1curl", 1)
    facets = some_boundary_facets(mesh, seed=21)
    bnd = facet_class([R.sfield("E", "F")], forward=n1_facet, forward_vector=n1_facet_vector).from_spaces(
        {"E": V}, facets=facets)
    assert bnd.quadrature_order == 2 and torch.equal(bnd.facets.cpu(), facets)
    gen = torch.Generator().manual_seed(22)
    F_, Q = len(facets), bnd.n_quadrature
    A, Z, g, h = randn(gen, D, D), randn(gen, F_), randn(gen, F_, Q), randn(gen, F_, Q, D)
    A_ref, b_ref = ref_n1_facet(mesh, V, facets, lib_rule(bnd, D), A, Z, g, h)
    assert R.asymmetry(A_ref) > ASYM
    close(R.dense(bnd(scalar_data={"A": A}, facet_data={"Z": Z}, quadrature_data={"g": g})), A_ref,
          what="N1curl facet form", **TIGHT)
    close(bnd.assemble_vector(quadrature_data={"h": h}), b_ref, what="N1curl facet vector", **TIGHT)


def own_rule_n1(self, E, F, n, x, A):
    return ((A @ E) * F).sum() + (n @ E) * (x @ F)


# catches (test 2, 2.1): a facet rule that is not exact for its order (another rule, a missing weight,
# points in the wrong frame): on straight cells the polynomial integrand of degree 3 at quadrature
# order 3 equals my own exact rule (my own facet quadrature, not the library's points)
@pytest.mark.parametrize("name", ["tri", "tet"])
def test_facet_form_against_my_own_exact_rule(name):
    mesh = R.fixture(name)
    D = dim(name)
    V = space(name, "N1curl", 1)
    bnd = facet_class([R.sfield("E", "F")], forward=own_rule_n1).from_spaces({"E": V}, quadrature_order=3)
    A = torch.randn(D, D, generator=torch.Generator().manual_seed(23), dtype=DT)
    facets = mesh.entities.boundary_facets.cpu()
    t = R.facet_space_tables(mesh, "N1curl", 1, facets, R.own_facet_rule(D, 5))
    assert t["FxW"].shape[1] != len(R.library_facet_rule(D, 3)[1]), "control: another rule than the library's"
    w, P, nrm, x = t["FxW"], t["value"], t["normal"], t["x"]
    local = torch.einsum("fq,fqib,ba,fqja->fij", w, P, A, P) + torch.einsum("fq,fqd,fqjd,fqk,fqik->fij", w, nrm, P, x, P)
    A_ref = R.facet_place(local, V.cell_dofs, V.cell_dofs, t["cells"], (V.n_dofs, V.n_dofs))
    assert R.asymmetry(A_ref) > ASYM
    close(R.dense(bnd(scalar_data={"A": A})), A_ref, what="vs my own exact facet rule", **TIGHT)


def rt_dg_facet(self, u, v, p, q, n, x, A, Z):
    return ((A @ u) * v).sum() + Z * (u @ n) * (v @ n) - p * (v @ n) + 0.5 * q * (u @ n) + x[0] * p * q


def ref_rt_dg_facet(mesh, VU, VP, dg, facets, rule, A, Z):
    tu = R.facet_space_tables(mesh, "RT", 1, facets, rule)
    tp = R.facet_space_tables(mesh, "DG", dg, facets, rule)
    w, U, nrm, Pq, x0, cells = tu["FxW"], tu["value"], tu["normal"], tp["value"], tu["x"][..., 0], tu["cells"]
    Un = (U * nrm[:, :, None, :]).sum(-1)                                        # [F, Q, nb]
    nu, npp = VU.n_dofs, VP.n_dofs
    return {("u", "u"): R.facet_place(torch.einsum("fq,fqib,ba,fqja->fij", w, U, A, U)
                                      + torch.einsum("fq,f,fqi,fqj->fij", w, Z, Un, Un),
                                      VU.cell_dofs, VU.cell_dofs, cells, (nu, nu)),
            ("u", "p"): R.facet_place(-torch.einsum("fq,fqi,fqj->fij", w, Un, Pq), VU.cell_dofs, VP.cell_dofs, cells,
                                      (nu, npp)),
            ("p", "u"): R.facet_place(0.5 * torch.einsum("fq,fqi,fqj->fij", w, Pq, Un), VP.cell_dofs, VU.cell_dofs,
                                      cells, (npp, nu)),
            ("p", "p"): R.facet_place(torch.einsum("fq,fq,fqi,fqj->fij", w, x0, Pq, Pq), VP.cell_dofs, VP.cell_dofs,
                                      cells, (npp, npp))}


# catches (test 2): RT x DG facet blocks that differ from my reference -- the contravariant map with the
# signed determinant, the (-1)^k RT basis, a DG table shared between facets (it depends on how the
# facet sits in its cell), a transposed off-diagonal block ((v, p) carries -p (v . n), (q, u) carries
# +0.5 q (u . n)), wrong offsets with the fields declared as [p, u]
@pytest.mark.parametrize("name, dg", [("tri", 0), ("tri6c", 1), ("tet", 0), ("tet10c", 1)])
@pytest.mark.parametrize("field_order", ["up", "pu"])
def test_rt_dg_facet_form_against_my_reference(name, dg, field_order):
    mesh = R.fixture(name)
    D = dim(name)
    VU, VP = space(name, "RT", 1), space(name, "DG", dg)
    decl = {"u": R.sfield("u", "v"), "p": R.sfield("p", "q")}
    order = list(field_order)
    bnd = facet_class([decl[k] for k in order], forward=rt_dg_facet).from_spaces({"u": VU, "p": VP})
    gen = torch.Generator().manual_seed(24)
    facets = mesh.entities.boundary_facets.cpu()
    A, Z = randn(gen, D, D), torch.rand(len(facets), generator=gen, dtype=DT) + 0.5
    sizes = {"u": VU.n_dofs, "p": VP.n_dofs}
    ref = R.block_matrix(order, sizes, ref_rt_dg_facet(mesh, VU, VP, dg, facets, lib_rule(bnd, D), A, Z))
    assert R.asymmetry(ref) > ASYM
    assert bnd.layout.offsets == R.field_offsets(order, sizes)
    close(R.dense(bnd(scalar_data={"A": A}, facet_data={"Z": Z})), ref, what="RT x DG%d, %s" % (dg, field_order),
          **TIGHT)


def vec_facet(self, u, v, gradu, gradv, n, A, C):
    # u [c], gradu [c, D]: an asymmetric contraction of the gradients, A u . v, (grad u . n) . v
    return (((A @ u) * v).sum() + (C * gradv[:, :, None, None] * gradu[None, None, :, :]).sum()
            + ((gradu @ n) * v).sum())


def vec_facet_vector(self, v, g):
    return (g * v).sum()


# catches (test 2): a field with components numbered component-major instead of node-major, u [c] and
# gradu [c, D] with their axes swapped (C has no symmetry), the transposed matrix, a traction g . v
# misplaced; vector Lagrange of the mesh order and vector DG, straight and curved
@pytest.mark.parametrize("name, family, degree", [("tri", "Lagrange", 1), ("tri6c", "Lagrange", 2),
                                                  ("tet", "Lagrange", 1), ("tet10c", "Lagrange", 2),
                                                  ("tri", "DG", 1), ("tet10c", "DG", 1)])
def test_fields_with_components_against_my_reference(name, family, degree):
    mesh = R.fixture(name)
    D = dim(name)
    V = space(name, family, degree)
    bnd = facet_class([R.sfield("u", "v", components=D)], forward=vec_facet,
                      forward_vector=vec_facet_vector).from_spaces({"u": V})
    gen = torch.Generator().manual_seed(25)
    A, C = randn(gen, D, D), randn(gen, D, D, D, D)
    facets = mesh.entities.boundary_facets.cpu()
    t = R.facet_space_tables(mesh, family, degree, facets, lib_rule(bnd, D))
    w, phi, G, nrm = t["FxW"], t["value"], t["der"], t["normal"]
    local = (torch.einsum("fq,fqi,fqj,ab->fijab", w, phi, phi, A)
             + torch.einsum("fq,akbl,fqik,fqjl->fijab", w, C, G, G)
             + torch.einsum("fq,fqjl,fql,fqi,ab->fijab", w, G, nrm, phi, torch.eye(D, dtype=DT)))
    lifted = R.lift(V.cell_dofs, D)
    N = V.n_dofs * D
    A_ref = R.facet_place(R.flatten_local(local), lifted, lifted, t["cells"], (N, N))
    assert R.asymmetry(A_ref) > ASYM
    K = bnd(scalar_data={"A": A, "C": C})
    assert tuple(K.shape) == (N, N)
    close(R.dense(K), A_ref, what="%s%d with %d components" % (family, degree, D), **TIGHT)
    g = randn(gen, len(facets), bnd.n_quadrature, D)
    b_local = torch.einsum("fq,fqa,fqi->fia", w, g, phi).reshape(len(facets), -1)
    close(bnd.assemble_vector(quadrature_data={"g": g}), R.facet_place_vector(b_local, lifted, t["cells"], N),
          what="traction g . v", **TIGHT)


# ======================================================================================
# tests 3 to 6: identities with the volume assembler
# ======================================================================================
def volume_class(fields, forward=None, forward_vector=None, **attributes):
    return R.form_class(fields, forward=forward, forward_vector=forward_vector, **attributes)


# catches (test 3): the divergence theorem 1^T D u = b_G^T u for every RT field u broken -- the inward
# normal, a constant normal or FxW without the curved measure on curved facets (the contravariant map
# makes both integrands constant in the reference coordinates, so the identity is exact for any
# order >= 1 on curved cells too), the RT map of the cell behind wrong, facets missing
@pytest.mark.parametrize("name", ["tri", "tri6c", "gen-tri6c", "tet", "tet10c", "gen-tet10c"])
@pytest.mark.parametrize("order", [1, 2])
def test_divergence_theorem_with_rt(name, order):
    VU, VP = space(name, "RT", 1), space(name, "DG", 0)
    vol = volume_class([R.sfield("u", "v"), R.sfield("p", "q")],
                       forward=lambda self, divu, q: divu * q).from_spaces({"u": VU, "p": VP})
    D_block = R.dense(vol())[VU.n_dofs:, :VU.n_dofs]                          # rows q (DG0), columns u (RT)
    bnd = facet_class([R.sfield("u", "v")], forward_vector=lambda self, v, n: v @ n).from_spaces(
        {"u": VU}, quadrature_order=order)
    b = bnd.assemble_vector()
    close(D_block.sum(0), b, rtol=1e-11, atol=1e-11, what="1^T D = b_G^T, order %d" % order)
    assert float(b.abs().max()) > 0.1


# catches (test 4): Stokes' theorem for N1curl broken -- 2-D: int curl E = the circulation n[0] E[1] -
# n[1] E[0] (the sign of the 2-D tangential trace, the inward normal), exact for any order >= 1 on
# curved cells; 3-D: int curl E . c = the integral of (n x E) . c, exact at order 2 up to tetra10
@pytest.mark.parametrize("name, order", [("tri", 1), ("tri6c", 1), ("tri6c", 2), ("gen-tri6c", 1),
                                         ("tet", 1), ("tet", 2), ("tet10c", 2), ("gen-tet10c", 2)])
def test_stokes_theorem_with_n1curl(name, order):
    D = dim(name)
    V = space(name, "N1curl", 1)
    c = torch.tensor([0.3, -1.1, 0.7], dtype=DT)
    if D == 2:
        vol = volume_class([R.sfield("E", "F")], forward=lambda self, E, F: (E * F).sum(),
                           forward_vector=lambda self, curlF: curlF).from_spaces({"E": V})
        bnd = facet_class([R.sfield("E", "F")], forward_vector=lambda self, F, n: n[0] * F[1] - n[1] * F[0]).from_spaces(
            {"E": V}, quadrature_order=order)
        lhs, rhs = vol.assemble_vector(), bnd.assemble_vector()
    else:
        vol = volume_class([R.sfield("E", "F")], forward=lambda self, E, F: (E * F).sum(),
                           forward_vector=lambda self, curlF, c: curlF @ c).from_spaces({"E": V})
        bnd = facet_class([R.sfield("E", "F")], forward_vector=lambda self, F, n, c: torch.linalg.cross(n, F) @ c
                          ).from_spaces({"E": V}, quadrature_order=order)
        lhs, rhs = vol.assemble_vector(scalar_data={"c": c}), bnd.assemble_vector(scalar_data={"c": c})
    close(rhs, lhs, rtol=1e-11, atol=1e-11, what="Stokes, order %d" % order)
    assert float(lhs.abs().max()) > 0.1


# catches (test 5): Green's identity int grad u . grad v - int (d_n u) v = -int lap u v broken for P2 test
# functions v (also those that do not vanish on the boundary): the normal derivative from the wrong
# cell, the inward normal, gradients of the cell behind missing the map of the cell (derivatives on
# facets), field_data not the trace of the field. (a) a quadratic u on straight meshes, order >= 3;
# (b) a linear u (lap u = 0) on curved order-2 meshes, order 4 (the boundary integrand has degree 4 on
# tetra10)
@pytest.mark.parametrize("name, case", [("tri", "a"), ("tet", "a"), ("gen-tri", "a"),
                                        ("tri6c", "b"), ("gen-tri6c", "b"), ("tet10c", "b"), ("gen-tet10c", "b")])
def test_greens_identity(name, case):
    mesh = R.fixture(name)
    D = dim(name)
    V = space(name, "Lagrange", 2)
    gen = torch.Generator().manual_seed(51)
    H = torch.randn(D, D, generator=gen, dtype=DT)
    H = H + H.T if case == "a" else torch.zeros(D, D, dtype=DT)
    a = torch.randn(D, generator=gen, dtype=DT)

    def u_fn(x):
        return 0.4 + x @ a.to(x.dtype) + 0.5 * torch.einsum("ni,ij,nj->n", x, H.to(x.dtype), x)
    lap = float(torch.diagonal(H).sum())
    u = V.interpolate(u_fn)
    order = 3 if case == "a" else 4
    vol = volume_class([R.sfield("u", "v")], forward=lambda self, u, v: u * v).from_spaces(
        {"u": V}, quadrature_order=order)
    bnd = facet_class([R.sfield("u", "v")], forward=lambda self, u, v: u * v).from_spaces(
        {"u": V}, quadrature_order=order)
    stiff = vol.assemble_vector(func=lambda gradv, w, gradw: gradw @ gradv, field_data={"w": (V, u)})
    flux = bnd.assemble_vector(func=lambda v, n, w, gradw: (gradw @ n) * v, field_data={"w": (V, u)})
    rhs = vol.assemble_vector(func=lambda v, lap: -lap * v, scalar_data={"lap": lap})
    close(stiff - flux, rhs, rtol=1e-10, atol=1e-10, what="Green, case %s" % case)
    assert float(flux.abs().max()) > 1e-2, "control: the boundary term matters"


# catches (test 6): E_h = interpolate(c) gives E_h^T B E_h = int |n x c|^2 over the boundary of a
# parallelotope with known faces (2-D: (c . t)^2 over a parallelogram): FxW without the right measure,
# the 2-D tangential trace with the wrong components, a normal that is not unit, facets missing
@pytest.mark.parametrize("name, sizes", [("tri", (4, 3)), ("gen-tri", None), ("tet", (2, 2, 2)), ("dyadic-tet", (1, 1, 1))])
def test_constant_tangential_traces(name, sizes):
    mesh = R.fixture(name)
    D = dim(name)
    V = space(name, "N1curl", 1)
    c = torch.tensor([0.6, -1.3, 0.45][:D], dtype=DT)
    bnd = facet_class([R.sfield("E", "F")], forward=lambda self, E, F, n: (tan(n, E) * tan(n, F)).sum()).from_spaces(
        {"E": V})
    Eh = V.interpolate(lambda x: c.to(x.dtype).expand(x.shape[0], D))
    B = R.dense(bnd())
    got = Eh @ B @ Eh
    if sizes is None:                                    # the generator's rectangle: my own facet geometry
        geo = R.facet_geometry(mesh, mesh.entities.boundary_facets, R.own_facet_rule(D, 2))
        expected = (R.tangential(geo["normal"], c.expand_as(geo["normal"])) ** 2 * geo["FxW"]).sum()
    else:
        A = R.DYADIC[D][0] if name.startswith("dyadic") else R.AFFINE[D][0]
        expected = sum(m * (R.tangential(nrm, c) ** 2).sum() for m, nrm, _ in R.parallelotope_faces(A, sizes))
    close(got, expected, rtol=1e-11, atol=1e-12, what="E_h^T B E_h = int |n x c|^2")


# ======================================================================================
# derivatives on facets (section 9 item 9)
# ======================================================================================
def der_form_n1(self, E, F, curlE, curlF, n, Z):
    if E.shape[-1] == 2:
        return curlE * curlF + Z * curlE * (n[0] * F[1] - n[1] * F[0])
    return (curlE * curlF).sum() + Z * (torch.linalg.cross(n, F) * curlE).sum()


def der_form_rt(self, u, v, divu, divv, n, Z):
    return divu * divv + Z * divu * (v @ n)


def der_form_grad(self, u, v, gradu, gradv, n, Z):
    return (gradu * gradv).sum() + Z * (gradu @ n) * v


def ref_derivative_form(mesh, family, degree, V, facets, rule, Z):
    D = mesh.entities.dim
    t = R.facet_space_tables(mesh, family, degree, facets, rule)
    w, P, Dr, nrm = t["FxW"], t["value"], t["der"], t["normal"]
    if family == "N1curl":
        T = R.tangential(nrm[:, :, None, :], P)
        if D == 2:
            local = torch.einsum("fq,fqi,fqj->fij", w, Dr, Dr) + torch.einsum("fq,f,fqj,fqi->fij", w, Z, Dr, T)
        else:
            local = torch.einsum("fq,fqid,fqjd->fij", w, Dr, Dr) + torch.einsum("fq,f,fqid,fqjd->fij", w, Z, T, Dr)
    elif family == "RT":
        Pn = (P * nrm[:, :, None, :]).sum(-1)
        local = torch.einsum("fq,fqi,fqj->fij", w, Dr, Dr) + torch.einsum("fq,f,fqj,fqi->fij", w, Z, Dr, Pn)
    else:
        local = torch.einsum("fq,fqid,fqjd->fij", w, Dr, Dr) + torch.einsum("fq,f,fqjd,fqd,fqi->fij", w, Z, Dr, nrm, P)
    return R.facet_place(local, V.cell_dofs, V.cell_dofs, t["cells"], (V.n_dofs, V.n_dofs))


# catches (section 9 item 9): derivatives on facets that miss the map of the cell behind the facet --
# curlE of N1curl (2-D scalar curl~ / det J~, 3-D J~ curl~ / det J~), divu of RT (div~ / det J~), gradu
# of DG and Lagrange (J_K^{-T} grad~) -- or come from another cell, chunked and unchunked
@pytest.mark.parametrize("name, family, degree", [("tri", "N1curl", 1), ("tri6c", "N1curl", 1), ("tet", "N1curl", 1),
                                                  ("tet10c", "N1curl", 1), ("tri6c", "RT", 1), ("tet10c", "RT", 1),
                                                  ("tri", "DG", 2), ("tet10c", "DG", 1), ("gen-tri6c", "Lagrange", 2)])
def test_derivatives_on_facets(name, family, degree):
    mesh = R.fixture(name)
    D = dim(name)
    V = space(name, family, degree)
    form = {"N1curl": der_form_n1, "RT": der_form_rt}.get(family, der_form_grad)
    facets = some_boundary_facets(mesh, seed=61)
    bnd = facet_class([R.sfield("u" if family != "N1curl" else "E", "v" if family != "N1curl" else "F")],
                      forward=form).from_spaces({"u" if family != "N1curl" else "E": V}, facets=facets)
    Z = torch.rand(len(facets), generator=torch.Generator().manual_seed(62), dtype=DT) + 0.5
    ref = ref_derivative_form(mesh, family, degree, V, facets, lib_rule(bnd, D), Z)
    assert R.asymmetry(ref) > ASYM
    for bs in (-1, 3):
        close(R.dense(bnd(facet_data={"Z": Z}, batch_size=bs)), ref, what="%s derivative, batch_size %d" % (family, bs),
              **TIGHT)


# catches (section 9 item 9): field_data derivatives on facets (gradw of Lagrange and DG, curlw of N1curl
# in 2-D and 3-D, divw of RT) that are not the trace of the field from the cell behind the facet and its
# mapped derivative, chunked and unchunked: against the same form with quadrature_data from my
# reference; their shapes W.value_shape and W.derivative_shape
@pytest.mark.parametrize("name, wfam, deg", [("tri6c", "Lagrange", 2), ("tri", "N1curl", 1), ("tet10c", "N1curl", 1),
                                             ("tri6c", "RT", 1), ("tet", "RT", 1), ("tet10c", "DG", 2)])
def test_field_data_derivatives_on_facets(name, wfam, deg):
    mesh = R.fixture(name)
    D = dim(name)
    W = space(name, wfam, deg)
    V = space(name, "Lagrange", 1)
    der = W.derivative
    w = torch.randn(W.n_dofs, generator=torch.Generator().manual_seed(63), dtype=DT)
    seen = []

    def coef(dw):
        if dw.dim() == 0:
            return dw * (1.0 + 0.1 * dw)
        return (dw * torch.arange(1, dw.shape[0] + 1, dtype=dw.dtype)).sum() + 0.2 * (dw @ dw)

    def body(u, v, w, dw):
        seen.append((tuple(w.shape), tuple(dw.shape)))
        return coef(dw) * u * v + u * v * (w.sum() if w.dim() else w)
    funcs = {"gradw": lambda u, v, w, gradw: body(u, v, w, gradw),
             "curlw": lambda u, v, w, curlw: body(u, v, w, curlw),
             "divw": lambda u, v, w, divw: body(u, v, w, divw)}
    facets = some_boundary_facets(mesh, seed=64)
    bnd = facet_class([R.sfield("u", "v")], forward=lambda self, u, v: u * v).from_spaces({"u": V}, facets=facets)
    t = R.facet_space_tables(mesh, wfam, deg, facets, lib_rule(bnd, D))
    wq, dq = R.facet_field(t["value"], w, W.cell_dofs, t["cells"]), R.facet_field(t["der"], w, W.cell_dofs, t["cells"])
    K_q = R.dense(bnd(func=lambda u, v, wq, dq: body(u, v, wq, dq), quadrature_data={"wq": wq, "dq": dq}))
    for bs in (-1, 2):
        K = R.dense(bnd(func=funcs[der + "w"], field_data={"w": (W, w)}, batch_size=bs))
        assert seen[-1] == (tuple(W.value_shape), tuple(W.derivative_shape)), seen[-1]
        close(K, K_q, what="field_data %sw on facets, batch_size %d" % (der, bs), **TIGHT)


# ======================================================================================
# test 13: data channels
# ======================================================================================
def all_channels(self, u, v, gradu, rho, gradrho, Z, g, s, w, gradw, x, n):
    # complex data against real bases: contractions written elementwise (2.2; `@` does not promote)
    return (rho * u * v + (gradrho * gradu).sum() * v + Z * u * v + g * u * v + s * x[0] * u * v + w * u * v
            + (gradw * gradu).sum() * v + (n * gradu).sum() * v)


# catches (test 13): complex data in one channel cast to the real dtype or losing its imaginary part
# (point_data and its gradient, facet_data, quadrature_data, scalar_data, field_data and its gradient);
# the matrix is linear in the data: K(c) = K(Re c) + i K(Im c); a complex constant inside forward; the
# vector likewise
@pytest.mark.parametrize("name", ["tri6c", "tet"])
def test_complex_data_in_every_channel(name):
    mesh = R.fixture(name)
    V, W = space(name, "Lagrange", 1), space(name, "Lagrange", 2)
    facets = some_boundary_facets(mesh, seed=71)
    bnd = facet_class([R.sfield("u", "v")], forward=all_channels).from_spaces({"u": V}, facets=facets)
    F_, Q = len(facets), bnd.n_quadrature
    gen = torch.Generator().manual_seed(72)
    c = dict(rho=randn(gen, mesh.n_points, cplx=True), Z=randn(gen, F_, cplx=True), g=randn(gen, F_, Q, cplx=True),
             s=randn(gen, (), cplx=True), w=randn(gen, W.n_dofs, cplx=True))

    def call(d):
        return R.dense(bnd(point_data={"rho": d["rho"]}, facet_data={"Z": d["Z"]}, quadrature_data={"g": d["g"]},
                           scalar_data={"s": d["s"]}, field_data={"w": (W, d["w"])}))
    K = call(c)
    assert K.dtype == torch.complex128
    K_re = call({k: v.real.contiguous() for k, v in c.items()})
    K_im = call({k: v.imag.contiguous() for k, v in c.items()})
    close(K, K_re + 1j * K_im - 1j * R.dense(bnd(func=lambda u, v, gradu, n: (n * gradu).sum() * v)),
          what="complex data = real + i imaginary", **TIGHT)
    for key in c:
        one = {k: (v if k == key else v.real.contiguous()) for k, v in c.items()}
        assert float((call(one) - K_re).imag.abs().max()) > 1e-6, "imaginary part of %s lost" % key
    M = R.dense(bnd(func=lambda u, v: u * v))
    close(R.dense(bnd(func=lambda u, v: (1.0 + 2.0j) * u * v)), (1.0 + 2.0j) * M, what="complex constant", **TIGHT)

    def vec(d):
        return bnd.assemble_vector(func=lambda v, rho, gradrho, n, Z, g, w: rho * v + (gradrho * n).sum() * v + Z * v
                                   + g * v + w * v,
                                   point_data={"rho": d["rho"]}, facet_data={"Z": d["Z"]},
                                   quadrature_data={"g": d["g"]}, field_data={"w": (W, d["w"])})
    b = vec(c)
    assert b.dtype == torch.complex128
    close(b, vec({k: v.real.contiguous() for k, v in c.items()}) + 1j * vec({k: v.imag.contiguous() for k, v in c.items()}),
          what="complex vector", **TIGHT)


def per_facet_form(self, E, F, Z, g, k):
    return (Z + g * k) * (E * F).sum()


# catches (test 13, 2.1): facet_data and quadrature_data that vary from facet to facet taken in ascending
# facet order (or in the order of facet ids) when the facets are given in another order; facet_data
# t[f] and quadrature_data t[f, q] at the points asm.x; against my reference with the given order, and
# against the same data permuted together with the facets
@pytest.mark.parametrize("name", ["tri", "tet10c"])
def test_facet_and_quadrature_data_follow_the_given_order(name):
    mesh = R.fixture(name)
    D = dim(name)
    V = space(name, "N1curl", 1)
    facets = some_boundary_facets(mesh, seed=73, fraction=1)
    cls = facet_class([R.sfield("E", "F")], forward=per_facet_form)
    bnd = cls.from_spaces({"E": V}, facets=facets)
    assert torch.equal(bnd.facets.cpu(), facets), "given ids keep their order"
    gen = torch.Generator().manual_seed(74)
    Z = torch.rand(len(facets), generator=gen, dtype=DT) + 0.5
    g = torch.rand(len(facets), bnd.n_quadrature, generator=gen, dtype=DT)
    K = R.dense(bnd(facet_data={"Z": Z}, quadrature_data={"g": g}, scalar_data={"k": 0.7}))
    t = R.facet_space_tables(mesh, "N1curl", 1, facets, lib_rule(bnd, D))
    local = torch.einsum("fq,fq,fqid,fqjd->fij", t["FxW"], Z[:, None] + 0.7 * g, t["value"], t["value"])
    close(K, R.facet_place(local, V.cell_dofs, V.cell_dofs, t["cells"], (V.n_dofs, V.n_dofs)),
          what="per-facet data in the given order", **TIGHT)
    perm = torch.argsort(facets)
    sorted_bnd = cls.from_spaces({"E": V}, facets=facets[perm])
    close(R.dense(sorted_bnd(facet_data={"Z": Z[perm]}, quadrature_data={"g": g[perm]}, scalar_data={"k": 0.7})), K,
          what="ascending facets with the data permuted along", **TIGHT)
    wrong = R.dense(sorted_bnd(facet_data={"Z": Z}, quadrature_data={"g": g}, scalar_data={"k": 0.7}))
    assert float((wrong - K).abs().max()) > 1e-3, "control: the order of the data matters"


# catches (test 13): field_data on another space and on a declared field with components, on facets:
# the value [c] and gradient [c, D] of the trace from the cell behind, against quadrature_data from my
# reference, chunked and unchunked; a field_data space whose own trace evaluator is on other facets
@pytest.mark.parametrize("name", ["tri6c", "tet"])
def test_field_data_on_a_declared_field_with_components(name):
    mesh = R.fixture(name)
    D = dim(name)
    V2, V1 = space(name, "Lagrange", 2), space(name, "Lagrange", 1)
    bnd = facet_class([R.sfield("p", "q"), R.sfield("u", "v", components=D)],
                      forward=lambda self, u, v, p, q: (u * v).sum() + p * q).from_spaces({"u": V2, "p": V1})
    gen = torch.Generator().manual_seed(75)
    wv = torch.randn(V2.n_dofs, D, generator=gen, dtype=DT)
    A = torch.randn(D, D, generator=gen, dtype=DT)
    facets = mesh.entities.boundary_facets.cpu()
    t = R.facet_space_tables(mesh, "Lagrange", 2, facets, lib_rule(bnd, D))
    wq, gwq = R.facet_field(t["value"], wv, V2.cell_dofs, t["cells"]), R.facet_field(t["der"], wv, V2.cell_dofs, t["cells"])

    def form(gradu, v, w, gradw, A, p, q):
        return ((gradu @ w) * v).sum() + (A * gradw).sum() * (v.sum() * p) + p * q

    def form_q(gradu, v, wq, gwq, A, p, q):
        return form(gradu, v, wq, gwq, A, p, q)
    K_q = R.dense(bnd(func=form_q, scalar_data={"A": A}, quadrature_data={"wq": wq, "gwq": gwq}))
    assert R.asymmetry(K_q) > ASYM
    for bs in (-1, 4):
        close(R.dense(bnd(func=form, scalar_data={"A": A}, field_data={"w": ("u", wv)}, batch_size=bs)), K_q,
              what="field_data on a declared field with components, batch_size %d" % bs, **TIGHT)
    W = space(name, "RT", 1)
    ww = torch.randn(W.n_dofs, generator=gen, dtype=DT)
    tw = R.facet_space_tables(mesh, "RT", 1, facets, lib_rule(bnd, D))
    wq2 = R.facet_field(tw["value"], ww, W.cell_dofs, tw["cells"])
    K1 = R.dense(bnd(func=lambda u, v, w, p, q: (w * u).sum() * v.sum() + p * q, field_data={"w": (W, ww)}))
    K2 = R.dense(bnd(func=lambda u, v, wq, p, q: (wq * u).sum() * v.sum() + p * q, quadrature_data={"wq": wq2}))
    close(K1, K2, what="field_data on another space (RT)", **TIGHT)


def grad_rho_form(self, E, F, gradrho, rho, x, a):
    return (gradrho @ a) * (E * F).sum() + (rho - x[0]) * (E * F).sum() * 0.0


# catches (test 13, section 3): the point_data gradient formed with the sorted-frame Jacobian of an
# N1curl / RT field's trace (J~ = J_K D sigma with mesh-frame dN: wrong on every cell whose vertex order
# is not sorted), with the transposed Jacobian, or from the wrong cell: rho = x[0] must give (1, 0, 0)
# exactly and rho = b . x the gradient b, for N1curl, RT and Lagrange fields, on sheared and curved
# cells, chunked and unchunked; point data interpolated with the geometry basis (rho = x[0] equals x[0])
@pytest.mark.parametrize("name", ["tri", "tri6c", "tet", "tet10c"])
@pytest.mark.parametrize("family", ["N1curl", "RT", "Lagrange"])
def test_point_data_gradient_on_facets(name, family):
    mesh = R.fixture(name)
    D = dim(name)
    V = space(name, family, 1)
    fields = [R.sfield("E", "F")]
    bnd = facet_class(fields, forward=lambda self, E, F: (E * F).sum()).from_spaces({"E": V})
    M = R.dense(bnd(func=(lambda E, F: (E * F).sum()) if family != "Lagrange" else (lambda E, F: E * F)))
    gen = torch.Generator().manual_seed(76)
    a = torch.randn(D, generator=gen, dtype=DT)
    b = torch.randn(D, generator=gen, dtype=DT)
    x0 = mesh.points.detach().to(DT)[:, 0].clone()
    lin = mesh.points.detach().to(DT) @ b
    if family == "Lagrange":
        f_grad = lambda E, F, gradrho, a: (gradrho @ a) * E * F            # noqa: E731
        f_val = lambda E, F, rho, x: (rho - x[0]) * E * F                  # noqa: E731
    else:
        f_grad = lambda E, F, gradrho, a: (gradrho @ a) * (E * F).sum()   # noqa: E731
        f_val = lambda E, F, rho, x: (rho - x[0]) * (E * F).sum()         # noqa: E731
    for bs in (-1, 3):
        close(R.dense(bnd(func=f_grad, point_data={"rho": x0}, scalar_data={"a": a}, batch_size=bs)), a[0] * M,
              what="grad x[0] = e_0 (%s, batch_size %d)" % (family, bs), **TIGHT)
        close(R.dense(bnd(func=f_grad, point_data={"rho": lin}, scalar_data={"a": a}, batch_size=bs)), (a @ b) * M,
              what="grad (b . x) = b (%s, batch_size %d)" % (family, bs), **TIGHT)
        close(R.dense(bnd(func=f_val, point_data={"rho": x0}, batch_size=bs)), torch.zeros_like(M), atol=1e-12,
              what="rho = x[0] interpolated")
    assert float(M.abs().max()) > 1e-3


# catches (section 9 item 9, amendment 4 of unit 2): boolean facet_data and quadrature_data converted to
# floating point (torch.where on them then fails or gives other values), integer facet_data left integer
@pytest.mark.parametrize("name", ["tri6c", "tet"])
def test_boolean_and_integer_facet_data(name):
    mesh = R.fixture(name)
    V = space(name, "Lagrange", 1)
    facets = some_boundary_facets(mesh, seed=77)
    bnd = facet_class([R.sfield("u", "v")], forward=lambda self, u, v: u * v).from_spaces({"u": V}, facets=facets)
    gen = torch.Generator().manual_seed(78)
    mf = torch.rand(len(facets), generator=gen) > 0.5
    mq = torch.rand(len(facets), bnd.n_quadrature, generator=gen) > 0.5
    ids = torch.randint(0, 4, (len(facets),), generator=gen)
    seen = {}

    def f(u, v, mf, mq, ids):
        seen.update(mf=mf.dtype, mq=mq.dtype, ids=ids.dtype)
        return (torch.where(mf, 2.0, 1.0) + torch.where(mq, 0.5, 0.0) + ids) * u * v
    K = R.dense(bnd(func=f, facet_data={"mf": mf, "ids": ids}, quadrature_data={"mq": mq}))
    assert seen["mf"] == torch.bool and seen["mq"] == torch.bool and seen["ids"] == DT, seen
    coef = torch.where(mf, 2.0, 1.0).double()[:, None] + 0.5 * mq.double() + ids.double()[:, None]
    close(K, R.dense(bnd(func=lambda u, v, c: c * u * v, quadrature_data={"c": coef})), what="boolean data", **TIGHT)


# ======================================================================================
# complex_basis and the normal (section 9 item 1)
# ======================================================================================
def cb_n1(self, E, F, n, Zc):
    return torch.linalg.cross(n, F) @ (Zc @ torch.linalg.cross(n, E)) if E.shape[-1] == 3 else \
        (n[0] * F[1] - n[1] * F[0]) * Zc[0, 0] * (n[0] * E[1] - n[1] * E[0])


def plain_n1(self, E, F, n, Zc):
    if E.shape[-1] == 3:
        tE, tF = torch.linalg.cross(n, E), torch.linalg.cross(n, F)
        return (tF * (Zc * tE[None, :]).sum(-1)).sum()
    return (n[0] * F[1] - n[1] * F[0]) * Zc[0, 0] * (n[0] * E[1] - n[1] * E[0])


def cb_lagrange(self, u, v, gradu, n, c):
    return (gradu @ n) * v * c[0] + u * v * (n @ c[:n.shape[0]])


def plain_lagrange(self, u, v, gradu, n, c):
    return (gradu * n).sum() * v * c[0] + u * v * (n * c[:n.shape[0]]).sum()


# catches (section 9 item 1): with complex_basis = True a normal that reaches the integrand real
# (gradu @ n and torch.linalg.cross(n, E) then raise for complex basis arguments: measured, torch 2.14.1
# promotes neither), complex_basis ignored, a result that differs from the elementwise form; the
# attribute asm.normal and x stay real; without complex_basis n is real
@pytest.mark.parametrize("name", ["tri6c", "tet10c"])
def test_complex_basis_with_the_normal(name):
    mesh = R.fixture(name)
    D = dim(name)
    VN, VL = space(name, "N1curl", 1), space(name, "Lagrange", 1)
    gen = torch.Generator().manual_seed(81)
    Zc = randn(gen, 3, 3, cplx=True)
    c = randn(gen, 3, cplx=True)
    seen = {}

    def spy_n1(self, E, F, n, Zc):
        seen["n"], seen["E"] = n.dtype, E.dtype
        return cb_n1(self, E, F, n, Zc)
    cb = facet_class([R.sfield("E", "F")], forward=spy_n1, complex_basis=True).from_spaces({"E": VN})
    K = cb(scalar_data={"Zc": Zc})
    assert K.values.dtype == torch.complex128 and seen["n"] == torch.complex128 and seen["E"] == torch.complex128
    assert cb.normal.dtype == DT and cb.x.dtype == DT, "asm.normal and x stay real"
    plain = facet_class([R.sfield("E", "F")], forward=plain_n1).from_spaces({"E": VN})
    close(R.dense(K), R.dense(plain(scalar_data={"Zc": Zc})), what="complex_basis vs elementwise (N1curl)", **TIGHT)
    cbl = facet_class([R.sfield("u", "v")], forward=cb_lagrange, complex_basis=True).from_spaces({"u": VL})
    pl = facet_class([R.sfield("u", "v")], forward=plain_lagrange).from_spaces({"u": VL})
    close(R.dense(cbl(scalar_data={"c": c})), R.dense(pl(scalar_data={"c": c})), what="complex_basis, gradu @ n", **TIGHT)

    def spy_real(self, E, F, n):
        seen["real_n"] = n.dtype
        return (E * F).sum() * n[0]
    facet_class([R.sfield("E", "F")], forward=spy_real).from_spaces({"E": VN})()
    assert seen["real_n"] == DT, "without complex_basis n is real"


# ======================================================================================
# test 18 and section 9 item 9: errors and the probe
# ======================================================================================
def _err_form(self, u, v, gradu, gradv):
    return gradu @ gradv + u * v


# catches (2.1, test 18): a field named n (trial or test) accepted at construction -- n is the normal --,
# and the declaration errors of unit 2 (duplicate names, missing / unknown spaces, spaces on different
# meshes, components on N1curl) not raised as ValueError by the facet assembler
def test_declaration_errors():
    P = space("tri", "Lagrange", 1)
    VN = space("tri", "N1curl", 1)
    other = FS(R.fresh("tri"), "Lagrange", 1)
    SF = R.feature("SpaceField")
    for fields, spaces in (([SF("n", "v")], {"n": P}), ([SF("u", "n")], {"u": P}),
                           ([SF("E", "F"), SF("n", "m")], {"E": VN, "n": P}), ([], {}),
                           ([SF("E", "F")], {}), ([SF("E", "F")], {"E": VN, "G": P}),
                           ([SF("E", "F"), SF("p", "q")], {"E": VN, "p": other}),
                           ([SF("E", "F", components=2)], {"E": VN})):
        with pytest.raises(ValueError):
            facet_class(fields, forward=lambda self, *a: a[0]).from_spaces(spaces)


# catches (2.2, test 18): data keys n, gradn, x, gradx, a field name or a derived field name accepted in
# facet_data (or another channel), a key given in two channels, an integrand asking for gradn or an
# unknown name accepted, element_data= accepted (there is no element_data: TypeError), a derivative the
# space does not have, field_data on another mesh or under an unknown field name (KeyError), invalid
# batch_size, data of the wrong shape (facet_data [F + 1], quadrature_data [F, Q + 1]) -- ValueError
def test_call_errors():
    mesh = R.fixture("tri")
    P, VN = space("tri", "Lagrange", 1), space("tri", "N1curl", 1)
    bnd = facet_class([R.sfield("u", "v"), R.sfield("E", "F")], forward=_err_form).from_spaces({"u": P, "E": VN})
    F_, Q = int(bnd.facets.shape[0]), bnd.n_quadrature
    ok = bnd()
    assert tuple(ok.shape) == (bnd.layout.n_dofs,) * 2
    ones_f = torch.ones(F_, dtype=DT)
    for kwargs in (dict(scalar_data={"n": 1.0}), dict(facet_data={"n": ones_f}), dict(scalar_data={"gradn": 1.0}),
                   dict(quadrature_data={"gradn": torch.ones(F_, Q, dtype=DT)}), dict(facet_data={"x": ones_f}),
                   dict(facet_data={"gradx": ones_f}), dict(facet_data={"u": ones_f}), dict(facet_data={"curlE": ones_f}),
                   dict(facet_data={"gradv": ones_f}), dict(facet_data={"k": ones_f}, scalar_data={"k": 1.0}),
                   dict(point_data={"rho": torch.ones(mesh.n_points)}, facet_data={"gradrho": ones_f}),
                   dict(point_data={"n": torch.ones(mesh.n_points)})):
        with pytest.raises(ValueError):
            bnd(**kwargs)
    for func in (lambda u, v, gradn: u * v, lambda u, v, nope: u * v, lambda u, v, curlu: u * v,
                 lambda E, F, gradE: (E * F).sum(), lambda u, v, normal: u * v):
        with pytest.raises(ValueError):
            bnd(func=func)
    with pytest.raises(TypeError):
        bnd(element_data={"eps": torch.ones(mesh.entities.n_cell, dtype=DT)})
    with pytest.raises(TypeError):
        bnd.assemble_vector(func=lambda v: v, element_data={"eps": torch.ones(mesh.entities.n_cell, dtype=DT)})
    W = space("tri", "RT", 1)
    with pytest.raises(ValueError):
        bnd(field_data={"w": (FS(R.fresh("tri"), "RT", 1), torch.zeros(W.n_dofs, dtype=DT))})
    with pytest.raises(KeyError):
        bnd(field_data={"w": ("nofield", torch.zeros(P.n_dofs, dtype=DT))})
    for bs in (True, None, 0, -2, 1.5):
        with pytest.raises(ValueError):
            bnd(batch_size=bs)
    for bad in (mesh.points.long(), mesh.points > 0):              # amendment 7 of unit 2: TypeError
        with pytest.raises(TypeError):
            bnd(points=bad)
        with pytest.raises(TypeError):
            bnd.assemble_vector(func=lambda v: v, points=bad)
        with pytest.raises(TypeError):
            bnd.update_points(bad)
    for func in (3, "forward", [1]):                                # a non-callable func: ValueError
        with pytest.raises(ValueError):
            bnd(func=func)
        with pytest.raises(ValueError):
            bnd.assemble_vector(func=func)
    for kwargs in (dict(facet_data={"k": torch.ones(F_ + 1, dtype=DT)}),
                   dict(quadrature_data={"k": torch.ones(F_, Q + 1, dtype=DT)}),
                   dict(quadrature_data={"k": torch.ones(F_ + 1, Q, dtype=DT)})):
        with pytest.raises(ValueError):
            bnd(func=lambda u, v, k: k * u * v, **kwargs)


def huge_and_tiny(gradu, gradv, p, q):
    return 1e8 * (gradu @ gradv) + 1e-10 * p * p * q


# catches (test 18, 2.3 of unit 2): a probe on facets that accepts non-bilinear forms -- abs, relu, u u v,
# u v v, u v + v, a form with the normal that is not bilinear ((n . E)(n . E)(n . F)), a 0-d return
# missing, a huge valid pair hiding a tiny non-bilinear one, products across fields (u p v, the one-hot
# extraction would drop them), integrands without a trial or a test argument -- and the vector
# counterparts; or that rejects valid forms using n, forms vanishing at the probed points and forms
# scaled by 1e-11; on selections of one and of two facets as well (probe positions coincide)
@pytest.mark.parametrize("name", ["tri", "tet10c"])
def test_the_probe_on_facets(name):
    mesh = R.fixture(name)
    P1, P2, VN = space(name, "Lagrange", 1), space(name, "Lagrange", 2), space(name, "N1curl", 1)
    bf = mesh.entities.boundary_facets.cpu()
    for facets in (None, bf[:1], bf[[3, 1]]):
        two = facet_class([R.sfield("u", "v"), R.sfield("p", "q")], forward=lambda self, u, v: u * v).from_spaces(
            {"u": P1, "p": P2}, facets=facets)
        n1 = facet_class([R.sfield("E", "F")], forward=lambda self, E, F: (E * F).sum()).from_spaces(
            {"E": VN}, facets=facets)
        rejected = [(two, lambda u, v: u * u * v), (two, lambda u, v: u * v * v), (two, lambda u, v: u * v + v),
                    (two, lambda u, v: abs(u) * v), (two, lambda u, v: torch.relu(u) * v), (two, huge_and_tiny),
                    (two, lambda u, v, p: u * v + 0.5 * u * p * v), (two, lambda u, v, p, q: p * q + p * v * q),
                    (two, lambda u, n: u * n[0]), (two, lambda v, n: v * n[0]),
                    (two, lambda u, v: torch.stack([u * v, u * v])),
                    (n1, lambda E, F, n: (n @ E) * (n @ E) * (n @ F)), (n1, lambda E, F, n: (E * F).sum() + (n @ F)),
                    (n1, lambda E, F: torch.linalg.norm(E) * torch.linalg.norm(F))]
        for target, func in rejected:
            with pytest.raises(ValueError):
                target(func=func)
        for target, func in [(two, lambda v: v * v), (two, lambda v, n: v + n[0]), (two, lambda v, q: v * q),
                             (n1, lambda F, n: torch.linalg.norm(F) * n[0]), (two, lambda u, v: u * v)]:
            with pytest.raises(ValueError):
                target.assemble_vector(func=func)
        two(func=lambda u, v, gradu, n: (gradu @ n) * v + u * v * n[0])
        two(func=lambda u, v, k2: k2 * u * v, scalar_data={"k2": 0.0})
        two(func=lambda u, v, gradu, gradv: 1e-11 * (u * v + gradu @ gradv))
        two(func=lambda u, v, p, q: 1e-11 * u * v + 1e8 * p * q)
        n1(func=lambda E, F, n: (tan(n, E) * tan(n, F)).sum())
        n1.assemble_vector(func=lambda F, n: (n @ F) * 2.0)
        Z = torch.ones(int(two.facets.shape[0]), dtype=DT)
        Z[0] = 0.0
        two(func=lambda u, v, Z: Z * u * v, facet_data={"Z": Z})
        if len(Z) > 1:                  # zero on the first facet only: the middle and last ones are probed too
            with pytest.raises(ValueError):
                two(func=lambda u, v, Z: Z * u * u * v + u * v, facet_data={"Z": Z})


# catches (amendment 2 of unit 2 on facets): a verdict that ignores asm.dtype -- a form nonlinear at the
# level 1e-4 passes the single-precision tolerance and must fail the double-precision one after double()
@pytest.mark.parametrize("name", ["tri6c", "tet"])
def test_the_verdict_depends_on_the_precision(name):
    mesh = R.fresh(name)
    bnd = facet_class([R.sfield("u", "v")], forward=lambda self, u, v: u * v).from_spaces(
        {"u": FS(mesh, "Lagrange", 1)})
    slightly = lambda u, v: u * v * (1.0 + 1e-4 * u)    # noqa: E731
    bnd.float()
    assert bnd(func=slightly).values.dtype == torch.float32
    bnd.double()
    bnd.update_points(mesh.points)
    for _ in range(2):
        with pytest.raises(ValueError):
            bnd(func=slightly)


# catches (test 18, amendment 2 of unit 2): a verdict cache on facets that lets a rejected integrand
# through on a later call, or that confuses two integrands passed one after the other; the probe not
# repeated (fewer integrand calls on the second call with the same integrand)
@pytest.mark.parametrize("name", ["tri", "tet"])
def test_the_cached_verdict_on_facets(name):
    P = space(name, "Lagrange", 1)
    bnd = facet_class([R.sfield("u", "v")], forward=lambda self, u, v: u * v).from_spaces({"u": P})
    bad = lambda u, v: u * u * v           # noqa: E731
    for _ in range(3):
        with pytest.raises(ValueError):
            bnd(func=bad)
    good = lambda u, v: 2.0 * u * v        # noqa: E731
    M = R.dense(bnd())
    close(R.dense(bnd(func=good)), 2.0 * M, **TIGHT)
    other = lambda u, v: 2.0 * u * v * v   # noqa: E731
    for _ in range(2):
        with pytest.raises(ValueError):
            bnd(func=other)
    calls = []

    def counted(u, v):
        calls.append(1)
        return u * v
    counts = []
    for _ in range(3):
        calls.clear()
        bnd(func=counted)
        counts.append(len(calls))
    assert counts[1] < counts[0] and counts[2] == counts[1], counts


# catches (2.3 of unit 2): a probe that draws from the global random generator on facets
@pytest.mark.parametrize("name", ["tri", "tet10c"])
def test_the_probe_leaves_the_global_random_state(name):
    VN = space(name, "N1curl", 1)
    bnd = facet_class([R.sfield("E", "F")], forward=lambda self, E, F, n: (tan(n, E) * tan(n, F)).sum()).from_spaces(
        {"E": VN})
    torch.manual_seed(4321)
    state = torch.get_rng_state()
    bnd()
    bnd.assemble_vector(func=lambda F, n: F @ n)
    assert torch.equal(state, torch.get_rng_state())
