"""The default quadrature orders of :mod:`tensormesh.space`.

* The default rules of ``SpaceAssembler``, ``SpaceFacetAssembler``,
  ``FunctionSpace.evaluator`` and ``FunctionSpace.trace`` have only positive
  weights, for every family and degree: each default is the lowest order at
  or above ``max(1, 2 k)`` (assemblers) or ``max(2, 2 k)`` (evaluators) whose
  rule has positive weights, which skips the tetrahedron rules of orders 3
  and 4 and the triangle rules of orders 3 and 7.
* With a positive but strongly varying coefficient the default mass matrix of
  ``"N1curl"`` of degree 2 on a tetrahedron is positive definite; the order-4
  rule, still used when asked for, makes it indefinite.
* ``evaluator()`` and ``trace(facets)`` integrate products of two functions
  of the space exactly on straight cells and facets at their default orders,
  at every degree (a fixed order 2 did not above degree 1).
"""
import numpy as np
import meshio
import pytest
import torch

from tensormesh import Mesh
from tensormesh.element import Tetrahedron, Triangle
from tensormesh.mesh import structured_box
from tensormesh.space import FunctionSpace, SpaceAssembler, SpaceFacetAssembler, SpaceField, VectorMass, get_family

DT = torch.float64
FAMILIES = ("Lagrange", "DG", "N1curl", "RT")
CASES = [(D, family, k) for D in (2, 3) for family in FAMILIES for k in range(5)
         if get_family(family).supports(Triangle if D == 2 else Tetrahedron, k)]


def mesh_of(D):
    return structured_box((0.0,) * D, (1.0,) * D, cells=1)


def lowest_positive(element, q):
    """The lowest order >= q whose rule of ``element`` has only positive weights, from the rules."""
    order = q
    while not bool((element.get_quadrature(order, DT)[0] > 0).all()):
        order += 1
    return order


class Mass(SpaceAssembler):
    fields = [SpaceField(trial="u", test="v")]

    def forward(self, u, v):
        return (u * v).sum()


class FacetMass(SpaceFacetAssembler):
    fields = [SpaceField(trial="u", test="v")]

    def forward(self, u, v):
        return (u * v).sum()


def test_the_rules_with_negative_weights():
    # what the defaults skip (the rules themselves are not changed)
    negative = {cell: [q for q in range(1, 11) if not bool((cell.get_quadrature(q, DT)[0] > 0).all())]
                for cell in (Triangle, Tetrahedron)}
    assert negative == {Triangle: [3, 7], Tetrahedron: [3, 4]}


@pytest.mark.parametrize("D, family, k", CASES)
def test_default_rules_have_positive_weights(D, family, k):
    mesh = mesh_of(D)
    cell, facet = (Triangle, Triangle.get_facet_type()) if D == 2 else (Tetrahedron, Tetrahedron.get_facet_type())
    V = FunctionSpace(mesh, family, k)
    facets = mesh.entities.boundary_facets
    for obj, element, q, weights in (
            (Mass.from_spaces({"u": V}), cell, max(1, 2 * k), "JxW"),
            (FacetMass.from_spaces({"u": V}), facet, max(1, 2 * k), "FxW"),
            (V.evaluator(), cell, max(2, 2 * k), "JxW"),
            (V.trace(facets), facet, max(2, 2 * k), "FxW")):
        what = f"{type(obj).__name__} of {family} {k} in {D}-D"
        assert obj.quadrature_order == lowest_positive(element, q), what
        assert bool((getattr(obj, weights) > 0).all()), f"{what}: a non-positive weight"
    if (D, k) == (3, 2):
        assert Mass.from_spaces({"u": V}).quadrature_order == V.evaluator().quadrature_order == 5


def test_default_mass_matrix_with_a_varying_coefficient_is_positive_definite():
    points = np.vstack([np.zeros((1, 3)), np.eye(3)])
    tet = Mesh(meshio.Mesh(points=points, cells=[("tetra", np.array([[0, 1, 2, 3]]))]))
    V = FunctionSpace(tet, "N1curl", 2)

    def smallest_eigenvalue(order):
        asm = VectorMass.from_spaces({"E": V}, quadrature_order=order)
        c = 1 + 10 * torch.exp(-100 * ((asm.x - 0.25) ** 2).sum(-1))      # positive, peaked inside the cell
        M = asm(quadrature_data={"c": c})
        dense = torch.zeros(M.shape, dtype=DT).index_put_((M.row_indices, M.col_indices), M.values, accumulate=True)
        return asm.quadrature_order, float(torch.linalg.eigvalsh(dense)[0])

    order, smallest = smallest_eigenvalue(None)
    assert order == 5 and smallest > 0, (order, smallest)
    order, smallest = smallest_eigenvalue(4)                               # an order given is used as given
    assert order == 4 and smallest < -0.1, (order, smallest)


def mass_tables(values, weights):
    """Per cell (facet) mass matrices sum_q w_q phi_i(x_q) . phi_j(x_q)."""
    flat = values.reshape(*values.shape[:3], -1)
    return torch.einsum("eq,eqid,eqjd->eij", weights, flat, flat)


@pytest.mark.parametrize("D, family, k", CASES)
def test_default_evaluator_and_trace_integrate_products_exactly(D, family, k):
    mesh = mesh_of(D)
    V = FunctionSpace(mesh, family, k)
    facets = mesh.entities.boundary_facets
    exact = 2 * k + 4
    ev, ev_exact = V.evaluator(), V.evaluator(exact)
    mass, reference = mass_tables(ev.basis()["value"], ev.JxW), mass_tables(ev_exact.basis()["value"], ev_exact.JxW)
    torch.testing.assert_close(mass, reference, rtol=1e-12, atol=1e-13 * float(reference.abs().max()))
    tr, tr_exact = V.trace(facets), V.trace(facets, exact)
    mass = mass_tables(tr.basis("minus")["value"], tr.FxW)
    reference = mass_tables(tr_exact.basis("minus")["value"], tr_exact.FxW)
    torch.testing.assert_close(mass, reference, rtol=1e-12, atol=1e-13 * float(reference.abs().max()))
