r"""Element families of :mod:`tensormesh.space` and their registry (experimental).

A *family* is everything that is specific to one finite element: where its
degrees of freedom sit, its reference basis, how that basis is mapped to a
physical cell and the dual functionals that define interpolation. Numbering,
orientation, boundary DOFs, interpolation and evaluation are generic and
live in :class:`~tensormesh.space.FunctionSpace` and the evaluators.

The protocol is duck-typed: a family is any object with the attributes and
methods of :class:`ElementFamily`; no ``isinstance`` check is made. Families
defined elsewhere (test families, for instance) make themselves known with
:func:`register_family`.

Four families ship with the subpackage:

* ``"Lagrange"`` (degree >= 1; at most 4 on tetrahedra), continuous nodal,
  numbered on the mesh nodes like the existing assemblers or on the
  vertices, edges, faces and cells of the mesh;
* ``"DG"`` (degree >= 0), discontinuous nodal, the full ``P_k`` per cell;
* ``"N1curl"`` (degrees 1 to 4), Nédélec elements of the first kind,
  H(curl); degree 1 is the lowest order (Whitney 1-forms);
* ``"RT"`` (degrees 1 to 4), Raviart–Thomas elements, H(div); degree 1 is
  the lowest order.

**Experimental:** the interface may still change.
"""
import math
from functools import lru_cache
from typing import Dict, List, NamedTuple, Optional, Tuple

import torch

from ..element import Line, Tetrahedron, Triangle
from . import _moments
from .tables import CPU, FLOAT64, barycentric, perms, reference_vertices

__all__ = ["ElementFamily", "register_family", "get_family",
           "LagrangeFamily", "DGFamily", "N1curlFamily", "RTFamily"]

_SIMPLICES = (Triangle, Tetrahedron)

#: the highest degree of ``"DG"`` on tetrahedra: its DOFs are the reference nodes of
#: ``Tetrahedron.get_basis``, which exist for degrees 1 to 4
MAX_DG_TETRAHEDRON_DEGREE = 4

#: the highest degree of ``"Lagrange"`` on tetrahedra, for the same reason
MAX_LAGRANGE_TETRAHEDRON_DEGREE = 4

#: exactness degree of the Gauss rules of the edge and face moments of the
#: lowest-order N1curl and RT families. The functionals are exact integrals;
#: the rule only matters for fields outside the space and on curved cells,
#: where it integrates polynomial fields of moderate degree exactly. At
#: degree ``k`` the rules have the degrees ``max(9, 2k)`` (edges) and
#: ``max(8, 2k)`` (triangles, tetrahedra).
DUAL_EDGE_DEGREE = 9
DUAL_FACE_DEGREE = 8


class ElementFamily:
    r"""Base class and description of the family protocol (experimental).

    A family is an object with the attributes and methods below.
    Subclassing is a convenience, not a requirement.

    Attributes
    ----------
    name : str
        The registry name.
    frame : str
        ``"sorted"``: the basis is defined on the sorted reference cell of
        each cell (its vertex ``a`` is the vertex with the ``a``-th smallest
        global id), which orients shared edges and faces consistently.
        ``"mesh"``: the basis is defined on the mesh reference cell; only
        families whose DOFs all sit in the cell interior are supported
        generically (DG).
    mapping : str
        ``"identity"``, ``"covariant"`` (H(curl)) or ``"contravariant"``
        (H(div)).
    value_shape : tuple
        ``()`` for scalar families, ``("D",)`` for vector families (resolved
        to the cell dimension).
    derivative : str
        ``"grad"`` (identity), ``"curl"`` (covariant) or ``"div"``
        (contravariant).

    Methods
    -------
    supports(cell, degree) -> bool
        Whether the family exists on ``cell`` (:class:`~tensormesh.Triangle`
        or :class:`~tensormesh.Tetrahedron`) at that degree.
    dofs_per_entity(cell, degree) -> tuple
        Length ``D + 1``: DOFs per vertex, edge, cell in 2-D and per vertex,
        edge, face, cell in 3-D.
    tabulate(cell, degree, points) -> dict
        ``points`` ``[P, D]`` float64 in the family's reference cell;
        returns ``{"value": [P, nb, *value_shape], derivative: [P, nb,
        *derivative_shape]}`` in float64. The ``nb`` basis functions are
        ordered by entity dimension (vertices, edges, faces, cell), within a
        dimension by the reference entity tables (``cell.vertex``,
        ``cell.edge``, ``cell.face``), within an entity by the dual
        functionals.
    dual(cell, degree) -> list
        One entry per entity dimension ``0..D``: ``None`` (no DOF there) or
        ``(points [Q_d, d], weights [k_d, Q_d, *shape])``; see
        :class:`~tensormesh.space.FunctionSpace` for the pull-backs.
    """

    name: str = ""
    frame: str = "sorted"
    mapping: str = "identity"
    value_shape: tuple = ()
    derivative: str = "grad"

    def supports(self, cell, degree: int) -> bool:
        raise NotImplementedError(f"{type(self).__name__}.supports")

    def dofs_per_entity(self, cell, degree: int) -> tuple:
        raise NotImplementedError(f"{type(self).__name__}.dofs_per_entity")

    def tabulate(self, cell, degree: int, points: torch.Tensor) -> dict:
        raise NotImplementedError(f"{type(self).__name__}.tabulate")

    def dual(self, cell, degree: int) -> list:
        raise NotImplementedError(f"{type(self).__name__}.dual")

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"


_REGISTRY: Dict[str, object] = {}


def register_family(family, replace: bool = False):
    r"""Register ``family`` under ``family.name`` (experimental).

    Parameters
    ----------
    family : object
        An object following the :class:`ElementFamily` protocol.
    replace : bool, optional
        Replace a family already registered under that name. Default
        ``False``.

    Returns
    -------
    object
        ``family``, so the function can be used on a freshly built instance.

    Raises
    ------
    ValueError
        If the name is not a non-empty string, or if it is taken and
        ``replace`` is ``False``.
    """
    name = getattr(family, "name", None)
    if not isinstance(name, str) or not name:
        raise ValueError(f"a family needs a non-empty string attribute 'name', got {name!r}")
    if name in _REGISTRY and not replace:
        raise ValueError(f"a family named {name!r} is already registered; pass replace=True to replace it")
    _REGISTRY[name] = family
    return family


def get_family(name: str):
    r"""The family registered under ``name`` (experimental).

    Raises
    ------
    KeyError
        If no family of that name is registered.
    """
    try:
        return _REGISTRY[name]
    except (KeyError, TypeError):
        raise KeyError(f"no element family named {name!r}; registered: {sorted(_REGISTRY)}") from None


# ---------------------------------------------------------------------------
# shipped families
# ---------------------------------------------------------------------------
def _nodal_tables(cell, degree: int, points: torch.Tensor) -> dict:
    """Nodal Lagrange basis on the nodes of ``cell.get_basis(degree)``; degree 0 is the constant 1."""
    pts = torch.as_tensor(points).to(dtype=FLOAT64, device=CPU)
    if degree == 0:
        n = pts.shape[0]
        return {"value": torch.ones(n, 1, dtype=FLOAT64),
                "grad": torch.zeros(n, 1, cell.dim, dtype=FLOAT64)}
    value = cell.get_basis_fns(degree, FLOAT64, CPU).map(pts)                # [P, nb]
    grad = cell.get_basis_grad_fns(degree, FLOAT64, CPU).map(pts)            # [P, D, nb]
    return {"value": value, "grad": grad.transpose(1, 2).contiguous()}


def _barycentric_gradients(cell) -> torch.Tensor:
    """``[D + 1, D]``: ``∇λ_0 = (-1, …, -1)`` and ``∇λ_a = e_{a-1}``."""
    dim = cell.dim
    return torch.cat([-torch.ones(1, dim, dtype=FLOAT64), torch.eye(dim, dtype=FLOAT64)], dim=0)


class _LagrangeLayout(NamedTuple):
    r"""Where the nodes of the ``"Lagrange"`` basis of one degree sit on the reference cell.

    Built by :func:`_lagrange_layout` from the reference nodes of
    ``cell.get_basis(degree)`` (the local slots of the basis), by their
    barycentric coordinates alone.

    Attributes
    ----------
    lattice : torch.Tensor
        ``[nb, D + 1]`` long, ``degree · λ_a`` at each node: its integer
        barycentric coordinates. A node lies in the interior of the
        sub-simplex spanned by the vertices ``a`` with ``lattice[i, a] > 0``.
    counts : tuple
        Length ``D + 1``: the nodes per vertex, edge, (face,) and cell,
        ``C(degree - 1, d)`` for dimension ``d``.
    vertex_slots : torch.Tensor
        ``[D + 1]`` long, the slot of the node at reference vertex ``a``.
    entity_slots : tuple
        One entry per dimension ``d = 1 .. D - 1``, long ``[n_local,
        len(perms(d)), counts[d]]``. Entry ``[m, c, j]`` is the slot of the
        node that is DOF ``j`` of local entity ``m`` (``cell.edge[m]``,
        ``cell.face[m]``) in the canonical frame of the entity when the
        entity's vertices in ascending global id are its local vertices
        ``loc[p[0]], loc[p[1]], …``, ``p = perms(d)[c]`` and ``loc`` the row
        of ``cell.edge`` / ``cell.face``. Its last axis is empty where
        ``counts[d] = 0``.
    cell_slots : torch.Tensor
        ``[counts[D]]`` long, the slots of the cell-interior nodes in the
        order of the reference nodes.
    canonical : tuple
        One entry per dimension ``d = 0 .. D``: ``[counts[d], d + 1]`` long,
        the integer barycentric coordinates, in the canonical frame of an
        entity of dimension ``d``, of its DOFs in their order (``d = D``: in
        the frame of the reference cell).
    """
    lattice: torch.Tensor
    counts: tuple
    vertex_slots: torch.Tensor
    entity_slots: tuple
    cell_slots: torch.Tensor
    canonical: tuple


def _interior_lattice(sub_cell, degree: int) -> List[Tuple[int, ...]]:
    """Integer barycentric coordinates of the interior nodes of ``sub_cell.get_basis(degree)``, in their order."""
    if sub_cell is Line:
        return [(degree - j, j) for j in range(1, degree)]
    nodes = sub_cell.get_basis(degree, FLOAT64)
    lattice = torch.round(barycentric(nodes) * degree).long()
    return [tuple(row) for row in lattice.tolist() if min(row) > 0]


@lru_cache()
def _lagrange_layout(cell, degree: int) -> _LagrangeLayout:
    r"""The :class:`_LagrangeLayout` of ``"Lagrange"`` of ``degree >= 1`` on ``cell`` (internal).

    The canonical order of the DOFs in an entity (vertices in ascending
    global id) is: on an edge, DOF ``j`` at ``r = (j + 1) / degree`` from its
    lower vertex; on a face (tetrahedra), the order of the interior nodes of
    ``Triangle.get_basis(degree)`` with the reference triangle's vertex ``a``
    placed at the face's ``a``-th vertex (at degree 4, DOF ``j`` is the face
    node closest to the face's ``j``-th vertex, barycentric ``(2, 1, 1) / 4``,
    ``(1, 2, 1) / 4``, ``(1, 1, 2) / 4``); in a cell, the order of the
    reference nodes (cell DOFs are not shared).

    The result is cached and shared: its tensors must not be modified. It
    is built under ``torch.inference_mode(False)``, so that the cached
    tensors are ordinary tensors also when the first use is under inference
    mode.

    Raises
    ------
    ValueError
        If the reference nodes are not on the lattice of ``degree`` (they
        are for every degree ``cell.get_basis`` supports).
    """
    with torch.inference_mode(False):
        return _build_lagrange_layout(cell, degree)


def _build_lagrange_layout(cell, degree: int) -> _LagrangeLayout:
    dim = cell.dim
    nodes = cell.get_basis(degree, FLOAT64)
    scaled = barycentric(nodes) * degree
    lattice = torch.round(scaled).long()
    if not torch.allclose(scaled, lattice.to(FLOAT64), rtol=0.0, atol=1e-8) or bool((lattice.sum(1) != degree).any()):
        raise ValueError(f"the degree-{degree} nodes of {cell.__name__} are not on the lattice of degree {degree}")
    rows = [tuple(row) for row in lattice.tolist()]
    slot = {row: i for i, row in enumerate(rows)}
    support = [tuple(a for a in range(dim + 1) if row[a] > 0) for row in rows]
    # nodes per entity: those of each dimension over the C(D + 1, d + 1) local entities of that dimension
    counts = tuple(sum(1 for s in support if len(s) == d + 1) // math.comb(dim + 1, d + 1)
                   for d in range(dim + 1))
    vertex_slots = torch.tensor([slot[tuple(degree if b == a else 0 for b in range(dim + 1))]
                                 for a in range(dim + 1)], dtype=torch.long)
    sub_cells = (None, Line, Triangle)
    canonical = [[(degree,)]]
    entity_slots = []
    for d in range(1, dim):
        order = _interior_lattice(sub_cells[d], degree)
        canonical.append(order)
        local = cell.edge.tolist() if d == 1 else [list(face) for face in cell.face]
        table = torch.empty(len(local), len(perms(d)), len(order), dtype=torch.long)
        for m, loc in enumerate(local):
            for c, p in enumerate(perms(d)):
                for j, t in enumerate(order):
                    # canonical vertex a is local vertex loc[p[a]] and carries the coordinate t[a]
                    row = [0] * (dim + 1)
                    for a in range(d + 1):
                        row[loc[p[a]]] = t[a]
                    table[m, c, j] = slot[tuple(row)]
        entity_slots.append(table)
    cell_slots = [i for i, s in enumerate(support) if len(s) == dim + 1]
    canonical.append([rows[i] for i in cell_slots])
    assert all(len(order) == counts[d] for d, order in enumerate(canonical)), "inconsistent Lagrange layout"
    return _LagrangeLayout(
        lattice=lattice, counts=counts, vertex_slots=vertex_slots, entity_slots=tuple(entity_slots),
        cell_slots=torch.tensor(cell_slots, dtype=torch.long),
        canonical=tuple(torch.tensor(order, dtype=torch.long).reshape(len(order), d + 1)
                        for d, order in enumerate(canonical)))


class LagrangeFamily(ElementFamily):
    r"""Continuous nodal Lagrange elements (``"Lagrange"``, experimental).

    Degree ``k >= 1`` on triangles, ``1 <= k <= 4`` on tetrahedra (the
    reference nodes of ``Tetrahedron.get_basis`` exist up to degree 4). The
    basis is the nodal basis of ``cell.get_basis_fns(degree)``. The family
    is a built-in special case of :class:`~tensormesh.space.FunctionSpace`:
    it keeps the numbering of the existing assemblers (mesh nodes at degree
    1 and at the mesh order; vertices, edges and cells in the layout of
    :func:`~tensormesh.assemble.topology.lagrange_dofmap` otherwise, with the
    faces of a tetrahedral mesh between edges and cells) and interpolates by
    evaluating at its nodes, not through :meth:`dual`.

    *DOFs.* One per vertex, ``k - 1`` per edge, ``(k - 1)(k - 2) / 2`` per
    face of a tetrahedron and per triangle, ``(k - 1)(k - 2)(k - 3) / 6``
    per tetrahedron, at the nodes of the uniform lattice of degree ``k``.
    The DOFs of an edge or face are ordered in its canonical frame (vertices
    in ascending global id), so every cell
    around it sees them in the same order whatever its local vertex order:
    edge DOFs are reversed where a cell runs along the edge backwards and
    the three face DOFs at ``k = 4`` are permuted by the orientation of the
    face in each cell.
    """

    name = "Lagrange"
    frame = "mesh"
    mapping = "identity"
    value_shape = ()
    derivative = "grad"

    def supports(self, cell, degree: int) -> bool:
        return (cell in _SIMPLICES and degree >= 1
                and (cell.dim == 2 or degree <= MAX_LAGRANGE_TETRAHEDRON_DEGREE))

    def _check(self, cell, degree: int) -> None:
        if not self.supports(cell, degree):
            raise NotImplementedError(f"family 'Lagrange' does not support degree {degree} on "
                                      f"{getattr(cell, '__name__', cell)} cells")

    def dofs_per_entity(self, cell, degree: int) -> tuple:
        self._check(cell, degree)
        return _lagrange_layout(cell, degree).counts

    def tabulate(self, cell, degree: int, points: torch.Tensor) -> dict:
        self._check(cell, degree)
        return _nodal_tables(cell, degree, points)

    def dual(self, cell, degree: int) -> list:
        """The nodal functionals in the canonical frames of the entities, for reference.

        :class:`FunctionSpace` does not use them; it evaluates at the nodes.

        Raises
        ------
        NotImplementedError
            For a degree or cell the family does not support.
        """
        self._check(cell, degree)
        layout = _lagrange_layout(cell, degree)
        nodes = cell.get_basis(degree, FLOAT64)
        out: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = []
        for d, k_d in enumerate(layout.counts):
            if k_d == 0:
                out.append(None)
            elif d == 0:
                out.append((torch.zeros(1, 0, dtype=FLOAT64), torch.ones(1, 1, dtype=FLOAT64)))
            elif d == cell.dim:
                out.append((nodes[layout.cell_slots].clone(), torch.eye(k_d, dtype=FLOAT64)))
            else:
                # the points r of the canonical d-simplex: r_j = λ_j for j = 1 .. d
                r = layout.canonical[d][:, 1:].to(FLOAT64) / degree
                out.append((r, torch.eye(k_d, dtype=FLOAT64)))
        return out


class DGFamily(ElementFamily):
    r"""Discontinuous nodal elements, the full ``P_k`` per cell (``"DG"``, experimental).

    Degree ``k >= 0`` on triangles, ``0 <= k <= 4`` on tetrahedra. The basis
    is the nodal Lagrange basis on the reference nodes of
    ``cell.get_basis(k)`` and the functionals are point evaluations at those
    nodes; for ``k = 0`` the basis is the constant 1 and the functional the
    value at the reference barycentre. All DOFs belong to the cell (mesh
    frame). ``Tetrahedron.get_basis`` has reference nodes up to degree 4
    only, so :meth:`supports` is ``False`` above (``FunctionSpace`` raises
    ``NotImplementedError``).
    """

    name = "DG"
    frame = "mesh"
    mapping = "identity"
    value_shape = ()
    derivative = "grad"

    def supports(self, cell, degree: int) -> bool:
        return cell in _SIMPLICES and degree >= 0 and (cell.dim == 2 or degree <= MAX_DG_TETRAHEDRON_DEGREE)

    @staticmethod
    def _nb(cell, degree: int) -> int:
        return 1 if degree == 0 else cell.get_basis(degree).shape[0]

    def dofs_per_entity(self, cell, degree: int) -> tuple:
        return (0,) * cell.dim + (self._nb(cell, degree),)

    def tabulate(self, cell, degree: int, points: torch.Tensor) -> dict:
        return _nodal_tables(cell, degree, points)

    def dual(self, cell, degree: int) -> list:
        dim = cell.dim
        if degree == 0:
            points = torch.full((1, dim), 1.0 / (dim + 1), dtype=FLOAT64)
        else:
            points = cell.get_basis(degree, FLOAT64).clone()
        return [None] * dim + [(points, torch.eye(points.shape[0], dtype=FLOAT64))]


class N1curlFamily(ElementFamily):
    r"""Nédélec elements of the first kind (``"N1curl"``, degrees 1 to 4, experimental).

    H(curl), covariant mapping, on triangles and tetrahedra. Degree ``k``
    follows Basix / DOLFINx (degree 1 is the lowest order): on the sorted
    reference cell the space is ``R_k = P_{k-1}^D ⊕ S_k``, ``S_k = {p ∈
    P̃_k^D : p(η) · η = 0}`` (``P̃_k`` the homogeneous polynomials), of
    dimension ``k (k + 2)`` on a triangle and ``k (k + 2)(k + 3) / 2`` on a
    tetrahedron (6, 20, 45, 84 for ``k = 1 … 4``). :meth:`supports` accepts
    the integers 1 to 4 (not ``True``, not ``1.0``) on triangles and
    tetrahedra; :meth:`dofs_per_entity`, :meth:`tabulate` and :meth:`dual`
    raise :class:`NotImplementedError` for everything else.

    *DOFs.* ``k`` per edge, ``k (k - 1)`` per face of a tetrahedron and per
    triangle, ``k (k - 1)(k - 2) / 2`` per tetrahedron: the moments
    ``∫ ĝ(r) · q_j(r) dr`` over the canonical parameters ``r`` of the entity
    (the unit simplex, vertices in ascending global id) of the covariant
    pull-back ``ĝ = J_e^T g``, ``J_e = ∂x/∂r``, against an orthonormal basis
    of ``P_{k-1}`` (edges), ``P_{k-2}^2`` (faces, triangles) and
    ``P_{k-3}^3`` (tetrahedra). The scalar test basis is the Gram–Schmidt
    orthonormalisation, for ``⟨p, q⟩ = d! ∫ p q``, of the monomials ordered
    by ascending total degree and, within a degree, by the exponent tuple in
    descending lexicographic order, each function with a positive
    coefficient on its own monomial (``q_0 = 1``, ``q_1 = √3 (2r − 1)`` on an
    edge); vector test functions are ``q_s e_i``, numbered ``j = s · c + i``
    for ``c`` components. :meth:`dual` gives them as quadrature rules,
    ``Line.get_quadrature(max(9, 2k))`` on edges,
    ``Triangle.get_quadrature(max(8, 2k))`` on triangles and
    ``Tetrahedron.get_quadrature(max(8, 2k))`` on tetrahedra.

    *Basis.* Dual to the DOFs on the sorted reference cell, ordered by entity
    (edges in the order of ``cell.edge``, faces in that of ``cell.face``, then
    the cell), within an entity by ``j``. At degree 1 it is the Whitney
    1-forms in closed form, ``φ̂_(a,b) = λ_a ∇λ_b - λ_b ∇λ_a`` for reference
    edge ``(a, b)``, ``a < b``, with ``curl φ̂ = 2 ∇λ_a × ∇λ_b`` (the scalar
    ``∂_x φ_y - ∂_y φ_x`` in 2-D), and the DOF of an edge is the
    circulation ``∫_0^1 g · t dr`` along its canonical direction (lower to
    higher vertex id). Above degree 1 the basis is computed once per process
    from a spanning set of the space and the DOFs (the generalised
    Vandermonde matrix), and :meth:`tabulate` evaluates it and its curl from
    polynomial coefficients in float64.

    Notes
    -----
    *Quadrature above degree 1.* :meth:`FunctionSpace.evaluator` and
    :meth:`FunctionSpace.trace` default to ``quadrature_order = 2 k``, the
    assemblers (``SpaceAssembler``, ``SpaceFacetAssembler``) and ``WavePort``
    to ``2 · max degree``, exact for constant-coefficient mass and curl-curl
    products on straight cells. A rule with a negative weight is skipped for
    the next one with positive weights: on tetrahedra at ``k = 2`` the
    default cell rule is that of order 5 (15 points), not the order-4 rule,
    whose negative weight can make the mass matrix of a positive but varying
    coefficient indefinite. Pass a higher ``quadrature_order`` for curved
    cells or strongly varying coefficients.

    *Memory of the assemblers.* A chunk of cells holds the integrand values
    ``[E', Q, nb, nb]`` of every executed pair, so memory grows with ``Q ·
    nb²`` per cell: on a tetrahedron ``nb = 20, 45, 84`` at ``k = 2, 3, 4``,
    about 48 kB, 390 kB and 7 MB per tetrahedron in double precision with the
    default rule. On tetrahedra pass ``batch_size`` at ``k >= 2`` beyond small
    meshes.
    """

    name = "N1curl"
    frame = "sorted"
    mapping = "covariant"
    value_shape = ("D",)
    derivative = "curl"

    def supports(self, cell, degree: int) -> bool:
        return _moments.supported(cell, degree)

    def dofs_per_entity(self, cell, degree: int) -> tuple:
        return _moments.dofs_per_entity(self.name, cell, degree)    # NotImplementedError where not supported

    def tabulate(self, cell, degree: int, points: torch.Tensor) -> dict:
        if _moments.check(self.name, cell, degree) != 1:            # NotImplementedError where not supported
            return _moments.tabulate(self.name, cell, degree, points)
        pts = _moments.as_points(points)
        n = pts.shape[0]
        lam = barycentric(pts)                                   # [P, D + 1]
        grad = _barycentric_gradients(cell)                      # [D + 1, D]
        a, b = cell.edge[:, 0], cell.edge[:, 1]
        value = lam[:, a].unsqueeze(-1) * grad[b] - lam[:, b].unsqueeze(-1) * grad[a]   # [P, n_edge, D]
        if cell.dim == 3:
            curl = 2 * torch.linalg.cross(grad[a], grad[b])               # [n_edge, 3]
        else:
            curl = 2 * (grad[a, 0] * grad[b, 1] - grad[a, 1] * grad[b, 0])  # [n_edge]
        return {"value": value, "curl": curl.expand((n,) + tuple(curl.shape)).clone()}

    def dual(self, cell, degree: int) -> list:
        if _moments.check(self.name, cell, degree) != 1:            # NotImplementedError where not supported
            return _moments.dual(self.name, cell, degree)
        weights, points = Line.get_quadrature(DUAL_EDGE_DEGREE, FLOAT64, CPU)
        out: list = [None] * (cell.dim + 1)
        out[1] = (points.clone(), weights.clone().reshape(1, -1, 1))
        return out


class RTFamily(ElementFamily):
    r"""Raviart–Thomas elements (``"RT"``, degrees 1 to 4, experimental).

    H(div), contravariant mapping, on triangles and tetrahedra. Degree ``k``
    follows Basix / DOLFINx (degree 1 is the lowest order): on the sorted
    reference cell the space is ``D_k = P_{k-1}^D ⊕ η P̃_{k-1}`` (``P̃`` the
    homogeneous polynomials), of dimension ``k (k + 2)`` on a triangle and
    ``k (k + 1)(k + 3) / 2`` on a tetrahedron (4, 15, 36, 70 for ``k = 1 …
    4``). :meth:`supports` accepts the integers 1 to 4 (not ``True``, not
    ``1.0``) on triangles and tetrahedra; :meth:`dofs_per_entity`,
    :meth:`tabulate` and :meth:`dual` raise :class:`NotImplementedError` for
    everything else.

    *DOFs.* ``k`` per edge of a triangle, ``k (k + 1) / 2`` per face of a
    tetrahedron, ``k (k - 1)`` per triangle and ``k (k - 1)(k + 1) / 2`` per
    tetrahedron. On a facet they are the moments ``∫ ĝ(r) q_j(r) dr`` over its
    canonical parameters ``r`` (the unit simplex, vertices in ascending global
    id) of the flux ``ĝ = N_c · g`` through the canonical normal, ``N_c = (t_2,
    -t_1)``, ``t = ∂x/∂r``, in 2-D and ``N_c = ∂x/∂r_1 × ∂x/∂r_2`` in 3-D
    (unnormalised), against an orthonormal basis of ``P_{k-1}``; on the cell
    the moments of ``ĝ = adj(J̃) g = det(J̃) J̃^{-1} g`` against an orthonormal
    basis of ``P_{k-2}^D``. The test bases and the rules of :meth:`dual` are
    those of :class:`N1curlFamily`.

    *Basis.* Dual to the DOFs on the sorted reference cell, ordered by entity
    (facets in the order of ``cell.edge`` (2-D) / ``cell.face`` (3-D), then
    the cell), within an entity by ``j``. At degree 1 it is in closed form,
    ``φ̂_k = (-1)^k (ξ - v̂_k)`` in 2-D and ``(-1)^k · 2 (ξ - v̂_k)`` in 3-D,
    one per facet, ``k`` the opposite vertex; the sign makes the flux through
    each reference facet in its canonical orientation equal to 1 (the
    canonical normals of the reference facets point alternately outward and
    inward). Above degree 1 the basis is computed once per process from a
    spanning set of the space and the DOFs (the generalised Vandermonde
    matrix), and :meth:`tabulate` evaluates it and its divergence from
    polynomial coefficients in float64.

    Notes
    -----
    *Quadrature above degree 1.* :meth:`FunctionSpace.evaluator` and
    :meth:`FunctionSpace.trace` default to ``quadrature_order = 2 k``, the
    assemblers (``SpaceAssembler``, ``SpaceFacetAssembler``) to ``2 · max
    degree``, exact for constant-coefficient mass and div-div products on
    straight cells. A rule with a negative weight is skipped for the next one
    with positive weights: on tetrahedra at ``k = 2`` the default cell rule
    is that of order 5 (15 points), not the order-4 rule, whose negative
    weight can make the mass matrix of a positive but varying coefficient
    indefinite. Pass a higher ``quadrature_order`` for curved cells or
    strongly varying coefficients.

    *Memory of the assemblers.* A chunk of cells holds the integrand values
    ``[E', Q, nb, nb]`` of every executed pair, so memory grows with ``Q ·
    nb²`` per cell: on a tetrahedron ``nb = 15, 36, 70`` at ``k = 2, 3, 4``.
    On tetrahedra pass ``batch_size`` at ``k >= 2`` beyond small meshes.
    """

    name = "RT"
    frame = "sorted"
    mapping = "contravariant"
    value_shape = ("D",)
    derivative = "div"

    def supports(self, cell, degree: int) -> bool:
        return _moments.supported(cell, degree)

    def dofs_per_entity(self, cell, degree: int) -> tuple:
        return _moments.dofs_per_entity(self.name, cell, degree)    # NotImplementedError where not supported

    def tabulate(self, cell, degree: int, points: torch.Tensor) -> dict:
        if _moments.check(self.name, cell, degree) != 1:            # NotImplementedError where not supported
            return _moments.tabulate(self.name, cell, degree, points)
        pts = _moments.as_points(points)
        dim, n = cell.dim, pts.shape[0]
        scale = 1.0 if dim == 2 else 2.0
        sign = torch.tensor([(-1.0) ** k for k in range(dim + 1)], dtype=FLOAT64) * scale
        value = sign[None, :, None] * (pts[:, None, :] - reference_vertices(cell)[None])   # [P, D + 1, D]
        div = (sign * dim).expand(n, dim + 1).clone()
        return {"value": value, "div": div}

    def dual(self, cell, degree: int) -> list:
        if _moments.check(self.name, cell, degree) != 1:            # NotImplementedError where not supported
            return _moments.dual(self.name, cell, degree)
        if cell.dim == 2:
            weights, points = Line.get_quadrature(DUAL_EDGE_DEGREE, FLOAT64, CPU)
        else:
            weights, points = Triangle.get_quadrature(DUAL_FACE_DEGREE, FLOAT64, CPU)
        out: list = [None] * (cell.dim + 1)
        out[cell.dim - 1] = (points.clone(), weights.clone().reshape(1, -1))
        return out


for _family in (LagrangeFamily(), DGFamily(), N1curlFamily(), RTFamily()):
    register_family(_family)
del _family
