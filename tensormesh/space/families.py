r"""Element families of :mod:`tensormesh.space` and their registry (experimental).

A *family* is everything that is specific to one finite element: where its
degrees of freedom sit, its reference basis, how that basis is mapped to a
physical cell and the dual functionals that define interpolation. Numbering,
orientation, boundary DOFs, interpolation and evaluation are generic and
live in :class:`~tensormesh.space.FunctionSpace` and the evaluators.

The protocol is duck-typed: a family is any object with the attributes and
methods of :class:`ElementFamily`; no ``isinstance`` check is made. Families
defined elsewhere (higher-order Nédélec and Raviart–Thomas elements, test
families) make themselves known with :func:`register_family`.

Four families ship with the subpackage:

* ``"Lagrange"`` (degree >= 1; >= 3 only on triangles), continuous nodal,
  numbered on the mesh nodes like the existing assemblers;
* ``"DG"`` (degree >= 0), discontinuous nodal, the full ``P_k`` per cell;
* ``"N1curl"`` (degree 1), the lowest-order Nédélec element of the first
  kind (Whitney 1-forms), H(curl);
* ``"RT"`` (degree 1), the lowest-order Raviart–Thomas element, H(div).

**Experimental:** the interface may still change.
"""
from typing import Dict, List, Optional, Tuple

import torch

from ..element import Line, Tetrahedron, Triangle
from .tables import CPU, FLOAT64, barycentric, reference_vertices

__all__ = ["ElementFamily", "register_family", "get_family",
           "LagrangeFamily", "DGFamily", "N1curlFamily", "RTFamily"]

_SIMPLICES = (Triangle, Tetrahedron)

#: exactness degree of the Gauss rules of the edge and face moments of the
#: lowest-order N1curl and RT families. The functionals are exact integrals;
#: the rule only matters for fields outside the space and on curved cells,
#: where it integrates polynomial fields of moderate degree exactly.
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


class LagrangeFamily(ElementFamily):
    r"""Continuous nodal Lagrange elements (``"Lagrange"``, experimental).

    The basis is the nodal basis of ``cell.get_basis_fns(degree)``. The family
    is a built-in special case of :class:`~tensormesh.space.FunctionSpace`:
    it keeps the numbering of the existing assemblers (mesh nodes at degree
    1 and at the mesh order, :func:`~tensormesh.assemble.topology.lagrange_dofmap`
    otherwise) and interpolates by evaluating at its nodes, not through
    :meth:`dual`. Degrees >= 3 are not supported on tetrahedra.
    """

    name = "Lagrange"
    frame = "mesh"
    mapping = "identity"
    value_shape = ()
    derivative = "grad"

    def supports(self, cell, degree: int) -> bool:
        return cell in _SIMPLICES and degree >= 1 and (cell.dim == 2 or degree <= 2)

    def dofs_per_entity(self, cell, degree: int) -> tuple:
        _, n_interior = cell.classify_nodes(degree)
        if cell.dim == 2:
            return (1, degree - 1, n_interior)
        return (1, degree - 1, 0, n_interior)

    def tabulate(self, cell, degree: int, points: torch.Tensor) -> dict:
        return _nodal_tables(cell, degree, points)

    def dual(self, cell, degree: int) -> list:
        """The nodal functionals, for reference; :class:`FunctionSpace` does not use them."""
        slots, _ = cell.classify_nodes(degree)
        nodes = cell.get_basis(degree, FLOAT64)
        out: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [
            (torch.zeros(1, 0, dtype=FLOAT64), torch.ones(1, 1, dtype=FLOAT64))]
        if degree > 1:
            r = torch.arange(1, degree, dtype=FLOAT64)[:, None] / degree
            out.append((r, torch.eye(degree - 1, dtype=FLOAT64)))
        else:
            out.append(None)
        if cell.dim == 3:
            out.append(None)
        interior = [i for i, (kind, _, _) in enumerate(slots) if kind == "interior"]
        out.append((nodes[interior].clone(), torch.eye(len(interior), dtype=FLOAT64)) if interior else None)
        return out


class DGFamily(ElementFamily):
    r"""Discontinuous nodal elements, the full ``P_k`` per cell (``"DG"``, experimental).

    Degree ``k >= 0``. The basis is the nodal Lagrange basis on the
    reference nodes of ``cell.get_basis(k)`` and the functionals are point
    evaluations at those nodes; for ``k = 0`` the basis is the constant 1
    and the functional the value at the reference barycentre. All DOFs
    belong to the cell (mesh frame).
    """

    name = "DG"
    frame = "mesh"
    mapping = "identity"
    value_shape = ()
    derivative = "grad"

    def supports(self, cell, degree: int) -> bool:
        return cell in _SIMPLICES and degree >= 0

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
    r"""Lowest-order Nédélec elements of the first kind (``"N1curl"``, degree 1, experimental).

    Whitney 1-forms on the sorted reference cell,
    ``φ̂_(a,b) = λ_a ∇λ_b - λ_b ∇λ_a`` for reference edge ``(a, b)``,
    ``a < b``, one per edge in the order of ``cell.edge``; ``curl φ̂ = 2 ∇λ_a
    × ∇λ_b`` (the scalar ``∂_x φ_y - ∂_y φ_x`` in 2-D). The functional of an
    edge is the circulation ``∫_0^1 g · t dr`` along its canonical
    direction (lower to higher vertex id), by a Gauss rule on ``[0, 1]``.
    Covariant (H(curl)) mapping.
    """

    name = "N1curl"
    frame = "sorted"
    mapping = "covariant"
    value_shape = ("D",)
    derivative = "curl"

    def supports(self, cell, degree: int) -> bool:
        return cell in _SIMPLICES and degree == 1

    def dofs_per_entity(self, cell, degree: int) -> tuple:
        return (0, 1, 0) if cell.dim == 2 else (0, 1, 0, 0)

    def tabulate(self, cell, degree: int, points: torch.Tensor) -> dict:
        pts = torch.as_tensor(points).to(dtype=FLOAT64, device=CPU)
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
        weights, points = Line.get_quadrature(DUAL_EDGE_DEGREE, FLOAT64, CPU)
        out: list = [None] * (cell.dim + 1)
        out[1] = (points.clone(), weights.clone().reshape(1, -1, 1))
        return out


class RTFamily(ElementFamily):
    r"""Lowest-order Raviart–Thomas elements (``"RT"``, degree 1, experimental).

    On the sorted reference cell, ``φ̂_k = (-1)^k (ξ - v̂_k)`` in 2-D and
    ``(-1)^k · 2 (ξ - v̂_k)`` in 3-D, one per facet, ``k`` the opposite
    vertex, in the order of ``cell.edge`` (2-D) / ``cell.face`` (3-D). The
    sign makes the flux through each reference facet in its canonical
    orientation (``N̂_c``, section 3.1 of the design) equal to 1; the
    canonical normals of the reference facets point alternately outward and
    inward. The functional of a facet is the flux ``∫ g · N_c dr`` in its
    canonical orientation, by a Gauss rule. Contravariant (H(div)) mapping.
    """

    name = "RT"
    frame = "sorted"
    mapping = "contravariant"
    value_shape = ("D",)
    derivative = "div"

    def supports(self, cell, degree: int) -> bool:
        return cell in _SIMPLICES and degree == 1

    def dofs_per_entity(self, cell, degree: int) -> tuple:
        return (0, 1, 0) if cell.dim == 2 else (0, 0, 1, 0)

    def tabulate(self, cell, degree: int, points: torch.Tensor) -> dict:
        pts = torch.as_tensor(points).to(dtype=FLOAT64, device=CPU)
        dim, n = cell.dim, pts.shape[0]
        scale = 1.0 if dim == 2 else 2.0
        sign = torch.tensor([(-1.0) ** k for k in range(dim + 1)], dtype=FLOAT64) * scale
        value = sign[None, :, None] * (pts[:, None, :] - reference_vertices(cell)[None])   # [P, D + 1, D]
        div = (sign * dim).expand(n, dim + 1).clone()
        return {"value": value, "div": div}

    def dual(self, cell, degree: int) -> list:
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
