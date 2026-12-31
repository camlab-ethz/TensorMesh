"""Interior nodes in :meth:`tensormesh.Mesh.check_node_ordering`.

``Mesh.check_node_ordering`` checks the edge nodes of every cell of order 2 and
above. This module adds the other nodes, those that are neither vertices nor
edge nodes (the nodes on faces and inside cells, ``"interior"`` in
:meth:`tensormesh.Element.classify_nodes`): each must lie nearer to its own
expected position than to the expected position of any other such node of its
cell. The expected positions are predicted from the vertices and edge nodes of
the cell, so that curved cells pass as well as straight ones.
"""
import itertools
from functools import lru_cache
from typing import List, Optional, Tuple, Type

import torch

from .. import element as E

#: Highest order up to which ``Element.get_gmsh_permutation`` puts every node of a
#: Gmsh cell where ``Element.get_basis`` expects it (tested against the reference
#: nodes that Gmsh reports, in ``tests/mesh/test_node_ordering.py``). TensorMesh
#: does not support the Gmsh node ordering of higher orders of a shape yet.
GMSH_MAX_ORDER = {
    E.Line: 10,
    E.Triangle: 10,
    E.Quadrilateral: 3,
    E.Tetrahedron: 4,
    E.Hexahedron: 1,
    E.Prism: 1,
    E.Pyramid: 1,
}

#: entries per tensor in a batch of cells (32 MB in float64)
_CHUNK_ENTRIES = 1 << 22


def _quadratic_monomials(xi: torch.Tensor) -> torch.Tensor:
    """``[n, d]`` reference points -> ``[n, m]`` values of 1, ξ_a and ξ_a ξ_b (a <= b)."""
    d = xi.shape[1]
    cols = [torch.ones_like(xi[:, 0])] + [xi[:, a] for a in range(d)]
    cols += [xi[:, a] * xi[:, b] for a, b in itertools.combinations_with_replacement(range(d), 2)]
    return torch.stack(cols, dim=1)


@lru_cache(maxsize=None)
def interior_predictor(elem_cls: Type[E.Element], order: int) -> Optional[Tuple[List[int], torch.Tensor]]:
    r"""Slots and predicted positions of the interior nodes of an order-``order`` cell.

    Returns ``(inner, P)``: the interior slots and a float64 matrix ``P`` of
    shape ``[len(inner), n_nodes]`` such that ``P @ x`` predicts, from the
    coordinates ``x`` ``[n_nodes, D]`` of a cell's nodes, where its interior
    nodes should be. Only the vertex and edge slots of ``x`` enter: the vertex
    map (the order-1 basis of the shape), exact on a straight cell, plus the
    displacement of the vertex and edge nodes from that map, fitted in the
    least-squares sense by a polynomial of degree 2 in the reference
    coordinates (the bow of curved edges) and evaluated at the interior slots.
    The rows of ``P`` sum to 1, so a translation of the cell moves the
    prediction with it. Returns :obj:`None` for fewer than two interior nodes,
    which cannot take each other's places.
    """
    slots, _ = elem_cls.classify_nodes(order)
    inner = [i for i, (kind, _, _) in enumerate(slots) if kind == "interior"]
    if len(inner) < 2:
        return None
    outer = [i for i, (kind, _, _) in enumerate(slots) if kind != "interior"]
    ref = elem_cls.get_basis(order, torch.float64)                       # [n_nodes, d]
    phi1 = elem_cls.get_basis_fns(1, torch.float64).map(ref)            # [n_nodes, n_vertex]
    fit = _quadratic_monomials(ref[inner]) @ torch.linalg.pinv(_quadratic_monomials(ref[outer]))
    P = torch.zeros(len(inner), len(ref), dtype=torch.float64)
    P[:, outer] = fit
    P[:, : elem_cls.n_vertex] += phi1[inner] - fit @ phi1[outer]
    return inner, P


def interior_violations(points: torch.Tensor, cells: torch.Tensor,
                        elem_cls: Type[E.Element], order: int) -> Optional[torch.Tensor]:
    """``[E]`` bool: the cells with an interior node that is not nearer to its own
    predicted position than to that of every other interior node of the cell
    (a NaN counts as not nearer); :obj:`None` for fewer than two interior nodes."""
    predictor = interior_predictor(elem_cls, order)
    if predictor is None:
        return None
    inner, P = predictor
    P = P.to(points.dtype)
    other = torch.eye(len(inner), dtype=torch.bool)
    chunk = max(1, _CHUNK_ENTRIES // max(len(inner) ** 2, cells.shape[1] * points.shape[1]))
    bad = torch.empty(cells.shape[0], dtype=torch.bool)
    for start in range(0, cells.shape[0], chunk):
        x = points[cells[start:start + chunk]]                           # [e, n_nodes, D]
        x = x - x[:, :1]                                                 # accurate far from the origin
        dist = torch.cdist(x[:, inner], P @ x,
                           compute_mode="donot_use_mm_for_euclid_dist")  # [e, n_inner, n_inner]
        own = dist.diagonal(dim1=1, dim2=2)
        nearest_other = dist.masked_fill(other, float("inf")).amin(dim=2)
        bad[start:start + chunk] = ~(own < nearest_other).all(dim=1)
    return bad


def interior_error(element_type: str, elem_cls: Type[E.Element], order: int, n_bad: int, n: int) -> str:
    """Message of the ``ValueError`` for interior nodes misplaced in ``n_bad`` of ``n`` cells."""
    seen = (f"in {n_bad}/{n} cells the interior nodes (neither vertices nor edge nodes) sit at "
            f"other interior nodes' positions, while the vertices and edge nodes are in place")
    name = elem_cls.__name__
    max_order = GMSH_MAX_ORDER.get(elem_cls, 1)
    if order > max_order:
        return (f"TensorMesh does not support the Gmsh node ordering of '{element_type}' cells "
                f"(order {order}) yet: {seen}. {name}.reorder converts Gmsh's node order "
                f"correctly only up to order {max_order}, so a Gmsh mesh of these cells cannot "
                f"be loaded.")
    message = (f"'{element_type}' connectivity does not follow TensorMesh's node ordering: {seen}. "
               f"TensorMesh numbers them as {name}.get_basis({order}) does, and so does "
               f"reading a Gmsh file with reorder=True.")
    if elem_cls is E.Triangle and order >= 5:
        message += (" TensorMesh 0.3.1 and earlier put the interior nodes of Gmsh triangles of "
                    "order 5 to 10 in the wrong places, and files written with them can carry "
                    "that order: Mesh.save of a mesh read from Gmsh, and "
                    "Mesh.to_meshio(reorder=True) of a mesh in TensorMesh's node order. Read the "
                    "original Gmsh file again or generate the mesh again.")
    return message
