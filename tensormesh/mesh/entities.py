r"""Topological entities of a simplicial mesh: vertices, edges, faces, facets.

:class:`MeshEntities` numbers the vertices, edges and faces of a triangle or
tetrahedron mesh and records which cells touch each of them, at which local
position and in which orientation. It is the topology layer of function
spaces whose degrees of freedom sit on edges, faces and cell interiors
(Nédélec, Raviart–Thomas, discontinuous Galerkin). Everything is derived
from the corner vertices of the connectivity; no coordinate is read.

The class is **experimental**: it is not part of the API reference yet, and
its interface may still change.
"""
import copy
import itertools
import weakref
from functools import lru_cache
from typing import TYPE_CHECKING, List, Optional, Tuple

import torch
import torch.nn as nn

from ..element import Tetrahedron, Triangle, element_type2element

if TYPE_CHECKING:  # mesh.py imports this module
    from .mesh import Mesh

__all__ = ["MeshEntities"]

_INT64_MAX = 2 ** 63 - 1


@lru_cache()
def _perms(dim: int) -> Tuple[Tuple[int, ...], ...]:
    """``PERMS``: the permutations of ``range(dim + 1)``, in the order of :mod:`itertools`."""
    return tuple(itertools.permutations(range(dim + 1)))


@lru_cache()
def _embeds(dim: int) -> Tuple[Tuple[int, ...], ...]:
    """``EMBEDS``: the ``dim``-permutations of ``range(dim + 1)``, in the order of :mod:`itertools`."""
    return tuple(itertools.permutations(range(dim + 1), dim))


def _encode(rows: torch.Tensor, base: int) -> torch.Tensor:
    """Integer code ``sum_j rows[..., j] * base ** (w - 1 - j)`` of the last axis (width ``w``)."""
    code = rows[..., 0]
    for j in range(1, rows.shape[-1]):
        code = code * base + rows[..., j]
    return code


def _index_table(tuples: Tuple[Tuple[int, ...], ...], base: int,
                 device: torch.device) -> torch.Tensor:
    """Lookup table from the :func:`_encode` code of a tuple to its position in ``tuples``."""
    width = len(tuples[0])
    table = torch.full((base ** width,), -1, dtype=torch.long)
    table[_encode(torch.tensor(tuples, dtype=torch.long), base)] = torch.arange(len(tuples))
    return table.to(device)


def _pack(columns: List[torch.Tensor], base: int) -> List[torch.Tensor]:
    r"""Pack integer columns into as few int64 keys as fit.

    ``columns`` hold the entries of rows in ``[0, base)``, most significant
    column first. Consecutive columns are merged into one key
    ``c_0 * base ** (k - 1) + … + c_{k-1}`` while ``base ** k - 1`` fits
    into int64, so comparing the returned keys one after the other compares
    the rows lexicographically. One key per row is the usual case; more
    keys are needed for faces once the mesh has more than 2 097 151
    vertices.
    """
    keys: List[torch.Tensor] = []
    key, width = None, 0
    for column in columns:
        if key is not None and base ** (width + 1) - 1 <= _INT64_MAX:
            key = key * base               # a new tensor: the columns are never modified
            key += column
            width += 1
        else:
            if key is not None:
                keys.append(key)
            key, width = column, 1
    keys.append(key)
    return keys


def _group(keys: List[torch.Tensor]
           ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""Group equal rows, given as packed keys (:func:`_pack`), by a stable sort.

    The rows are ordered lexicographically and the occurrences of a row keep
    their order of appearance, so the first occurrence of each group is the
    one with the lowest index. The list ``keys`` is emptied, so that keys the
    caller does not hold elsewhere are freed as soon as they are sorted.

    Returns
    -------
    order : torch.Tensor
        ``[N]``, the stable lexicographic sorting permutation.
    starts : torch.Tensor
        ``[M]``, position in ``order`` of the first occurrence of each group;
        groups are numbered in lexicographic order of their row.
    counts : torch.Tensor
        ``[M]``, the number of occurrences of each group.
    inverse : torch.Tensor
        ``[N]``, the group of each row.
    """
    n = keys[0].shape[0]
    device = keys[0].device
    if len(keys) == 1:
        key, order = torch.sort(keys.pop(), stable=True)
        new = key[1:] != key[:-1]
        del key
    else:
        # several keys: stable sorts, least significant key first
        order = torch.arange(n, device=device)
        for key in reversed(keys):
            order = order[torch.sort(key[order], stable=True).indices]
        new = torch.zeros(max(n - 1, 0), dtype=torch.bool, device=device)
        for key in keys:
            ordered = key[order]
            new |= ordered[1:] != ordered[:-1]
        keys.clear()
        del key, ordered
    new = torch.cat([torch.ones(min(n, 1), dtype=torch.bool, device=device), new])
    starts = torch.nonzero(new).reshape(-1)
    counts = torch.diff(starts, append=torch.full((1,), n, dtype=torch.long, device=device))
    group = torch.cumsum(new, dim=0)
    del new
    group -= 1
    inverse = torch.empty_like(order)
    inverse[order] = group
    return order, starts, counts, inverse


def _edge_keys(local_ids: torch.Tensor, local_edge: torch.Tensor, base: int) -> List[torch.Tensor]:
    """Packed keys of the edges of every cell, occurrence ``e * n_local_edge + j``."""
    a = local_ids[:, local_edge[:, 0]]
    b = local_ids[:, local_edge[:, 1]]
    del local_ids                          # the caller passes a temporary
    lo = torch.minimum(a, b).reshape(-1)
    hi = torch.maximum(a, b).reshape(-1)
    del a, b
    return _pack([lo, hi], base)


def _facet_keys(local_sorted: torch.Tensor, rank: torch.Tensor, keep: List[List[int]],
                base: int) -> List[torch.Tensor]:
    """Packed keys of the facets of every cell, occurrence ``e * (D + 1) + m``.

    The facet opposite the vertex of rank ``k`` consists of the sorted
    vertices at the positions ``keep[k]``; its key is computed once per cell
    and rank and then gathered with ``rank[e, m]``, without materialising
    the ``[E, D + 1, D]`` facet rows.
    """
    per_rank = [_pack([local_sorted[:, r] for r in cols], base) for cols in keep]
    keys = []
    for j in range(len(per_rank[0])):
        table = torch.stack([packed[j] for packed in per_rank], dim=1)    # [E, D + 1]
        keys.append(table.gather(1, rank).reshape(-1))
    return keys


def _edges_3d(corners: torch.Tensor, vertex_g2l: torch.Tensor, local_edge: torch.Tensor,
              base: int) -> Tuple[torch.Tensor, ...]:
    """``edges``, ``cell_edges``, ``edge_cell``, ``edge_local`` of a tetrahedral mesh."""
    n_cell, n_le = corners.shape[0], local_edge.shape[0]
    order, starts, counts, inverse = _group(_edge_keys(vertex_g2l[corners], local_edge, base))
    first = order[starts]                                   # lowest cell of each edge
    del order, starts, counts
    cells = torch.div(first, n_le, rounding_mode="floor")
    local = first - cells * n_le
    del first
    a = corners[cells, local_edge[local, 0]]
    b = corners[cells, local_edge[local, 1]]
    edges = torch.stack([torch.minimum(a, b), torch.maximum(a, b)], dim=1)
    return edges, inverse.reshape(n_cell, n_le), cells, local


def _embed_codes(perm: torch.Tensor, keep: List[List[int]], dim: int) -> torch.Tensor:
    """``[E, D + 1]``: ``EMBEDS.index(loc)`` of the facet opposite the vertex of rank ``k``."""
    table = _index_table(_embeds(dim), dim + 1, perm.device)
    return torch.stack([table[_encode(perm[:, cols], dim + 1)] for cols in keep], dim=1)


def _check_opposite_facets(cell) -> None:
    """Check that local facet ``m`` of ``cell`` is the facet opposite local vertex ``m``.

    Local facet ``m`` is ``Element.edge[m]`` in 2-D and ``Element.face[m]``
    in 3-D. :class:`MeshEntities` builds the facets of a cell as "every
    vertex but ``m``" and relies on the element tables agreeing.
    """
    table = torch.as_tensor(cell.edge if cell.dim == 2 else cell.face, dtype=torch.long)
    expected = [[v for v in range(cell.n_vertex) if v != m] for m in range(cell.n_vertex)]
    if torch.sort(table, dim=1).values.tolist() != expected:
        raise RuntimeError(f"{cell.__name__}: local facet m must be the facet opposite vertex m")


class MeshEntities(nn.Module):
    r"""Vertices, edges, faces and facets of a triangle or tetrahedron mesh (experimental).

    Numbers the entities of a simplicial mesh from the corner vertices of
    :meth:`tensormesh.Mesh.elements` alone, without reading a coordinate,
    and records the cells incident to each entity, the local position of
    the entity in those cells and the orientation codes that relate a cell
    to the canonical frame of the entity. Function spaces with degrees of
    freedom on edges, faces and cell interiors are numbered from these
    arrays. It is normally reached through the cached property
    :attr:`tensormesh.Mesh.entities` rather than constructed directly.

    The cached instance is a submodule of its mesh. Never assign it to an
    attribute of another :class:`torch.nn.Module`: that registers the same
    instance under two parents, and moving one of them to another device
    moves the buffers out from under the other. Reach it through
    ``mesh.entities`` and copy the index arrays you need into buffers of
    your own.

    **Experimental:** this class is not part of the API reference yet and
    its interface may still change.

    Parameters
    ----------
    mesh : tensormesh.Mesh
        A mesh whose top-dimensional cells are triangles or tetrahedra of any
        order (``"triangle"``, ``"triangle6"``, …, ``"tetra"``, ``"tetra10"``,
        …), all of one type. Only the first ``D + 1`` columns of the
        connectivity, the corner vertices, are read; lower-dimensional cell
        blocks (the boundary ``line`` blocks of gmsh meshes, say) are
        ignored. The arrays are built on the device of the connectivity.

    Attributes
    ----------
    vertices : torch.Tensor
        ``[n_vertex]``, the mesh point ids of the corner vertices, ascending.
    vertex_g2l : torch.Tensor
        ``[n_points]``, the position of each mesh point in ``vertices``;
        ``-1`` for points that are not corners (mid-edge and other
        higher-order nodes, points no cell uses).
    edges : torch.Tensor
        ``[n_edge, 2]``, the unique edges as pairs of vertex ids, ascending
        within a row, rows in lexicographic order.
    faces : torch.Tensor or None
        ``[n_face, 3]``, the unique faces as triples of vertex ids, with the
        same ordering rules; ``None`` in 2-D.
    cell_edges : torch.Tensor
        ``[n_cell, n_local_edge]``, the global edge id of each local edge,
        columns in the order of ``Element.edge`` (3 for triangles, 6 for
        tetrahedra).
    cell_faces : torch.Tensor or None
        ``[n_cell, 4]``, the global face id of each local face, columns in the
        order of ``Element.face``; ``None`` in 2-D.
    face_edges : torch.Tensor or None
        ``[n_face, 3]``, for the face ``(a, b, c)``, ``a < b < c``: the ids of
        the edges ``(b, c)``, ``(a, c)`` and ``(a, b)``, in that order;
        ``None`` in 2-D.
    cell_perm : torch.Tensor
        ``[n_cell]``, ``PERMS.index(p)`` with ``p`` the argsort of the cell's
        corner vertex ids: ``p[a]`` is the local index of the vertex with the
        ``a``-th smallest id.
    edge_cell, edge_local : torch.Tensor
        ``[n_edge]``, the incident cell with the lowest index and the local
        edge index in that cell (mesh frame, a column of ``cell_edges``).
    facets, cell_facets : torch.Tensor
        Aliases of ``edges`` and ``cell_edges`` in 2-D and of ``faces`` and
        ``cell_faces`` in 3-D (the same tensors).
    facet_cells : torch.Tensor
        ``[n_facet, 2]``, the cell on the minus and on the plus side of each
        facet. The minus side is the cell with the lower index; the plus
        side is ``-1`` on the boundary.
    facet_local : torch.Tensor
        ``[n_facet, 2]``, the local facet index of the facet in each of the two
        cells (mesh frame); ``-1`` where there is no cell.
    facet_embed : torch.Tensor
        ``[n_facet, 2]``, ``EMBEDS.index(loc)``, where ``loc[a]`` is the local
        index in the cell of the facet's ``a``-th smallest vertex; ``-1``
        where there is no cell.
    facet_sorted_local : torch.Tensor
        ``[n_facet, 2]``, the rank (``0`` to ``D``) of the vertex opposite the
        facet among the cell's vertices sorted by id; ``-1`` where there is
        no cell.
    interior_facets, boundary_facets : torch.Tensor
        The ids of the facets with two cells and with one cell, ascending.
    dim, n_vertex, n_edge, n_face, n_facet, n_cell : int
        The cell dimension ``D``, the numbers of corner vertices, edges and
        faces (``0`` in 2-D), of facets (edges in 2-D, faces in 3-D) and of
        cells.

    Raises
    ------
    NotImplementedError
        If the top-dimensional cells are not triangles or tetrahedra, or are
        of more than one type (lines, quadrilaterals, hexahedra, prisms,
        pyramids, mixed meshes).
    ValueError
        If a cell repeats a corner vertex, the connectivity references a
        point outside the mesh or has fewer columns than the cell has
        corners, or a facet is shared by more than two cells. A mesh with
        zero cells is valid: its arrays are empty, with the documented
        number of columns, and its counts are zero.

    Notes
    -----
    ``D`` is the cell dimension. ``PERMS`` is
    ``list(itertools.permutations(range(D + 1)))`` and ``EMBEDS`` is
    ``list(itertools.permutations(range(D + 1), D))``, both in the
    lexicographic order :mod:`itertools` produces.

    * Local facet ``m`` (``Element.edge[m]`` in 2-D, ``Element.face[m]`` in
      3-D) is the facet opposite local vertex ``m``; ``facet_local`` holds
      that index, and ``facet_sorted_local`` the rank of vertex ``m`` among
      the cell's sorted vertices.
    * The canonical frame of an entity is its vertices in ascending global
      id, the order of a row of ``edges`` or ``faces``; an edge points from
      its lower to its higher vertex.
    * The minus side of an interior facet is the cell with the lower index.
    * Entity ids depend only on the global vertex ids, never on the cell
      order or on the local vertex order within a cell.
    * All arrays are long tensors, registered as non-persistent buffers:
      they follow ``.to(device)`` and are not part of ``state_dict()``.
    * The object refers to its mesh through a weak reference, used by
      :meth:`side_set_facets` only. It never holds the mesh or its side sets
      as a submodule and does not keep the mesh alive.
    * A mesh whose entities are built still pickles (``pickle``,
      ``torch.save``, hand-over to spawned worker processes) and deep-copies,
      and the entities of the copy refer to the copy, also when a container
      holding both the mesh and its entities is copied or unpickled, in
      either order: pickling drops the weak reference, and the mesh
      re-attaches its entities when its state is restored. Deep-copied on
      their own, the entities keep referring to the original mesh; pickled
      on their own, they lose it.
    * The connectivity is treated as frozen once the entities are built.
      Nothing in the library edits ``mesh.cells`` in place; code that does
      must build a new :class:`~tensormesh.Mesh`. The entities are never
      rebuilt or invalidated.

    Examples
    --------
    .. code-block:: python

        import tensormesh

        mesh = tensormesh.Mesh.gen_cube(chara_length=0.2)
        ent = mesh.entities                      # built once, then cached
        assert ent.n_vertex - ent.n_edge + ent.n_face - ent.n_cell == 1
        minus, plus = ent.facet_cells[ent.interior_facets].T
        local = ent.facet_local[ent.interior_facets, 0]
        assert (ent.cell_facets[minus, local] == ent.interior_facets).all()
    """

    vertices: torch.Tensor
    vertex_g2l: torch.Tensor
    edges: torch.Tensor
    faces: Optional[torch.Tensor]
    cell_edges: torch.Tensor
    cell_faces: Optional[torch.Tensor]
    face_edges: Optional[torch.Tensor]
    cell_perm: torch.Tensor
    edge_cell: torch.Tensor
    edge_local: torch.Tensor
    facet_cells: torch.Tensor
    facet_local: torch.Tensor
    facet_embed: torch.Tensor
    facet_sorted_local: torch.Tensor
    interior_facets: torch.Tensor
    boundary_facets: torch.Tensor

    def __init__(self, mesh: "Mesh"):
        super().__init__()
        elements = mesh.elements()
        element_type = mesh.default_element_type
        if not isinstance(elements, torch.Tensor):
            raise NotImplementedError(
                f"MeshEntities needs one cell type per mesh, but the top-dimensional cells "
                f"of this mesh are of the types {list(element_type)}"
            )
        try:
            cell = element_type2element(element_type)
        except (KeyError, IndexError):
            cell = None
        if cell not in (Triangle, Tetrahedron):
            raise NotImplementedError(
                f"MeshEntities supports triangle and tetrahedron cells of any order "
                f"('triangle', 'triangle6', ..., 'tetra', 'tetra10', ...), but the cells "
                f"of this mesh are '{element_type}'"
            )
        self._element_type = element_type
        self._dim = cell.dim
        self._mesh_ref = weakref.ref(mesh)
        if elements.dim() != 2 or elements.shape[1] < cell.n_vertex:
            raise ValueError(
                f"'{element_type}' connectivity needs one column per corner, at least "
                f"{cell.n_vertex}, but has the shape {tuple(elements.shape)}"
            )
        self._build(elements[:, :cell.n_vertex].long(), mesh.n_points, cell)

    # ------------------------------------------------------------------ #
    # construction
    # ------------------------------------------------------------------ #
    def _build(self, corners: torch.Tensor, n_points: int, cell) -> None:
        # Intermediates are released as soon as they are dead, and no [E, D + 1, D]
        # facet rows are formed, so the peak memory stays close to the final arrays.
        dim, nv = cell.dim, cell.n_vertex
        n_cell = corners.shape[0]
        device = corners.device

        if n_cell > 0 and (int(corners.min()) < 0 or int(corners.max()) >= n_points):
            raise ValueError(f"the connectivity references points outside [0, {n_points})")
        # perm[e, a]: local index of the vertex with the a-th smallest id
        sorted_corners, perm = torch.sort(corners, dim=1)
        repeated = (sorted_corners[:, 1:] == sorted_corners[:, :-1]).any(dim=1)
        if bool(repeated.any()):
            raise ValueError(
                f"{int(repeated.sum())} of {n_cell} '{self._element_type}' cells repeat a "
                f"corner vertex (degenerate cells, e.g. cell {int(repeated.nonzero()[0, 0])})"
            )
        del repeated

        # corner vertices, ascending, and the compact renumbering of mesh points
        used = torch.zeros(n_points, dtype=torch.bool, device=device)
        used[corners.reshape(-1)] = True
        vertices = torch.nonzero(used).reshape(-1)
        del used
        n_vertex = vertices.shape[0]
        vertex_g2l = torch.full((n_points,), -1, dtype=torch.long, device=device)
        vertex_g2l[vertices] = torch.arange(n_vertex, dtype=torch.long, device=device)
        local_sorted = vertex_g2l[sorted_corners]                     # [E, nv] compact, ascending
        del sorted_corners

        # rank[e, i]: position of local vertex i among the cell's sorted vertices
        rank = torch.empty_like(perm)
        rank.scatter_(1, perm, torch.arange(nv, device=device).expand(n_cell, nv))
        cell_perm = _index_table(_perms(dim), nv, device)[_encode(perm, nv)]

        # edges of tetrahedra; in 2-D the edges are the facets
        local_edge = cell.edge.to(device)
        if dim == 3:
            edges, cell_edges, edge_cell, edge_local = _edges_3d(corners, vertex_g2l, local_edge,
                                                                 n_vertex)

        # Facets. Local facet m holds every vertex but m; sorted by id, these are the
        # sorted vertices without the one of rank[e, m], at the positions keep[rank[e, m]].
        _check_opposite_facets(cell)
        keep = [[r for r in range(nv) if r != k] for k in range(nv)]
        order, starts, counts, inverse = _group(_facet_keys(local_sorted, rank, keep, n_vertex))
        n_facet = starts.shape[0]
        if n_facet > 0 and int(counts.max()) > 2:
            raise ValueError(
                f"{int((counts > 2).sum())} facets are shared by more than two cells; "
                f"MeshEntities needs a conforming mesh in which every facet has one or two cells"
            )
        cell_facets = inverse.reshape(n_cell, nv)
        interior = counts == 2
        # occurrence e * nv + m is local facet m of cell e; the stable sort puts the
        # occurrence in the lower cell first: the minus side, then the plus side
        sides = [order[starts], order[starts[interior] + 1]]
        del order, starts, counts, inverse

        embed = _embed_codes(perm, keep, dim)                         # [E, nv], by rank
        facet_cells = torch.full((n_facet, 2), -1, dtype=torch.long, device=device)
        facet_local = torch.full_like(facet_cells, -1)
        facet_embed = torch.full_like(facet_cells, -1)
        facet_sorted_local = torch.full_like(facet_cells, -1)
        for side, rows in enumerate((slice(None), interior)):
            c = torch.div(sides[side], nv, rounding_mode="floor")
            m = sides[side] - c * nv
            sides[side] = None
            k = rank[c, m]
            facet_cells[rows, side] = c
            facet_local[rows, side] = m
            facet_sorted_local[rows, side] = k
            facet_embed[rows, side] = embed[c, k]
            del c, m, k
        del embed, rank, sides

        # facet vertices, read in the minus cell, and the edges of each face
        c0 = facet_cells[:, 0]
        sel = torch.tensor(keep, dtype=torch.long, device=device)[facet_sorted_local[:, 0]]
        facets = vertices[local_sorted[c0[:, None], sel]]             # [n_facet, D], ascending
        del local_sorted
        if dim == 3:
            loc = perm[c0[:, None], sel]          # local vertices of the face's (a, b, c)
            del sel
            pair_edge = torch.full((nv, nv), -1, dtype=torch.long, device=device)
            ids = torch.arange(local_edge.shape[0], dtype=torch.long, device=device)
            pair_edge[local_edge[:, 0], local_edge[:, 1]] = ids
            pair_edge[local_edge[:, 1], local_edge[:, 0]] = ids
            face_edges = torch.empty((n_facet, 3), dtype=torch.long, device=device)
            for column, (i, j) in enumerate(((1, 2), (0, 2), (0, 1))):
                face_edges[:, column] = cell_edges[c0, pair_edge[loc[:, i], loc[:, j]]]
            del loc
            faces, cell_faces = facets, cell_facets
        else:
            del sel
            edges, cell_edges = facets, cell_facets
            edge_cell, edge_local = facet_cells[:, 0].clone(), facet_local[:, 0].clone()
            faces = cell_faces = face_edges = None
        del perm

        buffers = dict(
            vertices=vertices, vertex_g2l=vertex_g2l,
            edges=edges, faces=faces,
            cell_edges=cell_edges, cell_faces=cell_faces, face_edges=face_edges,
            cell_perm=cell_perm, edge_cell=edge_cell, edge_local=edge_local,
            facet_cells=facet_cells, facet_local=facet_local,
            facet_embed=facet_embed, facet_sorted_local=facet_sorted_local,
            interior_facets=torch.nonzero(interior).reshape(-1),
            boundary_facets=torch.nonzero(~interior).reshape(-1),
        )
        for name, value in buffers.items():
            self.register_buffer(name, value, persistent=False)

    # ------------------------------------------------------------------ #
    # aliases and counts
    # ------------------------------------------------------------------ #
    @property
    def facets(self) -> torch.Tensor:
        """The facets: ``edges`` in 2-D, ``faces`` in 3-D (the same tensor)."""
        return self.edges if self._dim == 2 else self.faces  # type: ignore

    @property
    def cell_facets(self) -> torch.Tensor:
        """Global facet id of each local facet: ``cell_edges`` in 2-D, ``cell_faces`` in 3-D."""
        return self.cell_edges if self._dim == 2 else self.cell_faces  # type: ignore

    @property
    def dim(self) -> int:
        """Cell dimension ``D``: 2 for triangles, 3 for tetrahedra."""
        return self._dim

    @property
    def n_vertex(self) -> int:
        """Number of corner vertices, ``len(vertices)``."""
        return self.vertices.shape[0]

    @property
    def n_edge(self) -> int:
        """Number of unique edges."""
        return self.edges.shape[0]

    @property
    def n_face(self) -> int:
        """Number of unique faces; 0 in 2-D."""
        return 0 if self.faces is None else self.faces.shape[0]

    @property
    def n_facet(self) -> int:
        """Number of facets: edges in 2-D, faces in 3-D."""
        return self.facets.shape[0]

    @property
    def n_cell(self) -> int:
        """Number of cells."""
        return self.cell_perm.shape[0]

    # ------------------------------------------------------------------ #
    # queries
    # ------------------------------------------------------------------ #
    def facet_ids(self, cells, local_facets) -> torch.Tensor:
        r"""Global facet ids of ``(cell, local facet)`` pairs.

        Parameters
        ----------
        cells : torch.Tensor or array_like
            Integer cell indices, shape ``[n]``, on any device.
        local_facets : torch.Tensor or array_like
            Integer local facet indices ``0 … D`` (mesh frame, local facet
            ``m`` is opposite local vertex ``m``), the same shape as
            ``cells``, on any device.

        Returns
        -------
        torch.Tensor
            Long tensor of the shape of ``cells`` (``[n]``) on the device of
            the entities: the facet id of each pair, in the given order and
            with repeats kept.

        Raises
        ------
        ValueError
            If ``cells`` and ``local_facets`` differ in shape.
        IndexError
            If a cell or local facet index is out of range (negative indices
            included).
        TypeError
            If an argument has a non-integer dtype, also when it is empty. An
            empty Python list is accepted.
        """
        cells = self._as_index(cells, "cells")
        local_facets = self._as_index(local_facets, "local_facets")
        if cells.shape != local_facets.shape:
            raise ValueError(
                f"cells and local_facets must have the same shape, got "
                f"{tuple(cells.shape)} and {tuple(local_facets.shape)}"
            )
        if cells.numel() > 0:
            if int(cells.min()) < 0 or int(cells.max()) >= self.n_cell:
                raise IndexError(f"cell index out of range [0, {self.n_cell})")
            if int(local_facets.min()) < 0 or int(local_facets.max()) > self.dim:
                raise IndexError(f"local facet index out of range [0, {self.dim + 1})")
        return self.cell_facets[cells, local_facets]

    def side_set_facets(self, name: str) -> torch.Tensor:
        r"""The facets of the side set ``name`` of the mesh.

        Reads the ``(cell, local facet)`` pairs of ``mesh.side_sets[name]``
        for the mesh's cell type; entries for other element types (lower
        dimensional blocks) are ignored.

        Parameters
        ----------
        name : str
            A key of :attr:`tensormesh.Mesh.side_sets`.

        Returns
        -------
        torch.Tensor
            Long tensor ``[m]`` of facet ids, unique and ascending. A facet of
            an interior side set listed from both of its cells appears once.
            A side set without entries for the mesh's cell type gives an
            empty tensor.

        Raises
        ------
        KeyError
            If the mesh has no side set ``name``.
        """
        mesh = self._mesh()
        if name not in mesh.side_sets:
            raise KeyError(f"the mesh has no side set {name!r}; side sets: {list(mesh.side_sets.keys())}")
        side_set = mesh.side_sets[name]
        device = self.cell_perm.device
        if self._element_type not in side_set:
            return torch.empty(0, dtype=torch.long, device=device)
        pairs = side_set[self._element_type].to(device).reshape(-1, 2)
        return torch.unique(self.facet_ids(pairs[:, 0], pairs[:, 1]))

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    def _as_index(self, value, name: str) -> torch.Tensor:
        index = torch.as_tensor(value)
        # Tensors and NumPy arrays carry their dtype even when empty; an empty
        # Python list has none (torch makes it float32) and is accepted.
        typed = isinstance(value, torch.Tensor) or hasattr(value, "dtype")
        if (typed or index.numel() > 0) and (index.dtype == torch.bool or index.is_floating_point()
                                             or index.is_complex()):
            raise TypeError(f"{name} must hold integers, got {index.dtype}")
        return index.to(device=self.cell_perm.device, dtype=torch.long)

    def _mesh(self) -> "Mesh":
        mesh = self._mesh_ref() if self._mesh_ref is not None else None
        if mesh is None:
            raise RuntimeError(
                "this MeshEntities is not attached to a mesh: the mesh was deleted, or the "
                "entities were unpickled without it. Use mesh.entities instead."
            )
        return mesh

    def _bind(self, mesh: "Mesh") -> None:
        """Point the weak reference at ``mesh``.

        Called by :attr:`tensormesh.Mesh.entities` on every access and by
        ``Mesh.__setstate__`` after unpickling or deep-copying.
        """
        if self._mesh_ref is None or self._mesh_ref() is not mesh:
            self._mesh_ref = weakref.ref(mesh)

    def __getstate__(self):
        # A weak reference cannot be pickled; Mesh.__setstate__ re-attaches the
        # unpickled entities to the unpickled mesh.
        getstate = getattr(super(), "__getstate__", None)
        state = dict(getstate()) if getstate is not None else dict(self.__dict__)
        state["_mesh_ref"] = None
        return state

    def __deepcopy__(self, memo):
        # copy.deepcopy(mesh) puts the new mesh in ``memo`` before it copies the
        # submodules, so the copied entities can point at the copied mesh; when a
        # container is copied and the entities come first, Mesh.__setstate__
        # re-points them. Copied on their own, the entities keep referring to the
        # original mesh.
        cls = type(self)
        new = cls.__new__(cls)
        memo[id(self)] = new
        new.__setstate__(copy.deepcopy(self.__getstate__(), memo))
        mesh = self._mesh_ref() if self._mesh_ref is not None else None
        if mesh is not None:
            new._mesh_ref = weakref.ref(memo.get(id(mesh), mesh))
        return new

    def extra_repr(self) -> str:
        return (f"'{self._element_type}', n_vertex={self.n_vertex}, n_edge={self.n_edge}, "
                f"n_face={self.n_face}, n_cell={self.n_cell}")
