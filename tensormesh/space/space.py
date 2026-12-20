r"""Function spaces on triangle and tetrahedron meshes (experimental).

:class:`FunctionSpace` combines a mesh with an element family (see
:mod:`tensormesh.space.families`) and a degree. It numbers the degrees of
freedom from the entities of the mesh (:attr:`tensormesh.Mesh.entities`),
keeps the float64 reference tables of the family, interpolates functions and
builds the evaluators that turn DOF vectors into values at quadrature points.

**Experimental:** the interface may still change.
"""
import functools
import numbers
from typing import Dict, List, Optional, Tuple

import torch

from ..element import element_type2element, element_type2order
from .evaluate import SpaceEvaluator
from .families import LagrangeFamily, _lagrange_layout, get_family
from .tables import (CPU, DERIVATIVES, FLOAT64, FRAMES, MAPPINGS, adjugate, cell_tables, embed,
                     embeds, facet_tables, geometry, geometry_tables, jacobian, matvec, perms,
                     push_derivative, push_value, select_cells, to_float64)
from .trace import TraceEvaluator

__all__ = ["FunctionSpace"]


def _arange(*args) -> torch.Tensor:
    return torch.arange(*args, dtype=torch.long)


def _normal_tensors(method):
    """Run a builder of a lazy cache outside :func:`torch.inference_mode`.

    A cache first filled during a call under inference mode would otherwise
    hold inference tensors, which autograd cannot use later.
    """
    @functools.wraps(method)
    def wrapper(*args, **kwargs):
        with torch.inference_mode(False):
            return method(*args, **kwargs)
    return wrapper


def _complex_of(dtype: torch.dtype) -> torch.dtype:
    return torch.promote_types(dtype, torch.complex64)


def _check_degree(degree) -> int:
    if isinstance(degree, bool) or not isinstance(degree, numbers.Integral) or degree < 0:
        raise ValueError(f"degree must be a non-negative integer, got {degree!r}")
    return int(degree)


@functools.lru_cache()
@_normal_tensors
def _perm_lookup(d: int) -> torch.Tensor:
    """Lookup table from the base-``(d + 1)`` code of a permutation of ``range(d + 1)`` to its index in ``perms(d)``."""
    table = torch.full(((d + 1) ** (d + 1),), -1, dtype=torch.long)
    for index, p in enumerate(perms(d)):
        code = 0
        for a in p:
            code = code * (d + 1) + a
        table[code] = index
    return table


def _orientation_codes(rank: torch.Tensor) -> torch.Tensor:
    """``perms(d).index(argsort(rank))`` over the last axis: ``rank [..., d + 1]`` of distinct values.

    For the vertices of a ``d``-entity listed in a cell's local order, entry
    ``a`` of the permutation is the position in that list of the vertex with
    the ``a``-th smallest rank (the entity's canonical vertex ``a``).
    """
    d = rank.shape[-1] - 1
    p = torch.argsort(rank, dim=-1)
    code = p[..., 0]
    for a in range(1, d + 1):
        code = code * (d + 1) + p[..., a]
    return _perm_lookup(d)[code]


def _family_attributes(family, dim: int):
    """Validated ``(frame, mapping, derivative, value_shape)`` of a family on a ``dim``-cell."""
    name = getattr(family, "name", family)
    frame = getattr(family, "frame", None)
    mapping = getattr(family, "mapping", None)
    derivative = getattr(family, "derivative", None)
    if frame not in FRAMES:
        raise ValueError(f"family {name!r}: frame must be one of {FRAMES}, got {frame!r}")
    if mapping not in MAPPINGS:
        raise ValueError(f"family {name!r}: mapping must be one of {MAPPINGS}, got {mapping!r}")
    if derivative not in ("grad", "curl", "div"):
        raise ValueError(f"family {name!r}: derivative must be 'grad', 'curl' or 'div', got {derivative!r}")
    if derivative != DERIVATIVES[mapping]:
        raise NotImplementedError(
            f"family {name!r}: the {mapping} mapping goes with the derivative "
            f"{DERIVATIVES[mapping]!r}, not {derivative!r}"
        )
    try:
        value_shape = tuple(dim if s == "D" else int(s) for s in getattr(family, "value_shape", ()))
    except (TypeError, ValueError):
        raise ValueError(f"family {name!r}: value_shape must be () or ('D',), "
                         f"got {getattr(family, 'value_shape', None)!r}") from None
    if value_shape not in ((), (dim,)) or (mapping != "identity" and value_shape != (dim,)):
        raise ValueError(f"family {name!r}: value_shape {value_shape} is not supported with the "
                         f"{mapping} mapping on a {dim}-D cell")
    return frame, mapping, derivative, value_shape


def _derivative_shape(derivative: str, value_shape: tuple, dim: int) -> tuple:
    if derivative == "grad":
        return value_shape + (dim,)
    if derivative == "curl":
        return (3,) if dim == 3 else ()
    return ()


class FunctionSpace:
    r"""A finite-element space on a triangle or tetrahedron mesh (experimental).

    A plain Python object (not a :class:`torch.nn.Module`): it keeps a
    reference to the mesh, integer index tensors on the CPU and the float64
    reference tables of the family, which evaluators copy into their own
    dtype and device. The entities of the mesh are reached through
    ``mesh.entities`` and never stored.

    Parameters
    ----------
    mesh : tensormesh.Mesh
        A mesh of triangles or tetrahedra of any order, one cell type
        (``tensormesh.mesh.MeshEntities`` must support it).
    family : str or ElementFamily
        A registered family name (``"Lagrange"``, ``"DG"``, ``"N1curl"``,
        ``"RT"``, …) or an object following the protocol of
        :class:`~tensormesh.space.ElementFamily`.
    degree : int, optional
        As in Basix / DOLFINx: ``"N1curl"`` (Nédélec, first kind) and
        ``"RT"`` exist for degrees 1 to 4, degree 1 being the lowest order;
        ``"DG"`` of degree ``k >= 0`` (at most 4 on tetrahedra) is the full
        ``P_k``; ``"Lagrange"`` has degree >= 1 (at most 4 on tetrahedra).
        Default 1.

    Attributes
    ----------
    mesh : tensormesh.Mesh
    family : object
        The family object; ``family.name`` is its name.
    degree : int
    cell : type
        :class:`~tensormesh.Triangle` or :class:`~tensormesh.Tetrahedron`.
    dim : int
        The cell dimension ``D``.
    n_dofs : int
        Number of global DOFs.
    nb : int
        Number of local basis functions per cell.
    cell_dofs : torch.Tensor
        ``[E, nb]`` long, CPU: the global DOF of local basis function ``i``
        of each cell.
    value_shape : tuple
        ``()`` or ``(D,)``.
    mapping : str
        ``"identity"``, ``"covariant"`` or ``"contravariant"``.
    frame : str
        ``"sorted"`` or ``"mesh"``.
    derivative : str
        ``"grad"``, ``"curl"`` or ``"div"``.
    derivative_shape : tuple
        ``value_shape + (D,)`` for ``grad``; ``(3,)`` / ``()`` for ``curl``
        in 3-D / 2-D; ``()`` for ``div``.
    dofs_per_entity : tuple
        DOFs per vertex, edge, (face,) cell, as returned by the family.

    Raises
    ------
    KeyError
        Unknown family name.
    ValueError
        ``degree`` is not a non-negative integer, or the family object is
        malformed.
    NotImplementedError
        The family does not support the cell and degree (``"Lagrange"`` and
        ``"DG"`` of degree >= 5 on tetrahedra, ``"N1curl"`` / ``"RT"`` of
        degree 0 or above 4, …), the mesh is not a single-type
        triangle or tetrahedron mesh, or ``"Lagrange"`` on a mesh with a
        point identification (checked before ``mesh.entities`` is built).

    Notes
    -----
    *Numbering.* A family that goes through the protocol numbers its DOFs
    ``dof = offset[d] + entity_id · k_d + j``: ``d`` the entity dimension,
    ``k_d`` its DOFs per entity, ``j`` the position among the entity's dual
    functionals, ``entity_id`` the index in ``mesh.entities.vertices``,
    ``edges``, ``faces`` or the cell index; the offsets stack vertices,
    edges, faces and cells in that order. Lowest-order ``N1curl`` DOF ``e``
    belongs to edge ``e`` and lowest-order ``RT`` DOF ``f`` to facet ``f``.
    The local basis functions of a cell are ordered by entity dimension,
    within a dimension by the reference entity tables (``cell.vertex``,
    ``cell.edge``, ``cell.face``), within an entity by its dual functionals;
    for ``frame = "sorted"`` the tables are read on the sorted reference
    cell, so the DOFs of a shared edge or face are seen in the same order
    from every cell. ``"Lagrange"`` keeps the numbering of the existing
    assemblers: the mesh nodes for degree 1 on a linear mesh and for the
    mesh order, the compact corner numbering of ``mesh.entities.vertices``
    for degree 1 on a higher-order mesh, and otherwise the rule above with
    the nodes of the degree-``k`` lattice as DOFs, which is the numbering of
    ``tensormesh.assemble.topology.lagrange_dofmap`` wherever that exists
    (triangles, and tetrahedra up to degree 2). The DOFs of an edge or face
    are its lattice nodes in the canonical frame of the entity (vertices in
    ascending global id: on an edge from the lower to the higher vertex id;
    on a face the order of the interior nodes of ``Triangle.get_basis(k)``
    with the reference triangle's vertices placed at the face's, so that at
    degree 4 DOF ``j`` is the node nearest the face's ``j``-th vertex), so a
    cell that runs along an edge backwards sees its DOFs reversed, and the
    three DOFs of a face at degree 4 permuted by the orientation of the face
    in the cell; the DOFs of a cell follow the order of the reference nodes.

    *Dual functionals.* DOF ``i`` of an entity of dimension ``d >= 1`` with
    canonical parameters ``r`` (vertices in ascending global id) and
    ``J_e = ∂x/∂r`` is ``Σ_q W_d[i, q, …] · ĝ(r_q)``, with the
    entity-intrinsic pull-back ``ĝ = g`` (identity), ``J_e^T g``
    (covariant), ``N_c · g`` on facets and ``det(J̃) J̃^{-1} g`` on cells
    (contravariant). Edge and face functionals are evaluated on one incident
    cell (``edge_cell``, ``facet_cells[:, 0]``), whose geometry map follows
    curved cells. Above degree 1, ``"N1curl"`` and ``"RT"`` have several
    moments per edge, face or cell, numbered by ``j`` as above (see
    ``tensormesh.space.families.N1curlFamily`` and
    ``tensormesh.space.families.RTFamily``).

    *Periodic meshes.* On a mesh with a point identification
    (``Mesh.make_periodic``, ``Mesh.identify_points``) the entities are those
    of the quotient: an entity on a glued side carries one set of DOFs,
    shared by the cells on both sides, in the orientation of its canonical
    frame (vertices in ascending representative id), so that ``"N1curl"`` is
    tangentially and ``"RT"`` normally continuous across glued facets when
    the copies are translates; ``boundary_dofs`` sees only the facets left on
    the boundary. Interpolation evaluates edge, face and cell functionals in
    the entity's first cell and vertex functionals at the representative
    point, so a function that is not periodic is interpolated as seen from
    there. ``"Lagrange"`` is not supported on such meshes.

    *Degrees above 1.* The default quadrature orders follow the degree:
    ``max(2, 2 k)`` for :meth:`evaluator` and :meth:`trace` and ``max(1, 2 ·
    max degree)`` for the assemblers and ``WavePort``, exact for
    constant-coefficient mass and stiffness products on straight cells. A
    default whose rule has a negative weight (orders 3 and 4 on tetrahedra, 3
    and 7 on triangles) is raised to the lowest higher order whose rule has
    only positive weights, so that a mass matrix with a positive coefficient
    stays positive definite: at ``k = 2`` on tetrahedra the cell rule is that
    of order 5 (15 points), not of order 4 (11 points, one negative weight).
    Curved cells and varying coefficients may need a higher
    ``quadrature_order``. The memory of an assembly grows with ``Q · nb²``
    per cell (``nb = 20, 45, 84`` for ``"N1curl"`` on a tetrahedron at ``k =
    2, 3, 4``, about 48 kB, 390 kB and 7 MB per tetrahedron in double
    precision with the default rule): on tetrahedra pass ``batch_size`` at
    ``k >= 2`` beyond small meshes.

    Examples
    --------
    .. code-block:: python

        import torch
        from tensormesh import Mesh
        from tensormesh.space import FunctionSpace

        mesh = Mesh.gen_cube(chara_length=0.3)
        V = FunctionSpace(mesh, "N1curl", degree=1)
        a, b = torch.tensor([1.0, 0, 0]), torch.tensor([0, 0, 1.0])
        u = V.interpolate(lambda x: a + torch.linalg.cross(b.expand_as(x), x))
        ev = V.evaluator(quadrature_order=2)
        E, curlE = ev.value(u), ev.curl(u)      # [E, Q, 3], [E, Q, 3] = 2 b
    """

    def __init__(self, mesh, family, degree: int = 1):
        fam = get_family(family) if isinstance(family, str) else family
        degree = _check_degree(degree)
        if isinstance(fam, LagrangeFamily) and getattr(mesh, "periodic_image", None) is not None:
            # checked before mesh.entities, which would freeze the connectivity of the mesh
            raise NotImplementedError(
                "'Lagrange' spaces on a mesh with a point identification (Mesh.identify_points, "
                "Mesh.make_periodic) are not supported: their DOFs are numbered from the mesh nodes, not "
                "from the entities of the quotient; use a family numbered through the entities ('DG', "
                "'N1curl', 'RT', ...)"
            )
        entities = mesh.entities                    # NotImplementedError for unsupported meshes
        element_type = mesh.default_element_type
        cell = element_type2element(element_type)
        dim = cell.dim

        self.mesh = mesh
        self.family = fam
        self.degree = degree
        self.cell = cell
        self.dim = dim
        self.element_type = element_type
        self.mesh_order = element_type2order[element_type]
        self.frame, self.mapping, self.derivative, self.value_shape = _family_attributes(fam, dim)
        self.derivative_shape = _derivative_shape(self.derivative, self.value_shape, dim)
        if not fam.supports(cell, degree):
            raise NotImplementedError(
                f"family {getattr(fam, 'name', fam)!r} does not support degree {degree} on "
                f"{cell.__name__} cells"
            )
        self.dofs_per_entity = self._check_dofs_per_entity(fam.dofs_per_entity(cell, degree))
        self._lagrange = isinstance(fam, LagrangeFamily)
        self._n_entity = ((entities.n_vertex, entities.n_edge)
                          + ((entities.n_face,) if dim == 3 else ()) + (entities.n_cell,))
        self._cell_perm = entities.cell_perm.detach().cpu().clone()
        if self._lagrange:
            self._number_lagrange(entities)
        else:
            self._number_generic(entities)
        self._grad_extra = len(self.value_shape) if self.derivative == "grad" else 0
        self._tables: Dict[int, Dict[str, torch.Tensor]] = {}
        self._ftables: Dict[int, Dict[str, torch.Tensor]] = {}
        self._dual_cache: Optional[list] = None
        self._groups: Dict[int, list] = {}
        self._dof_source: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

    # ------------------------------------------------------------------ #
    # numbering
    # ------------------------------------------------------------------ #
    def _check_dofs_per_entity(self, value) -> tuple:
        try:
            k = tuple(int(v) for v in value)
        except (TypeError, ValueError):
            k = None
        if k is None or len(k) != self.dim + 1 or min(k) < 0:
            raise ValueError(
                f"family {getattr(self.family, 'name', self.family)!r}: dofs_per_entity must give "
                f"{self.dim + 1} non-negative integers (vertex, edge, {'face, ' if self.dim == 3 else ''}"
                f"cell), got {value!r}"
            )
        return k

    def _corners(self) -> torch.Tensor:
        return self.mesh.elements()[:, :self.dim + 1].detach().cpu().long()

    def _number_generic(self, ent) -> None:
        dim, k = self.dim, self.dofs_per_entity
        n_cell = ent.n_cell
        if self.frame == "mesh" and any(k[:dim]):
            raise NotImplementedError(
                f"family {self.family.name!r}: a mesh-frame family must have all its DOFs in the cell "
                f"interior (dofs_per_entity = (0, ..., 0, nb)); entity DOFs need frame='sorted'"
            )
        offsets = [0]
        for k_d, n_d in zip(k[:-1], self._n_entity[:-1]):
            offsets.append(offsets[-1] + k_d * n_d)
        self._offsets = tuple(offsets)
        self.n_dofs = int(offsets[-1] + k[-1] * n_cell)
        cell = self.cell
        n_local = (cell.n_vertex, cell.n_edge) + ((len(cell.face),) if dim == 3 else ()) + (1,)
        self.nb = int(sum(a * b for a, b in zip(k, n_local)))

        def dofs(d, ids):            # [E, n] entity ids -> [E, n * k_d] DOFs
            return (offsets[d] + ids[:, :, None] * k[d] + _arange(k[d])).reshape(n_cell, ids.shape[1] * k[d])

        blocks = []
        if self.frame == "sorted":
            # p[e, a]: local (mesh-frame) index of the vertex of rank a
            p = torch.tensor(perms(dim), dtype=torch.long)[self._cell_perm]
            corners = self._corners()
            if k[0]:
                blocks.append(dofs(0, ent.vertex_g2l.detach().cpu()[corners.gather(1, p)]))
            if k[1]:
                pair = torch.full((dim + 1, dim + 1), -1, dtype=torch.long)
                edge = cell.edge
                pair[edge[:, 0], edge[:, 1]] = _arange(cell.n_edge)
                pair[edge[:, 1], edge[:, 0]] = _arange(cell.n_edge)
                # sorted edge (a, b) = cell.edge[i] is the mesh edge between p[a] and p[b]
                local = pair[p[:, edge[:, 0]], p[:, edge[:, 1]]]
                blocks.append(dofs(1, ent.cell_edges.detach().cpu().gather(1, local)))
            if dim == 3 and k[2]:
                # sorted face i is opposite sorted vertex i, i.e. opposite mesh vertex p[i]
                blocks.append(dofs(2, ent.cell_faces.detach().cpu().gather(1, p)))
        if k[dim]:
            blocks.append(dofs(dim, _arange(n_cell)[:, None]))
        self.cell_dofs = torch.cat(blocks, dim=1) if blocks else torch.zeros(n_cell, 0, dtype=torch.long)

    def _number_lagrange(self, ent) -> None:
        mesh, degree = self.mesh, self.degree
        if degree == self.mesh_order:
            self._lagrange_kind = "nodes"
            cell_dofs, n_dofs = mesh.elements().detach().cpu().long().clone(), mesh.n_points
        else:
            # degree 1 on a higher-order mesh: the compact corner numbering, the case of
            # _number_lagrange_entities without edge, face and cell DOFs
            self._lagrange_kind = "vertices" if degree == 1 else "entities"
            cell_dofs, n_dofs = self._number_lagrange_entities(ent)
        self.cell_dofs = cell_dofs.long()
        self.n_dofs = int(n_dofs)
        self.nb = int(self.cell_dofs.shape[1])

    def _number_lagrange_entities(self, ent) -> Tuple[torch.Tensor, int]:
        """``dof = offset[d] + entity_id · k_d + j`` with ``j`` in the entity's canonical frame.

        The layout of :func:`~tensormesh.assemble.topology.lagrange_dofmap`
        (vertices, edges, cells), with the faces of a tetrahedral mesh between
        edges and cells. A cell reaches the DOF ``j`` of its local edge or face
        ``m`` at the slot ``entity_slots[m, c, j]`` of the layout, ``c`` the
        orientation of the entity in the cell (the order of its vertex ids).
        """
        dim, k, n_cell = self.dim, self.dofs_per_entity, ent.n_cell
        layout = _lagrange_layout(self.cell, self.degree)
        offsets = [0]
        for k_d, n_d in zip(k[:-1], self._n_entity[:-1]):
            offsets.append(offsets[-1] + k_d * n_d)
        self._offsets = tuple(offsets)
        rank = ent.vertex_g2l.detach().cpu()[self._corners()]          # [E, D + 1], ascending in the vertex id
        cell_dofs = torch.empty(n_cell, layout.lattice.shape[0], dtype=torch.long)
        cell_dofs[:, layout.vertex_slots] = rank
        for d in range(1, dim):
            if not k[d]:
                continue
            loc, ids = self._local_entities(d, ent)                       # [n_local, d + 1], [E, n_local]
            code = _orientation_codes(rank[:, loc])                       # [E, n_local]
            slots = layout.entity_slots[d - 1][_arange(loc.shape[0])[None, :], code]       # [E, n_local, k_d]
            values = offsets[d] + ids[..., None] * k[d] + _arange(k[d])
            cell_dofs.scatter_(1, slots.flatten(1), values.flatten(1))        # flatten: n_cell may be 0
        if k[dim]:
            cell_dofs[:, layout.cell_slots] = offsets[dim] + _arange(n_cell)[:, None] * k[dim] + _arange(k[dim])
        return cell_dofs, offsets[-1] + k[dim] * n_cell

    def _local_entities(self, d: int, ent) -> Tuple[torch.Tensor, torch.Tensor]:
        """The local vertices ``[n_local, d + 1]`` of the edges (``d = 1``) or faces (``d = 2``) of the
        reference cell, in the order of ``cell.edge`` / ``cell.face``, and their global ids ``[E, n_local]``."""
        if d == 1:
            return self.cell.edge.clone(), ent.cell_edges.detach().cpu()
        return torch.tensor(self.cell.face, dtype=torch.long), ent.cell_faces.detach().cpu()

    # ------------------------------------------------------------------ #
    # entity and boundary DOFs
    # ------------------------------------------------------------------ #
    def entity_dofs(self, dim: int) -> torch.Tensor:
        r"""The DOFs of every entity of dimension ``dim``.

        Parameters
        ----------
        dim : int
            ``0 .. D``: vertices (in the order of ``mesh.entities.vertices``),
            edges, faces (3-D), cells.

        Returns
        -------
        torch.Tensor
            Long ``[n_entity, k]`` on the CPU, one row per entity, one column
            per DOF on it, in the order of the family's dual functionals in
            the entity's canonical frame (edge DOFs of Lagrange spaces run
            from the lower to the higher vertex id, face DOFs follow the
            canonical frame of the face, see the class notes). ``k = 0``
            where the family has no DOF.

        Raises
        ------
        ValueError
            If ``dim`` is not an integer in ``0 .. D``.
        """
        if isinstance(dim, bool) or not isinstance(dim, numbers.Integral) or not 0 <= dim <= self.dim:
            raise ValueError(f"dim must be an integer in 0..{self.dim}, got {dim!r}")
        dim = int(dim)
        if self._lagrange:
            return self._lagrange_entity_dofs(dim)
        k = self.dofs_per_entity[dim]
        return self._offsets[dim] + _arange(self._n_entity[dim])[:, None] * k + _arange(k)[None, :]

    def _lagrange_entity_dofs(self, d: int) -> torch.Tensor:
        ent, k = self.mesh.entities, self.dofs_per_entity[d]
        if not k:                       # no DOF on the entities: no connectivity to gather
            return torch.zeros(self._n_entity[d], 0, dtype=torch.long)
        if self._lagrange_kind != "nodes":
            return self._offsets[d] + _arange(self._n_entity[d])[:, None] * k + _arange(k)[None, :]
        # mesh nodes: read the nodes of an edge or face in one incident cell, in its canonical frame
        if d == 0:
            return ent.vertices.detach().cpu().clone()[:, None]
        layout = _lagrange_layout(self.cell, self.degree)
        elements = self.mesh.elements().detach().cpu().long()
        if d == self.dim:
            return elements[:, layout.cell_slots]
        if d == 1:
            cells, local = ent.edge_cell.detach().cpu(), ent.edge_local.detach().cpu()
        else:
            cells, local = ent.facet_cells[:, 0].detach().cpu(), ent.facet_local[:, 0].detach().cpu()
        loc, _ = self._local_entities(d, ent)
        rank = ent.vertex_g2l.detach().cpu()[elements[cells[:, None], loc[local]]]       # [n, d + 1]
        slots = layout.entity_slots[d - 1][local, _orientation_codes(rank)]              # [n, k_d]
        return elements[cells[:, None], slots]

    def boundary_dofs(self, selector=None) -> torch.Tensor:
        r"""Mask of the DOFs on the closure of a set of facets.

        The selected facets, their edges (through ``face_edges`` in 3-D) and
        their vertices (through ``vertex_g2l``) are collected, and every DOF
        on one of them is marked. DOFs are never selected by testing whether
        an entity's vertices are all flagged, so an interior edge whose
        endpoints are both on the boundary is not selected.

        Parameters
        ----------
        selector : None, str, torch.Tensor, optional
            ``None``: every boundary facet (default). A string: the facets of
            the side set of that name (``mesh.entities.side_set_facets``). A
            boolean mask of length ``n_facet``, or a long tensor of facet ids;
            interior facets are allowed.

        Returns
        -------
        torch.Tensor
            Bool ``[n_dofs]`` on the CPU.

        Raises
        ------
        KeyError
            Unknown side set.
        ValueError
            A mask of the wrong length.
        IndexError
            A facet id out of range.
        TypeError
            A selector that is neither boolean nor integer.
        """
        ent = self.mesh.entities
        facets = self._select_facets(selector, ent)
        mask = torch.zeros(self.n_dofs, dtype=torch.bool)

        def mark(d, ids):                   # ids: a callable, not called when entity d holds no DOF
            if not self.dofs_per_entity[d] or not facets.numel():
                return
            mask[self.entity_dofs(d)[ids()].reshape(-1)] = True

        mark(self.dim - 1, lambda: facets)
        if self.dim == 3:
            mark(1, lambda: ent.face_edges.detach().cpu()[facets].reshape(-1))
        mark(0, lambda: ent.vertex_g2l.detach().cpu()[ent.facets.detach().cpu()[facets].reshape(-1)])
        return mask

    @staticmethod
    def _select_facets(selector, ent) -> torch.Tensor:
        n_facet = ent.n_facet
        if selector is None:
            return ent.boundary_facets.detach().cpu()
        if isinstance(selector, str):
            return ent.side_set_facets(selector).detach().cpu()
        typed = isinstance(selector, torch.Tensor) or hasattr(selector, "dtype")
        try:
            sel = torch.as_tensor(selector).detach().cpu()
        except Exception:
            raise TypeError(f"facet selector must be None, a side-set name, a boolean mask or integer facet "
                            f"ids, got {type(selector).__name__}") from None
        if sel.dtype == torch.bool:
            if sel.dim() != 1 or sel.shape[0] != n_facet:
                raise ValueError(f"a facet mask must have the shape [{n_facet}], got {tuple(sel.shape)}")
            return torch.nonzero(sel).reshape(-1)
        if sel.is_floating_point() or sel.is_complex():
            if typed or sel.numel() > 0:
                raise TypeError(f"facet selector must be a boolean mask or integer facet ids, got {sel.dtype}")
            return torch.zeros(0, dtype=torch.long)       # an empty Python list
        sel = sel.reshape(-1).long()
        if sel.numel() and (int(sel.min()) < 0 or int(sel.max()) >= n_facet):
            raise IndexError(f"facet id out of range [0, {n_facet})")
        return sel

    # ------------------------------------------------------------------ #
    # interpolation
    # ------------------------------------------------------------------ #
    def interpolate(self, fn) -> torch.Tensor:
        r"""The DOF vector of the interpolant of ``fn``.

        Parameters
        ----------
        fn : Callable
            Receives physical points ``[N, D]`` in the dtype and on the device
            of ``mesh.points`` and returns ``[N, *value_shape]``, real or
            complex.

        Returns
        -------
        torch.Tensor
            ``[n_dofs]`` on the device of ``mesh.points``, with its precision
            (``float32`` / ``float64``), complex if ``fn`` returns complex
            values.

        Notes
        -----
        ``"Lagrange"`` evaluates ``fn`` at its nodes (the mesh nodes, the
        corner vertices, or the images of the reference nodes under the
        geometry map of the first cell holding each DOF). Every other family
        applies its dual functionals (see the class notes): vertex
        functionals at the vertices, edge and face functionals on the
        canonical entity through one incident cell, cell functionals on the
        sorted (or mesh) reference cell, all with the curved geometry of the
        mesh. ``fn`` is called once per vertex set and once per group of
        entities embedded alike in their cells; on a mesh without cells it is
        called once on an empty batch ``[0, D]``, so that the dtype of the
        (empty) result still follows ``fn``.
        """
        if self._lagrange:
            return self._call(fn, self._lagrange_dof_points())
        return self._interpolate_dual(fn)

    def _call(self, fn, x: torch.Tensor) -> torch.Tensor:
        out = torch.as_tensor(fn(x))
        expected = (x.shape[0],) + self.value_shape
        if tuple(out.shape) != expected:
            raise ValueError(f"fn must return a tensor of shape [N, *value_shape] = {list(expected)}, "
                             f"got {list(out.shape)}")
        dtype = _complex_of(x.dtype) if out.is_complex() else x.dtype
        return out.to(device=x.device, dtype=dtype)

    @_normal_tensors
    def _dof_sources(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """For each Lagrange DOF, the first (lowest) cell and local slot holding it (cached)."""
        if self._dof_source is None:
            flat = self.cell_dofs.reshape(-1)
            order = torch.argsort(flat, stable=True)
            first = torch.ones(order.shape[0], dtype=torch.bool)
            first[1:] = flat[order[1:]] != flat[order[:-1]]
            position = order[first]
            assert position.shape[0] == self.n_dofs, "Lagrange DOF numbering is not dense"
            self._dof_source = (position // self.nb, position % self.nb)
        return self._dof_source

    def _lagrange_dof_points(self) -> torch.Tensor:
        points = self.mesh.points
        if self._lagrange_kind == "nodes":
            return points
        if self._lagrange_kind == "vertices":
            return points[self.mesh.entities.vertices.to(points.device)]
        cells, slots = self._dof_sources()
        nodes = self.cell.get_basis(self.degree, FLOAT64)
        values, _ = geometry_tables(self.cell, self.mesh_order, nodes)
        device = points.device
        values = values.to(dtype=points.dtype, device=device)[slots.to(device)]          # [n_dofs, n_geom]
        coords = points[self.mesh.elements().to(device)[cells.to(device)]]               # [n_dofs, n_geom, D]
        return torch.einsum("nb,nbd->nd", values, coords)

    def _pullback_shape(self, d: int) -> tuple:
        if self.mapping == "identity":
            return self.value_shape
        if self.mapping == "covariant":
            if d == 0:
                raise NotImplementedError("covariant families have no vertex DOFs")
            return (d,)
        if d == self.dim - 1:
            return ()
        if d == self.dim:
            return (self.dim,)
        raise NotImplementedError("contravariant DOFs live on facets and cells only")

    @_normal_tensors
    def _dual(self) -> list:
        if self._dual_cache is not None:
            return self._dual_cache
        name = getattr(self.family, "name", self.family)
        raw = list(self.family.dual(self.cell, self.degree))
        if len(raw) != self.dim + 1:
            raise ValueError(f"family {name!r}: dual() must return {self.dim + 1} entries, got {len(raw)}")
        out: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = []
        for d, item in enumerate(raw):
            k = self.dofs_per_entity[d]
            if k == 0:
                out.append(None)
                continue
            if item is None:
                raise ValueError(f"family {name!r}: {k} DOFs per entity of dimension {d} but dual()[{d}] is None")
            points, weights = item
            # real float64 copies: complex values are rejected, family storage is never aliased
            points = to_float64(points, f"family {name!r}: dual()[{d}] points")
            weights = to_float64(weights, f"family {name!r}: dual()[{d}] weights")
            if d == 0 and points.dim() != 2 and points.numel() == 0:
                points = points.reshape(1, 0)            # the vertex itself
            shape = self._pullback_shape(d)
            if points.dim() != 2 or points.shape[1] != d:
                raise ValueError(f"family {name!r}: dual()[{d}] points must be [Q, {d}], got {tuple(points.shape)}")
            expected = (k, points.shape[0]) + shape
            if tuple(weights.shape) != expected:
                raise ValueError(f"family {name!r}: dual()[{d}] weights must be {expected}, "
                                 f"got {tuple(weights.shape)}")
            out.append((points, weights))
        self._dual_cache = out
        return out

    @_normal_tensors
    def _embedding_groups(self, d: int) -> list:
        r"""Entities of dimension ``1 <= d <= D`` grouped by how they sit in their reference cell.

        Each group is ``(entity ids, cells, loc)``: the entities whose
        canonical vertex ``a`` is local vertex ``loc[a]`` of the given cell.
        Edges and faces are read in ``edge_cell`` / ``facet_cells[:, 0]``;
        cells in their sorted frame (``loc = PERMS[cell_perm]``) or, for
        mesh-frame families, in the mesh frame.
        """
        if d in self._groups:
            return self._groups[d]
        ent, dim = self.mesh.entities, self.dim
        if d == dim:
            ids = cells = _arange(ent.n_cell)
            if self.frame == "sorted":
                codes, table = self._cell_perm, perms(dim)
            else:
                codes, table = torch.zeros(ent.n_cell, dtype=torch.long), (tuple(range(dim + 1)),)
        elif d == dim - 1:
            ids = _arange(ent.n_facet)
            cells = ent.facet_cells[:, 0].detach().cpu()
            codes, table = ent.facet_embed[:, 0].detach().cpu(), embeds(dim)
        else:                                    # edges of a tetrahedral mesh
            ids = _arange(ent.n_edge)
            cells, local = ent.edge_cell.detach().cpu(), ent.edge_local.detach().cpu()
            corners = self._corners()
            i0, i1 = self.cell.edge[local, 0], self.cell.edge[local, 1]
            # the canonical direction runs from the lower to the higher vertex of the entities, compared
            # through vertex_g2l (ascending in the representative): on a mesh with identified points the
            # corner ids themselves may compare the other way
            g2l = ent.vertex_g2l.detach().cpu()
            forward = g2l[corners[cells, i0]] < g2l[corners[cells, i1]]
            lo, hi = torch.where(forward, i0, i1), torch.where(forward, i1, i0)
            table = embeds(dim, 2)
            lookup = torch.full(((dim + 1) ** 2,), -1, dtype=torch.long)
            lookup[torch.tensor([a * (dim + 1) + b for a, b in table])] = _arange(len(table))
            codes = lookup[lo * (dim + 1) + hi]
        groups = []
        for code in torch.unique(codes).tolist():
            sel = codes == code
            groups.append((ids[sel], cells[sel], table[code]))
        self._groups[d] = groups
        return groups

    def _pull_back(self, d: int, g: torch.Tensor, Jt: torch.Tensor, jac: torch.Tensor) -> torch.Tensor:
        """Entity-intrinsic pull-back ``ĝ`` of ``g [n, Q, *value_shape]`` (section 3.3)."""
        if self.mapping == "identity":
            return g
        Je = torch.einsum("nqij,ia->nqja", Jt, jac)           # J_e = ∂x/∂r = J ∂ξ/∂r, [n, Q, D, d]
        if self.mapping == "covariant":
            return (Je * g.unsqueeze(-1)).sum(-2)             # J_e^T g
        if d == self.dim - 1:                                 # flux through the facet
            if self.dim == 2:
                t = Je[..., 0]
                normal = torch.stack([t[..., 1], -t[..., 0]], dim=-1)
            else:
                normal = torch.linalg.cross(Je[..., 0], Je[..., 1])
            return (normal * g).sum(-1)
        adj, _ = adjugate(Je)                                 # det(J̃) J̃^{-1} = adj(J̃)
        return matvec(adj, g)

    @staticmethod
    def _apply_weights(weights: torch.Tensor, ghat: torch.Tensor) -> torch.Tensor:
        """``[n, k]``: ``Σ_q Σ_s W[i, q, s] ĝ[n, q, s]``."""
        w = weights.reshape(weights.shape[0], -1)
        g = ghat.reshape(ghat.shape[0], -1)
        if g.dtype != w.dtype:
            w = w.to(g.dtype)
        return g @ w.T

    def _interpolate_dual(self, fn) -> torch.Tensor:
        mesh = self.mesh
        points = mesh.points
        dtype, device = points.dtype, points.device
        ent = mesh.entities
        dual = self._dual()
        elements = mesh.elements().to(device)
        indices, dof_values = [], []
        for d in range(self.dim + 1):
            k = self.dofs_per_entity[d]
            if k == 0:
                continue
            r, weights = dual[d]
            weights = weights.to(dtype=dtype, device=device)
            n_q = weights.shape[1]
            if d == 0:
                g = self._call(fn, points[ent.vertices.to(device)])          # [n_vertex, *value_shape]
                g = g.unsqueeze(1).expand((g.shape[0], n_q) + tuple(g.shape[1:]))
                groups = [(_arange(ent.n_vertex), self._apply_weights(weights, g))]
            else:
                groups = []
                for ids, cells, loc in self._embedding_groups(d):
                    xi, jac = embed(self.cell, loc, r)
                    shape_values, shape_grads = geometry_tables(self.cell, self.mesh_order, xi)
                    coords = points[elements[cells.to(device)]]              # [n, n_geom, D]
                    x = torch.einsum("qb,nbd->nqd", shape_values.to(dtype=dtype, device=device), coords)
                    n = x.shape[0]
                    g = self._call(fn, x.reshape(n * n_q, self.dim)).reshape((n, n_q) + self.value_shape)
                    Jt = jacobian(coords, shape_grads.to(dtype=dtype, device=device))
                    ghat = self._pull_back(d, g, Jt, jac.to(dtype=dtype, device=device))
                    groups.append((ids, self._apply_weights(weights, ghat)))
            for ids, values in groups:
                indices.append((self._offsets[d] + ids[:, None] * k + _arange(k)[None, :]).reshape(-1))
                dof_values.append(values.reshape(-1))
        if not dof_values:
            # no entity carries a DOF (a mesh without cells): call fn on an empty batch so
            # that the dtype of the result follows fn and the result keeps fn's graph
            g = self._call(fn, points.new_zeros((0, self.dim)))
            indices.append(torch.zeros(0, dtype=torch.long))
            dof_values.append(g.reshape(-1))
        is_complex = any(v.is_complex() for v in dof_values)
        out_dtype = _complex_of(dtype) if is_complex else dtype
        out = torch.zeros(self.n_dofs, dtype=out_dtype, device=device)
        index = torch.cat(indices).to(device)
        return out.index_put((index,), torch.cat([v.to(out_dtype) for v in dof_values]))

    # ------------------------------------------------------------------ #
    # tables and evaluators
    # ------------------------------------------------------------------ #
    @_normal_tensors
    def _cell_tables(self, quadrature_order: int) -> Dict[str, torch.Tensor]:
        """Canonical float64 CPU tables at the quadrature points of ``quadrature_order`` (cached)."""
        tables = self._tables.get(quadrature_order)
        if tables is None:
            weights, xi = self.cell.get_quadrature(quadrature_order, FLOAT64, CPU)
            weights, xi = weights.clone(), xi.clone()
            value, deriv = cell_tables(self, xi)
            values, grads = geometry_tables(self.cell, self.mesh_order, xi)
            tables = {"w": weights, "xi": xi, "value": value, "deriv": deriv, "N": values, "dN": grads}
            self._tables[quadrature_order] = tables
        return tables

    @_normal_tensors
    def _facet_tables(self, quadrature_order: int) -> Dict[str, torch.Tensor]:
        """Canonical float64 CPU tables at the facet quadrature points of ``quadrature_order`` (cached).

        See :func:`~tensormesh.space.tables.facet_tables`.
        """
        tables = self._ftables.get(quadrature_order)
        if tables is None:
            tables = facet_tables(self, quadrature_order)
            self._ftables[quadrature_order] = tables
        return tables

    def tabulate(self, ref_points, cells=None) -> Dict[str, torch.Tensor]:
        r"""The mapped (physical) basis functions at arbitrary reference points.

        The arbitrary-point counterpart of :meth:`SpaceEvaluator.basis`.

        Parameters
        ----------
        ref_points : torch.Tensor
            ``[P, D]`` coordinates in the *mesh* reference cell, the same for
            every listed cell; any real dtype and device.
        cells : None, slice or torch.Tensor, optional
            The cells: all (default), a slice, or a long tensor of cell
            indices.

        Returns
        -------
        dict
            ``{"value": [C, P, nb, *value_shape], derivative: [C, P, nb,
            *derivative_shape]}`` with the current ``mesh.points``, in their
            dtype and on their device.
        """
        points = self.mesh.points
        dtype, device = points.dtype, points.device
        ref = torch.as_tensor(ref_points)
        if ref.is_complex() or ref.dtype == torch.bool:
            raise TypeError(f"ref_points must be real, got {ref.dtype}")
        if ref.dim() != 2 or ref.shape[1] != self.dim:
            raise ValueError(f"ref_points must have the shape [P, {self.dim}], got {tuple(ref.shape)}")
        ref = ref.detach().to(dtype=FLOAT64, device=CPU)
        value, deriv = cell_tables(self, ref)
        _, grads = geometry_tables(self.cell, self.mesh_order, ref)
        index = select_cells(cells, self.cell_dofs.shape[0], device)
        coords = points[self.mesh.elements().to(device)[index]]
        geo = geometry(jacobian(coords, grads.to(dtype=dtype, device=device)))
        if self.frame == "sorted":
            pick = self._cell_perm.to(device)[index]
        else:
            pick = torch.zeros_like(index)
        value = value.to(dtype=dtype, device=device)[pick]
        deriv = deriv.to(dtype=dtype, device=device)[pick]
        return {"value": push_value(self.mapping, value, geo, extra=1),
                self.derivative: push_derivative(self.derivative, deriv, geo, self.dim,
                                                 extra=1 + self._grad_extra)}

    def evaluator(self, quadrature_order: Optional[int] = None) -> SpaceEvaluator:
        """A :class:`SpaceEvaluator` at the quadrature points of ``quadrature_order``.

        The default follows the degree ``k``: ``max(2, 2 k)``, or the lowest
        higher order whose rule has only positive weights where that rule has
        a negative one (``k = 2`` on tetrahedra: 5), which integrates products
        of two functions of the space on straight cells exactly.
        """
        return SpaceEvaluator(self, quadrature_order)

    def trace(self, facets, quadrature_order: Optional[int] = None) -> TraceEvaluator:
        """A :class:`TraceEvaluator` on ``facets`` at the facet quadrature points of ``quadrature_order``.

        ``facets`` is a long tensor of facet ids (``mesh.entities.facets``),
        interior and boundary ones mixed, in any order, repeats allowed. The
        default order follows the degree ``k``: ``max(2, 2 k)`` (raised to the
        lowest higher order whose facet rule has only positive weights,
        should that rule have a negative one), which integrates products of
        two traces of the space on straight facets exactly.
        """
        return TraceEvaluator(self, facets, quadrature_order)

    def __repr__(self) -> str:
        return (f"FunctionSpace({getattr(self.family, 'name', self.family)!r}, degree={self.degree}, "
                f"cell='{self.element_type}', n_dofs={self.n_dofs}, nb={self.nb})")
