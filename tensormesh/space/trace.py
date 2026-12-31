r"""Evaluation of DOF vectors on both sides of facets (experimental).

:class:`TraceEvaluator` is the facet counterpart of
:class:`~tensormesh.space.SpaceEvaluator`. For a list of facets of the mesh,
interior and boundary ones mixed, in any order and with repeats, it gives the
facet quadrature points, the facet weights, the unit normal from the minus
to the plus side and its orientation relative to the canonical normal, and
the values and derivatives of a DOF vector seen from the cell on either
side, at quadrature points that match from both sides, also on curved cells
(the same physical points, or translates of them on the glued facets of a
periodic mesh).
Like the cell evaluator it is batched, real or complex and differentiable
in the DOF vector and in the points, and it contracts the local DOFs with the
reference tables before mapping, so no ``[F, Qf, nb, D]`` array is formed
outside :meth:`TraceEvaluator.basis`. :meth:`TraceEvaluator.load` is the
transpose of the evaluation on one side.

**Experimental:** the interface may still change.
"""
from typing import Callable, Dict, Optional, Tuple

import torch

from .evaluate import EvaluatorBase
from .tables import (CPU, Geometry, adjugate, embeds, geometry, jacobian, matvec, positive_order, pull_derivative,
                     pull_value, push_derivative, push_value, select_cells)

__all__ = ["TraceEvaluator", "SIDES"]

#: the two sides of a facet: the cell with the lower index, and the other cell
SIDES = ("minus", "plus")


def _facet_ids(facets, n_facet: int) -> torch.Tensor:
    r"""``facets`` as a CPU long tensor ``[F]``, in the given order and with repeats.

    Raises
    ------
    TypeError
        For ``None``, a slice, a boolean, floating or complex tensor (also an
        empty one; an empty Python list is an empty selection), and values
        that are not convertible to a tensor.
    IndexError
        For facet ids outside ``[0, n_facet)``, negative ones included.
    """
    if facets is None or isinstance(facets, slice):
        raise TypeError(f"facets must be integer facet ids (a long tensor), got {type(facets).__name__}")
    typed = isinstance(facets, torch.Tensor) or hasattr(facets, "dtype")
    try:
        ids = torch.as_tensor(facets)
    except Exception:
        raise TypeError(f"facets must be integer facet ids (a long tensor), got {type(facets).__name__}") from None
    if ids.dtype == torch.bool or ids.is_floating_point() or ids.is_complex():
        if typed or ids.numel() > 0:
            raise TypeError(f"facets must hold integer facet ids, got {ids.dtype}")
        return torch.zeros(0, dtype=torch.long)
    ids = ids.detach().to(device=CPU, dtype=torch.long).reshape(-1)
    if ids.numel() and (int(ids.min()) < 0 or int(ids.max()) >= n_facet):
        raise IndexError(f"facet id out of range [0, {n_facet})")
    return ids.clone()


class TraceEvaluator(EvaluatorBase):
    r"""Values and derivatives of a function space on both sides of facets (experimental).

    Built by :meth:`FunctionSpace.trace`. An :class:`torch.nn.Module` that
    holds its own copies of the index arrays it needs and a ``points`` buffer
    (initialised with ``mesh.points`` itself), and derives the facet geometry
    from the points. It defines no ``forward``. Casts, moves, the points
    buffer, the geometry cache and inference mode follow the rules of
    :class:`~tensormesh.space.SpaceEvaluator`: any cast or move drops the
    cached geometry and the working tables, ``.float()`` truncates the
    points (pass them again with :meth:`update_points` after ``.double()``),
    and a complex cast leaves the geometry real.

    Parameters
    ----------
    space : FunctionSpace
    facets : torch.Tensor
        Long tensor ``[F]`` of facet ids (rows of ``mesh.entities.facets``),
        on any device; interior and boundary facets may be mixed, in any
        order and with repeats. An empty Python list is an empty selection.
    quadrature_order : int, optional
        Exactness degree of the facet rule, ``get_quadrature`` of
        :class:`~tensormesh.Line` in 2-D and of
        :class:`~tensormesh.Triangle` in 3-D. Default: ``max(2, 2 k)`` for a
        space of degree ``k`` (raised to the lowest higher order whose rule
        has only positive weights, should that rule have a negative one);
        exact for products of two traces of the space on straight facets.

    Attributes
    ----------
    space : FunctionSpace
    quadrature_order : int
    facets : torch.Tensor
        ``[F]`` long, the facet ids as given.
    is_interior : torch.Tensor
        ``[F]`` bool, whether each facet has a cell on the plus side.
    x : torch.Tensor
        ``[F, Qf, D]`` physical quadrature points.
    FxW : torch.Tensor
        ``[F, Qf]``, ``w_q sqrt(det(J_f^T J_f))``, ``J_f = J_K(ξ_q) Dι`` the
        Jacobian of the facet map in the facet's canonical frame (the curved
        area element on curved facets); the sum over a straight facet is its
        measure. Rules with negative weights give negative entries.
    normal : torch.Tensor
        ``[F, Qf, D]`` unit normal, pointing out of the minus cell (from the
        minus to the plus side, outward on the boundary).
    orientation : torch.Tensor
        ``[F]``, ``+1`` / ``-1`` in the dtype of the points: the sign of
        ``normal · N_c``, ``N_c`` the canonical normal of the facet.
    n_quadrature : int
        ``Qf``, the number of points per facet.

    Raises
    ------
    TypeError
        If ``facets`` is not integer (a boolean or floating tensor, also an
        empty one, ``None``, a slice).
    IndexError
        If a facet id is out of range, negative ones included.
    ValueError
        If ``quadrature_order`` is not an integer ``>= 1``.

    Notes
    -----
    *Sides.* The minus side of an interior facet is the cell with the lower
    index (``mesh.entities.facet_cells[:, 0]``); a boundary facet has only
    a minus side. ``side="plus"`` raises :class:`ValueError` as soon as the
    trace holds a boundary facet, so no table is ever indexed with the
    ``-1`` of a missing cell; evaluate mixed sets on the minus side, or
    split them by :attr:`is_interior`. :meth:`cells` and :meth:`cell_dofs`
    give the cell on a side and its global DOFs, for scattering what
    :meth:`basis` produces.

    *Cost.* Building a trace takes time and memory proportional to its own
    facets: the arrays of the mesh are indexed where they live and only the
    selected rows are copied. A trace over a few boundary facets of a large
    mesh is cheap.

    *Matching points.* The facet rule ``(w_q, r_q)`` is given once in the
    canonical frame of a facet (canonical vertex ``a`` its ``a``-th smallest
    vertex). In a cell ``K`` holding the facet with ``loc_K =
    EMBEDS[facet_embed]`` (canonical vertex ``a`` is local vertex
    ``loc_K[a]``) the point is ``ξ_q = Σ_a λ_a(r_q) v̂_{loc_K[a]}``, so both
    sides reach the same point of the facet, in the same order, on straight
    and on curved cells: the same physical point :attr:`x` on an ordinary
    facet. On a periodic facet, whose two copies are glued by the point
    identification of the mesh (``mesh.entities.periodic_facets``), the plus
    side reaches ``x − d_f``, ``d_f`` the shift between the copies; :attr:`x`,
    :attr:`FxW`, :attr:`normal` and :attr:`orientation` come from the minus
    cell, and functions that receive ``x`` there get the minus-side point.
    ``x`` and ``J_K(ξ_q)`` come from geometry shape tables per embedding, not
    from the per-cell facet tables of :class:`~tensormesh.Transformation`,
    whose points follow each cell's local facet order.

    *Facet geometry,* always from the minus cell: :attr:`FxW` as above;
    :attr:`normal` the normalised ``J_K^{-T} N̂_out`` of the minus cell's
    local facet, as :attr:`Transformation.facet_normal
    <tensormesh.Transformation.facet_normal>`, outward whatever
    the sign of ``det J_K``; :attr:`orientation` ``= (-1)^k sign(det J̃_K)``,
    ``k = facet_sorted_local``, ``J̃_K = J_K Dσ_K``, where the sign of ``det
    J_K`` is that of its sum over the facet points (the same as at every
    single point of a valid cell). All three come from the minus-side
    Jacobians that also map the values, computed once.

    *Tables.* A ``frame = "mesh"`` family is tabulated at ``ξ_q`` for every
    embedding (``[len(EMBEDS), Qf, nb, ...]``, row ``facet_embed`` of each
    side) and mapped with ``J_K(ξ_q)``. A ``frame = "sorted"`` family is
    tabulated at the same point of the sorted reference cell, ``η_q = Σ_a
    λ_a(r_q) v̂_{s[a]}`` with ``s`` the vertices other than ``k``, which
    depends on ``k`` only (``[D + 1, Qf, nb, ...]``, row
    ``facet_sorted_local``), and mapped with ``J̃ = J_K(ξ_q) Dσ_{cell_perm}``.
    Each side uses its own cell: its DOFs, its table row and its Jacobian.

    *Evaluation.* :meth:`value` and the derivative contract the local DOFs
    of the cell on that side with the reference tables, facets grouped by
    table row, and map the ``[..., F, Qf, ...]`` result; :meth:`load` is
    their transpose; :meth:`basis` materialises the mapped tables of chosen
    facets (the value table alone with ``derivative=False``). The geometry is cached
    under the rules of :class:`~tensormesh.space.SpaceEvaluator` (not while
    the points require grad, recomputed after :meth:`update_points` and after
    in-place changes of the points); on meshes of order 1 the Jacobian is
    computed once per facet and side.

    Examples
    --------
    .. code-block:: python

        ent = mesh.entities
        tr = V.trace(ent.interior_facets, quadrature_order=2)
        jump = tr.value(u, "minus") - tr.value(u, "plus")          # [F, Qf, *value_shape]
        penalty = (jump ** 2).reshape(*tr.FxW.shape, -1).sum(-1).mul(tr.FxW).sum()
    """

    _GEOMETRY_INDEX = "facets"

    def __init__(self, space, facets, quadrature_order: Optional[int] = None):
        if quadrature_order is None:
            quadrature_order = positive_order(space.cell.get_facet_type(), max(2, 2 * space.degree))
        super().__init__(space, quadrature_order)
        self._canonical = space._facet_tables(self.quadrature_order)      # ValueError for orders < 1
        self._affine = space.mesh_order == 1
        with torch.inference_mode(False):            # index buffers that autograd can use later
            self._index(space, facets)
        self.update_points(space.mesh.points)

    # ------------------------------------------------------------------ #
    # index arrays and contraction plans
    # ------------------------------------------------------------------ #
    def _index(self, space, facets) -> None:
        # Everything here is proportional to the facets of the trace: the per-facet and
        # per-cell arrays of the mesh are indexed where they live and only the selected
        # rows are copied (to the CPU for the grouping, then to the device of the points).
        mesh = space.mesh
        ent = mesh.entities
        device = mesh.points.device
        ids = _facet_ids(facets, ent.n_facet)
        rows = ids.to(ent.facet_cells.device)
        cells = ent.facet_cells[rows].cpu()                  # [F, 2], -1 on the plus side of boundary facets
        local = ent.facet_local[rows].cpu()
        embed_code = ent.facet_embed[rows].cpu()
        sorted_local = ent.facet_sorted_local[rows].cpu()
        interior = cells[:, 1] >= 0
        self._n_facet = int(ids.shape[0])
        self._n_interior = int(interior.sum())
        self._has_plus = self._n_interior == self._n_facet

        def buffer(name, value):
            self.register_buffer(name, value.to(device).contiguous(), persistent=False)

        buffer("facets", ids)
        buffer("is_interior", interior)
        buffer("_minus_local", local[:, 0])
        connectivity = mesh.elements()
        n_embed = len(embeds(space.dim))
        if space.frame == "mesh":
            table_code, n_codes = embed_code, n_embed
        else:
            table_code, n_codes = sorted_local, space.dim + 1
        # the plus side only when every facet has one: nothing is indexed with -1
        for s, side in enumerate(SIDES if self._has_plus else SIDES[:1]):
            cell = cells[:, s]
            buffer(f"_{side}_cells", cell)
            buffer(f"_{side}_embed", embed_code[:, s])
            buffer(f"_{side}_sorted", sorted_local[:, s])
            buffer(f"_{side}_perm", space._cell_perm[cell])          # the space's index arrays are on the CPU
            nodes = connectivity[cell.to(connectivity.device)].detach().long()
            self._plan(f"nodes_{side}", embed_code[:, s], nodes, n_embed, device)
            self._plan(f"dofs_{side}", table_code[:, s], space.cell_dofs[cell], n_codes, device)

    def _plan(self, prefix: str, codes: torch.Tensor, rows: torch.Tensor, n_codes: int, device) -> None:
        """Group ``rows`` (``[F, n]``, one per facet) by ``codes``; keep only the copy the plan reads."""
        name = f"_{prefix}_rows"
        self.register_buffer(name, rows.to(device).contiguous(), persistent=False)
        self._register_groups(prefix, codes, name, n_codes)
        if self._plans[prefix][2]:                   # reordered: the plan reads its sorted copy
            del self._buffers[name]

    def _rows(self, prefix: str, positions: torch.Tensor) -> torch.Tensor:
        """The rows of the plan ``prefix`` of the facets at ``positions``, in that order."""
        name, _, reorder = self._plans[prefix]
        if reorder:
            positions = self._buffers[f"_{prefix}_inverse"][positions]
        return self._buffers[name][positions]

    def _per_group(self, prefix: str, fn: Callable[[int, torch.Tensor], torch.Tensor],
                   by_code: bool = True) -> torch.Tensor:
        r"""``fn(code, rows)`` over the groups of the plan ``prefix``, in the order of the facets.

        ``rows`` are the rows of the facets of one group (all facets at once
        if not ``by_code``); the results are concatenated along their first
        axis and put back in the order of the facets. Without facets, ``fn``
        gets the empty rows, so the result has the right trailing shape.
        """
        name, groups, reorder = self._plans[prefix]
        rows = self._buffers[name]
        if not by_code or len(groups) <= 1:
            out = fn(groups[0][0] if groups else 0, rows)
        else:
            out = torch.cat([fn(code, rows[start:stop]) for code, start, stop in groups])
        if reorder:
            out = out.index_select(0, self._buffers[f"_{prefix}_inverse"])
        return out

    def _codes(self, side: str) -> torch.Tensor:
        """``[F]``: the table row of every facet on ``side`` (embedding or rank of the opposite vertex)."""
        return self._buffers[f"_{side}_embed" if self.space.frame == "mesh" else f"_{side}_sorted"]

    @property
    def n_quadrature(self) -> int:
        """Number of quadrature points per facet."""
        return self._canonical["w"].shape[0]

    def _make_working(self, dtype, device) -> Dict[str, torch.Tensor]:
        canonical = self._canonical
        work = {name: self._cast(canonical[name], dtype, device)
                for name in ("w", "jac", "eta_jac", "N", "normal", "perm_det")}
        work["perm_jac_t"] = self._cast(canonical["perm_jac"].transpose(-1, -2), dtype, device)
        dim = self.space.dim
        work["parity"] = torch.tensor([(-1.0) ** k for k in range(dim + 1)], dtype=dtype, device=device)
        # affine cells: one constant gradient table, the Jacobian once per facet and side
        dN = canonical["dN"][0, :1] if self._affine else canonical["dN"]
        work["dN"] = self._cast(dN, dtype, device)
        for name in ("value", "deriv"):
            table = self._cast(canonical[name], dtype, device)          # [G, Qf, nb, *shape]
            n_group, _, nb = table.shape[:3]
            work[name] = table
            work[name + "_mm"] = table.movedim(2, 1).reshape(n_group, nb, -1).contiguous()
        return work

    # ------------------------------------------------------------------ #
    # geometry
    # ------------------------------------------------------------------ #
    def _jacobians(self, side: str, positions=None, points=None) -> torch.Tensor:
        r"""``Jt`` of the cells on ``side`` at the facet points, ``[n, Qf, D, D]`` (``[n, 1, D, D]`` if affine).

        The layout of :attr:`Transformation.jacobian`, ``Jt[..., i, j] =
        ∂x_j / ∂ξ_i``, at ``ξ_q`` of each facet's embedding in that cell, from
        ``points`` (default: the points held).
        """
        work = self._working()
        if points is None:
            points = self.points
        dN = work["dN"]
        prefix = f"nodes_{side}"
        if positions is None:
            if self._affine:
                return self._per_group(prefix, lambda code, rows: jacobian(points[rows], dN), by_code=False)
            return self._per_group(prefix, lambda code, rows: jacobian(points[rows], dN[code]))
        rows = self._rows(prefix, positions)
        if not self._affine:
            dN = dN[self._buffers[f"_{side}_embed"][positions]]          # one table per facet
        return jacobian(points[rows], dN)

    def _map_geometry(self, side: str, positions=None, looked=None) -> Geometry:
        r"""Geometry of the reference-to-physical map on ``side``: ``J_K`` (mesh frame) or ``J̃ = J_K Dσ`` (sorted).

        For all facets it is cached; for a subset (``positions``) the cache is
        read if present but never written. ``looked`` is the ``(points, memo)``
        of a read that looked up already.
        """
        points, memo = self._lookup() if looked is None else looked
        geo = memo.values.get(side) if memo is not None else None
        if geo is not None:
            return geo if positions is None else geo.select(positions)
        Jt = self._jacobians(side, positions, points)
        if self.space.frame == "sorted":
            perm = self._buffers[f"_{side}_perm"]
            if positions is not None:
                perm = perm[positions]
            # J̃ = J_K Dσ, stored transposed: Jt̃ = Dσ^T Jt
            Jt = torch.matmul(self._working()["perm_jac_t"][perm].unsqueeze(1), Jt)
        geo = geometry(Jt)
        if positions is None:
            self._keep(memo, side, geo)                               # Jt, K and det together
        return geo

    @property
    def x(self) -> torch.Tensor:
        """``[F, Qf, D]`` physical quadrature points ``F_K(ξ_q)`` of the minus cell (the same from both sides,
        except on periodic facets, where the plus side's point is ``x − d_f``)."""
        points, memo = self._lookup()
        x = memo.values.get("x") if memo is not None else None
        if x is None:
            N = self._working()["N"]
            x = self._per_group("nodes_minus",
                                lambda code, rows: torch.einsum("qb,nbd->nqd", N[code], points[rows]))
            self._keep(memo, "x", x)
        return x

    def _frame(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""``(FxW, normal, orientation)`` from the minus cell, computed and cached together.

        Derived from the minus-side map geometry, which is computed (and
        cached) once for the frame and the values. In the mesh frame that is
        ``J_K``, with ``Dι`` of the embedding and ``N̂_out`` of the local facet
        ``m``. In the sorted frame it is ``J̃ = J_K Dσ``; then ``J_K Dι = J̃
        Dι̃(k)``, ``J_K^{-T} N̂_out(m)`` is a positive multiple of ``J̃^{-T}
        N̂_out(k)`` (``σ`` maps the facet opposite ``k`` onto the one opposite
        ``m = p[k]``, outward onto outward), and ``det J̃`` is read directly.
        """
        looked = self._lookup()
        memo = looked[1]
        frame = memo.values.get("frame") if memo is not None else None
        if frame is None:
            frame = self._frame_of(self._map_geometry("minus", looked=looked))
            self._keep(memo, "frame", frame)                          # the three together
        return frame

    def _frame_of(self, geo: Geometry, positions=None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""``(FxW, normal, orientation)`` of the facets at ``positions`` (all if ``None``).

        ``geo`` is the minus-side map geometry of those facets (see
        :meth:`_frame` for the formulas); nothing is cached here.
        """
        work, dim = self._working(), self.space.dim

        def rows(name: str) -> torch.Tensor:
            t = self._buffers[name]
            return t if positions is None else t[positions]

        k = rows("_minus_sorted")
        if self.space.frame == "mesh":
            jac, reference_normal = work["jac"][rows("_minus_embed")], work["normal"][rows("_minus_local")]
            parity = work["parity"][k] * work["perm_det"][rows("_minus_perm")]   # det J̃ = det J_K det Dσ
        else:
            jac, reference_normal = work["eta_jac"][k], work["normal"][k]
            parity = work["parity"][k]
        # facet tangents ∂x/∂r_a as rows (Dι^T Jt, or Dι̃^T Jt̃), [F, Qf', D - 1, D]
        tangents = torch.einsum("nia,nqij->nqaj", jac, geo.Jt)
        if dim == 2:
            measure = torch.linalg.vector_norm(tangents[..., 0, :], dim=-1)
        else:
            measure = torch.linalg.vector_norm(torch.linalg.cross(tangents[..., 0, :], tangents[..., 1, :]),
                                               dim=-1)
        fxw = work["w"] * measure                                          # [F, Qf]
        normal = matvec(geo.K, reference_normal.unsqueeze(1))             # J^{-T} N̂_out, outward
        normal = normal / torch.linalg.vector_norm(normal, dim=-1, keepdim=True)
        if normal.shape[1] != self.n_quadrature:                           # affine: one normal per facet
            normal = normal.expand(k.shape[0], self.n_quadrature, dim).contiguous()
        # (-1)^k sign(det J̃), the sign of the determinant summed over the facet points
        handed = 1 - 2 * (geo.det.sum(-1) < 0).to(geo.det.dtype)
        return fxw, normal, parity * handed

    # ------------------------------------------------------------------ #
    # geometry of selected facets (chunked assembly)
    # ------------------------------------------------------------------ #
    # These helpers take positions 0 .. F-1 within the trace. They read the cache
    # when it is warm and never write a partial result into it, so an assembler
    # that works through the facets in chunks forms nothing of the size of the
    # whole trace, also when the points require grad.
    def _x_at(self, positions: torch.Tensor) -> torch.Tensor:
        """``[n, Qf, D]``: :attr:`x` of the facets at ``positions``."""
        points, memo = self._lookup()
        x = memo.values.get("x") if memo is not None else None
        if x is not None:
            return x[positions]
        rows = self._rows("nodes_minus", positions)
        N = self._working()["N"][self._minus_embed[positions]]              # [n, Qf, n_geom]
        return torch.einsum("nqb,nbd->nqd", N, points[rows])

    def _frame_at(self, positions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(FxW [n, Qf], normal [n, Qf, D], orientation [n])`` of the facets at ``positions``."""
        looked = self._lookup()
        frame = looked[1].values.get("frame") if looked[1] is not None else None
        if frame is not None:
            return tuple(value[positions] for value in frame)
        return self._frame_of(self._map_geometry("minus", positions, looked), positions)

    def _mesh_geometry(self, side: str, positions=None) -> Geometry:
        r"""The mesh-frame geometry ``J_K`` of the cells on ``side`` at the facet points.

        What the gradient of data given at the mesh nodes needs, whatever the
        frame of the family. For a ``frame = "mesh"`` family it is the map
        geometry (:meth:`_map_geometry`). A sorted-frame family maps with
        ``J̃ = J_K Dσ``, whose inverse must not be combined with the mesh-frame
        shape gradients; ``J_K`` is derived from that map geometry instead,
        exactly and per cell, with no Jacobian recomputed:
        ``J_K^{-T} = J̃^{-T} Dσ^T``, ``J_K^T = Dσ^{-T} J̃^T`` and ``det J_K =
        det J̃ det Dσ`` (``Dσ`` has entries 0 and ±1 and ``det Dσ = ±1``).
        Either way the cache of :meth:`_map_geometry` serves: filled for all
        facets (``positions`` ``None``), read for a subset.
        """
        side = self._check_side(side)
        geo = self._map_geometry(side, positions)
        if self.space.frame == "mesh":
            return geo
        perm = self._buffers[f"_{side}_perm"]
        if positions is not None:
            perm = perm[positions]
        dsigma_t = self._working()["perm_jac_t"][perm].unsqueeze(1)          # Dσ^T, [n, 1, D, D]
        adj, det = adjugate(dsigma_t)                                         # Dσ^{-T} = adj / det
        Jt = torch.matmul(adj / det[..., None, None], geo.Jt)
        return Geometry(Jt, torch.matmul(geo.K, dsigma_t), geo.det * det)

    def _point_tables(self, positions=None, gradient: bool = False, side: str = "minus"):
        r"""Node rows and geometry shape functions of the cells on ``side`` at the facet points.

        What interpolating data given at the mesh nodes takes: values
        ``einsum("nqb,nb...->nq...", N, data[rows])`` and gradients
        ``einsum("nqbd,nb...->nq...d", grad, data[rows])``.

        Parameters
        ----------
        positions : torch.Tensor, optional
            Positions ``0 .. F-1`` within the trace; ``None``: all facets.
        gradient : bool, optional
            Also the physical gradients of the shape functions.
        side : str, optional
            ``"minus"`` (default) or ``"plus"``.

        Returns
        -------
        rows : torch.Tensor
            ``[n, n_geom]`` long, the mesh nodes of the cell on ``side`` of
            each facet.
        N : torch.Tensor
            ``[n, Qf, n_geom]``, the geometry shape functions at the facet
            points as each facet sits in that cell (its embedding).
        grad : torch.Tensor or None
            ``[n, Qf', n_geom, D]``, ``∂N_b/∂x = J_K^{-T} ∂N_b/∂ξ`` with the
            mesh-frame Jacobian (:meth:`_mesh_geometry`); ``Qf' = 1`` on
            meshes of order 1.
        """
        side = self._check_side(side)
        work = self._working()
        prefix = f"nodes_{side}"
        if positions is None:                         # all facets, in their order
            embed = self._buffers[f"_{side}_embed"]
            name, _, reorder = self._plans[prefix]
            rows = self._buffers[name]
            if reorder:
                rows = rows.index_select(0, self._buffers[f"_{prefix}_inverse"])
        else:
            embed = self._buffers[f"_{side}_embed"][positions]
            rows = self._rows(prefix, positions)
        N = work["N"][embed]
        grad = None
        if gradient:
            # positions None stays None, so the geometry of all facets is the cached one
            K = self._mesh_geometry(side, positions).K                         # [n, Qf', D, D]
            if self._affine:                                                   # one constant table [1, D, n_geom]
                grad = torch.einsum("nqij,qjb->nqbi", K, work["dN"])
            else:
                grad = torch.einsum("nqij,nqjb->nqbi", K, work["dN"][embed])
        return rows, N, grad

    @property
    def FxW(self) -> torch.Tensor:
        """``[F, Qf]`` facet quadrature weights ``w_q sqrt(det(J_f^T J_f))``."""
        return self._frame()[0]

    @property
    def normal(self) -> torch.Tensor:
        """``[F, Qf, D]`` unit normals out of the minus cell (minus → plus, outward on the boundary)."""
        return self._frame()[1]

    @property
    def orientation(self) -> torch.Tensor:
        """``[F]`` ``±1`` in the points dtype: the sign of ``normal · N_c``, ``N_c`` the canonical normal."""
        return self._frame()[2]

    # ------------------------------------------------------------------ #
    # evaluation
    # ------------------------------------------------------------------ #
    def _check_side(self, side) -> str:
        if not isinstance(side, str) or side not in SIDES:
            raise ValueError(f"side must be 'minus' or 'plus', got {side!r}")
        if side == "plus" and not self._has_plus:
            raise ValueError(
                f"side='plus' needs interior facets only, but {self._n_facet - self._n_interior} of the "
                f"{self._n_facet} facets of this trace are on the boundary, which has no plus side; "
                f"use side='minus' or select the interior facets (tr.is_interior)"
            )
        return side

    def _contract(self, u, side: str, key: str) -> torch.Tensor:
        """``[..., F, Qf, *shape]``: local DOFs of the cells on ``side`` contracted with the table ``key``."""
        tables = self._working()
        r = self._contract_groups(self._check_u(u), f"dofs_{side}", tables[key + "_mm"])
        table = tables[key]
        return r.reshape(r.shape[:-1] + (table.shape[1],) + tuple(table.shape[3:]))

    def value(self, u, side: str) -> torch.Tensor:
        r"""Values on one side of the facets.

        Parameters
        ----------
        u : torch.Tensor
            ``[..., n_dofs]``, real or complex; leading dimensions are free.
            On another device it is moved to the evaluator's; its dtype is
            promoted with the evaluator's.
        side : str
            ``"minus"`` or ``"plus"``: the cell whose DOFs, basis and
            Jacobian are used.

        Returns
        -------
        torch.Tensor
            ``[..., F, Qf, *value_shape]``.

        Raises
        ------
        ValueError
            For a ``side`` other than ``"minus"`` / ``"plus"``, for
            ``"plus"`` when the trace holds a boundary facet, and for ``u`` of
            the wrong shape.
        """
        side = self._check_side(side)
        r = self._contract(u, side, "value")
        if self.space.mapping == "identity":
            return r
        return push_value(self.space.mapping, r, self._map_geometry(side))

    def _derivative(self, u, side: str, name: str) -> torch.Tensor:
        self._check_derivative(name)
        side = self._check_side(side)
        r = self._contract(u, side, "deriv")
        return push_derivative(name, r, self._map_geometry(side), self.space.dim, self.space._grad_extra)

    def grad(self, u, side: str) -> torch.Tensor:
        """Gradients ``[..., F, Qf, *value_shape, D]`` on one side (identity-mapped spaces only, else ``ValueError``)."""
        return self._derivative(u, side, "grad")

    def curl(self, u, side: str) -> torch.Tensor:
        """Curls ``[..., F, Qf, 3]`` in 3-D, ``[..., F, Qf]`` in 2-D, on one side (covariant spaces only)."""
        return self._derivative(u, side, "curl")

    def div(self, u, side: str) -> torch.Tensor:
        """Divergences ``[..., F, Qf]`` on one side (contravariant spaces only, else ``ValueError``)."""
        return self._derivative(u, side, "div")

    def load(self, side: str, *, value: Optional[torch.Tensor] = None,
             derivative: Optional[torch.Tensor] = None) -> torch.Tensor:
        r"""The transpose of the evaluation on one side: facet data tested with every basis function.

        ``r[..., i] = Σ_f Σ_q (value[..., f, q] · φ_i(x_fq) + derivative[...,
        f, q] · Dφ_i(x_fq))``, with the mapped basis functions of the cell on
        ``side`` of every listed facet (a basis function of another cell
        contributes nothing), the dot summing over all components. A DOF
        receives a contribution from every listed facet, repeats included.
        No weight is applied (multiply the data by :attr:`FxW`) and nothing is
        conjugated: for every ``u`` and ``w``, ``(tr.load(side, value=w) *
        u).sum() == (w * tr.value(u, side)).sum()``, and likewise for the
        derivative, to round-off.

        **Experimental.**

        Parameters
        ----------
        side : str
            ``"minus"`` or ``"plus"``.
        value : torch.Tensor, optional
            ``[..., F, Qf, *value_shape]``, the shape :meth:`value` returns;
            real or complex.
        derivative : torch.Tensor, optional
            ``[..., F, Qf, *derivative_shape]``; real or complex.

        Returns
        -------
        torch.Tensor
            ``[..., n_dofs]`` on the evaluator's device, in the promotion of
            its precision with the dtypes of the arguments given. Without
            facets it is zero and still depends on the arguments.

        Raises
        ------
        ValueError
            For an invalid ``side`` and for ``"plus"`` when the trace holds a
            boundary facet (as :meth:`value`), if neither argument is given,
            for a wrong trailing shape, and when the leading dimensions of
            the two arguments differ.
        TypeError
            For an argument that is not a tensor, or a boolean or integer
            tensor.

        Notes
        -----
        As :meth:`SpaceEvaluator.load`: the arguments are pulled back with the
        transposes of the maps of the cell on ``side`` (the geometry that
        :meth:`value` uses), contracted with the facet tables, facets grouped
        as in :meth:`value`, and scattered out of place; no ``[F, Qf, nb,
        ...]`` table is formed.

        Examples
        --------
        .. code-block:: python

            tr = V.trace(mesh.entities.interior_facets, quadrature_order=3)
            flux = numerical_flux(tr.value(u, "minus"), tr.value(u, "plus"), tr.normal) * tr.FxW
            r = tr.load("plus", value=flux) - tr.load("minus", value=flux)
        """
        side = self._check_side(side)
        value, derivative, lead, dtype = self._load_arguments(value, derivative, self._n_facet,
                                                              self.n_quadrature)
        space, tables = self.space, self._working()
        lead = tuple(lead)
        geo, parts = None, []
        if value is not None:
            if space.mapping != "identity":
                geo = self._map_geometry(side)
                value = pull_value(space.mapping, value, geo)
            table = tables["value_mm"]
            parts.append((value.reshape(lead + (self._n_facet, table.shape[-1])), table))
        if derivative is not None:
            if geo is None:
                geo = self._map_geometry(side)
            derivative = pull_derivative(space.derivative, derivative, geo, space.dim, space._grad_extra)
            table = tables["deriv_mm"]
            parts.append((derivative.reshape(lead + (self._n_facet, table.shape[-1])), table))
        return self._load_groups(parts, f"dofs_{side}", lead, dtype)

    def basis(self, side: str, index=None, derivative: bool = True) -> Dict[str, torch.Tensor]:
        r"""Mapped basis functions of the cell on one side, at the quadrature points of chosen facets.

        Parameters
        ----------
        side : str
            ``"minus"`` or ``"plus"``.
        index : None, slice or torch.Tensor, optional
            Positions ``0 .. F-1`` within this trace (not global facet ids):
            all (default), a slice, or a long tensor.
        derivative : bool, optional
            Also the derivative table (default). With ``False`` it is neither
            computed nor returned (and an identity-mapped space needs no
            geometry at all).

        Returns
        -------
        dict
            ``{"value": [F', Qf, nb, *value_shape], derivative: [F', Qf, nb,
            *derivative_shape]}``; contracting with the rows of
            :meth:`cell_dofs` over the basis axis gives :meth:`value` and the
            derivative.

        Raises
        ------
        ValueError
            For an invalid ``side``, or ``"plus"`` when the trace holds a
            boundary facet.
        IndexError
            For positions out of range, negative ones included.
        TypeError
            For a boolean or floating index.
        """
        side = self._check_side(side)
        space = self.space
        positions = select_cells(index, self._n_facet, self.facets.device)
        tables = self._working()
        codes = self._codes(side)[positions]
        if not derivative and space.mapping == "identity":
            return {"value": tables["value"][codes]}
        geo = self._map_geometry(side) if index is None else self._map_geometry(side, positions)
        out = {"value": push_value(space.mapping, tables["value"][codes], geo, extra=1)}
        if derivative:
            out[space.derivative] = push_derivative(space.derivative, tables["deriv"][codes], geo, space.dim,
                                                    extra=1 + space._grad_extra)
        return out

    def cells(self, side: str) -> torch.Tensor:
        r"""``[F]`` long: the cell on ``side`` of every facet of the trace, on the evaluator's device.

        Raises
        ------
        ValueError
            For an invalid ``side``, or ``"plus"`` when the trace holds a
            boundary facet.
        """
        return self._buffers[f"_{self._check_side(side)}_cells"]

    def cell_dofs(self, side: str) -> torch.Tensor:
        r"""``[F, nb]`` long: the global DOFs of the cell on ``side`` of every facet, for scattering.

        Row ``n`` is ``V.cell_dofs[tr.cells(side)[n]]``, on the evaluator's
        device, a new tensor on every call; it is what :meth:`basis`
        contracts with.

        Raises
        ------
        ValueError
            For an invalid ``side``, or ``"plus"`` when the trace holds a
            boundary facet.
        """
        prefix = f"dofs_{self._check_side(side)}"
        name, _, reorder = self._plans[prefix]
        rows = self._buffers[name]
        return rows.index_select(0, self._buffers[f"_{prefix}_inverse"]) if reorder else rows.clone()

    def extra_repr(self) -> str:
        space = self.space
        return (f"{getattr(space.family, 'name', space.family)!r}, degree={space.degree}, "
                f"quadrature_order={self.quadrature_order}, n_facet={self._n_facet}, "
                f"n_interior={self._n_interior}, n_quadrature={self.n_quadrature}")
