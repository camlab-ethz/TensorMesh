r"""Structured simplex meshes of boxes, built from connectivity alone.

:func:`structured_box` splits a rectilinear grid of a box into Kuhn
simplices (two triangles per rectangle in 2-D, six tetrahedra per brick in
3-D), with optional extra grid planes (material interfaces, obstacle faces)
and box-shaped cutouts (steps, irises, posts), and names its boundary facets
by side sets. No mesh generator is involved, so the mesh is the same on
every platform. :func:`box_cells` selects the cells inside a box and
:func:`plane_facets` the facets on a coordinate plane.

.. code-block:: python

    from tensormesh.mesh import box_cells, plane_facets, structured_box

    # an H-plane step: a guide of width a2 = 2 a1 for z > z0, of width a1 below
    mesh = structured_box((0, 0, 0), (a2, b, L), h=a1 / 8,
                          cutouts={"step": ((a1, 0, 0), (a2, b, z0))})
    # side sets "xmin", "xmax", "ymin", "ymax", "zmin" (the narrow port), "zmax" and "step"
    plug = box_cells(mesh, (0, 0, z1), (a2, b, z2))        # [E] bool, for a material coefficient
    iris = plane_facets(mesh, 2, z0)                        # facet ids on the plane z = z0
"""
import itertools
import math
import numbers
from collections.abc import Mapping, Sequence
from typing import List, Optional, Tuple

import meshio
import numpy as np
import torch

from .mesh import Mesh

__all__ = ["structured_box", "box_cells", "plane_facets"]

#: two grid planes closer than this, relative to the extent of the box along their axis, are the same plane
PLANE_RTOL = 1e-12
#: a point lies in a box or on a plane within this distance, relative to the largest extent of the mesh
COORDINATE_RTOL = 1e-9
#: the outer side sets of :func:`structured_box`, per axis: (the face at ``lower``, the face at ``upper``)
AXIS_SIDES = (("xmin", "xmax"), ("ymin", "ymax"), ("zmin", "zmax"))
#: the axis names :func:`structured_box` and :func:`plane_facets` accept besides their indices
AXIS_NAMES = ("x", "y", "z")


# ---------------------------------------------------------------------------
# argument parsing
# ---------------------------------------------------------------------------
def _real(value, what: str) -> float:
    """``value`` as a finite Python float; ``TypeError`` for a ``bool`` or a non-real, ``ValueError`` if not finite."""
    if isinstance(value, torch.Tensor):
        if value.numel() != 1 or value.dtype == torch.bool or value.is_complex():
            raise TypeError(f"{what} must be a real number, got a {value.dtype} tensor of shape {list(value.shape)}")
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{what} must be a real number, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{what} must be finite, got {value}")
    return value


def _point(value, what: str, dim: Optional[int] = None) -> Tuple[float, ...]:
    """A point given as 2 or 3 real numbers (``dim`` of them when given), as a tuple of floats."""
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().reshape(-1).tolist() if value.dim() == 1 else value
    if isinstance(value, (str, bytes)) or not isinstance(value, (Sequence, np.ndarray)):
        raise TypeError(f"{what} must be a sequence of real numbers, got {value!r}")
    point = tuple(_real(v, f"{what}[{i}]") for i, v in enumerate(value))
    if dim is None and len(point) not in (2, 3):
        raise ValueError(f"{what} must have 2 or 3 coordinates, got {len(point)}")
    if dim is not None and len(point) != dim:
        raise ValueError(f"{what} must have {dim} coordinates (one per axis), got {len(point)}")
    return point


def _axis(axis, dim: int) -> int:
    """An axis given as an index ``0 .. dim - 1`` or as ``"x"``, ``"y"``, ``"z"``."""
    if isinstance(axis, str):
        if axis not in AXIS_NAMES[:dim]:
            raise ValueError(f"axis must be one of {AXIS_NAMES[:dim]} or an index 0 .. {dim - 1}, got {axis!r}")
        return AXIS_NAMES.index(axis)
    if isinstance(axis, bool) or not isinstance(axis, numbers.Integral):
        raise TypeError(f"axis must be an integer index or one of {AXIS_NAMES[:dim]}, got {axis!r}")
    if not 0 <= int(axis) < dim:
        raise ValueError(f"axis must be in 0 .. {dim - 1}, got {axis}")
    return int(axis)


def _per_axis(value, dim: int, what: str, integer: bool) -> List:
    """A positive number, or one per axis, as a list of ``dim`` values (ints when ``integer``)."""
    if isinstance(value, torch.Tensor):
        value = value.item() if value.dim() == 0 else value.detach().cpu().tolist()
    items = list(value) if isinstance(value, (Sequence, np.ndarray)) and not isinstance(value, (str, bytes)) \
        else [value] * dim
    if len(items) != dim:
        raise ValueError(f"{what} must be one number or one per axis ({dim}), got {len(items)} values")
    out = []
    for item in items:
        if integer:
            if isinstance(item, bool) or not isinstance(item, numbers.Integral):
                raise TypeError(f"{what} must be a positive integer or one per axis, got {value!r}")
            if int(item) < 1:
                raise ValueError(f"{what} must be positive integers, got {value!r}")
            out.append(int(item))
        else:
            number = _real(item, what)
            if not number > 0:
                raise ValueError(f"{what} must be positive, got {value!r}")
            out.append(number)
    return out


def _planes(planes, lower, upper) -> List[List[float]]:
    """The extra grid planes per axis, each inside ``[lower, upper]`` (``ValueError`` otherwise)."""
    dim = len(lower)
    out: List[List[float]] = [[] for _ in range(dim)]
    if planes is None:
        return out
    if isinstance(planes, Mapping):
        items = [(_axis(key, dim), values) for key, values in planes.items()]
    elif isinstance(planes, (Sequence, np.ndarray)) and not isinstance(planes, (str, bytes)):
        if len(planes) != dim:
            raise ValueError(f"planes must hold one sequence of coordinates per axis ({dim}), or map axes to "
                             f"sequences, got {len(planes)} entries")
        items = list(enumerate(planes))
    else:
        raise TypeError(f"planes must be None, a sequence of {dim} sequences of coordinates, or a mapping from axes "
                        f"to sequences of coordinates, got {type(planes).__name__}")
    for axis, values in items:
        if values is None:
            continue
        if isinstance(values, torch.Tensor):
            values = values.detach().cpu().reshape(-1).tolist()
        if isinstance(values, (str, bytes)) or not isinstance(values, (Sequence, np.ndarray)):
            raise TypeError(f"the planes of axis {axis} must be a sequence of coordinates, got {values!r}")
        tol = PLANE_RTOL * (upper[axis] - lower[axis])
        for i, v in enumerate(values):
            c = _real(v, f"planes of axis {axis}, entry {i}")
            if not lower[axis] - tol <= c <= upper[axis] + tol:
                raise ValueError(f"the plane {c} of axis {axis} lies outside the box [{lower[axis]}, {upper[axis]}]")
            out[axis].append(c)
    return out


def _cutouts(cutouts, lower, upper) -> List[Tuple[str, Tuple[float, ...], Tuple[float, ...]]]:
    """``[(name, lo, hi)]``: the named boxes clipped to ``[lower, upper]``, each of positive extent there."""
    if cutouts is None:
        return []
    dim = len(lower)
    if isinstance(cutouts, Mapping):
        items = list(cutouts.items())
        for name, _ in items:
            if not isinstance(name, str):
                raise TypeError(f"the names of the cutouts must be strings, got {name!r}")
    elif isinstance(cutouts, Sequence) and not isinstance(cutouts, (str, bytes)):
        items = [(f"cutout{i}", box) for i, box in enumerate(cutouts)]
    else:
        raise TypeError(f"cutouts must be None, a mapping from names to boxes (lo, hi), or a sequence of boxes, got "
                        f"{type(cutouts).__name__}")
    outer = {name for pair in AXIS_SIDES[:dim] for name in pair}
    out = []
    for name, box in items:
        if name in outer:
            raise ValueError(f"the cutout name {name!r} is the name of an outer side set ({sorted(outer)})")
        try:
            lo, hi = box
        except (TypeError, ValueError):
            raise TypeError(f"the cutout {name!r} must be a box (lo, hi) of two points, got {box!r}") from None
        lo, hi = _point(lo, f"the lower corner of the cutout {name!r}", dim), \
            _point(hi, f"the upper corner of the cutout {name!r}", dim)
        for d in range(dim):
            if not lo[d] < hi[d]:
                raise ValueError(f"the cutout {name!r} must have lo < hi on every axis, got {lo} and {hi}")
        # only the part inside the box counts: a cutout may reach past the walls (a step or an iris cut through them)
        clipped_lo = tuple(max(lo[d], lower[d]) for d in range(dim))
        clipped_hi = tuple(min(hi[d], upper[d]) for d in range(dim))
        for d in range(dim):
            if not clipped_hi[d] - clipped_lo[d] > PLANE_RTOL * (upper[d] - lower[d]):
                raise ValueError(f"the cutout {name!r} = ({lo}, {hi}) has no volume inside the box ({lower}, {upper}): "
                                 f"clipped to it, it is empty or degenerate on axis {d}")
        out.append((name, clipped_lo, clipped_hi))
    return out


def _stops(candidates, lo: float, hi: float) -> List[float]:
    """``lo``, the candidates strictly inside, ``hi``: sorted, the values closer than ``PLANE_RTOL (hi - lo)`` merged."""
    tol = PLANE_RTOL * (hi - lo)
    stops = [lo]
    for c in sorted(candidates):
        if c - stops[-1] >= tol and hi - c >= tol:
            stops.append(c)
    stops.append(hi)
    return stops


def _grid(stops: List[float], n_cells: Optional[int], spacing: float) -> np.ndarray:
    """The coordinates of one axis: every interval of ``stops`` split into equal cells."""
    if len(stops) == 2 and n_cells is not None:
        counts = [n_cells]
    else:
        counts = [max(1, round((hi - lo) / spacing)) for lo, hi in zip(stops[:-1], stops[1:])]
    parts = [np.array([stops[0]])]
    for (lo, hi), k in zip(zip(stops[:-1], stops[1:]), counts):
        parts.append(np.linspace(lo, hi, k + 1)[1:])          # the stops exactly
    return np.concatenate(parts)


# ---------------------------------------------------------------------------
# the box
# ---------------------------------------------------------------------------
def structured_box(lower, upper, *, cells=None, h=None, planes=None, cutouts=None):
    r"""A structured triangle (2-D) or tetrahedron (3-D) mesh of a box, with side sets.

    The box ``[lower, upper]`` is divided by a rectilinear grid and every grid
    cell is split into the Kuhn simplices along its diagonal from its lowest
    to its highest corner, the same in every cell: two triangles per
    rectangle, six tetrahedra per brick, so the mesh is conforming (the
    orientation of the simplices varies). The mesh is built from
    connectivity alone (no mesh generator), identically on every platform.

    Along each axis the grid holds ``lower``, ``upper``, the extra ``planes``
    and the faces of the ``cutouts`` (coordinates closer than ``1e-12`` times
    the extent of the axis are one plane), and every interval between
    consecutive planes is divided into equal cells:

    * with ``cells`` and no plane inside the axis, exactly ``cells`` cells;
    * otherwise ``max(1, round(length / h_axis))`` cells per interval, with
      ``h_axis = h`` or, with ``cells``, ``h_axis = (upper - lower) / cells``
      (so the count along an axis with planes can differ from ``cells``).

    Grid cells inside a cutout are left out, and with them the points that
    no remaining cell uses; the facets they expose form a side set named
    after the cutout.

    Parameters
    ----------
    lower, upper : sequence of float
        The opposite corners of the box, 2 or 3 coordinates each (the
        dimension of the mesh), ``lower < upper`` on every axis.
    cells : int or sequence of int, optional
        Cells per axis: one positive integer for all axes, or one per axis.
        Exactly one of ``cells`` and ``h`` must be given.
    h : float or sequence of float, optional
        The target cell size, one positive number for all axes or one per
        axis.
    planes : sequence or dict, optional
        Extra grid planes: one sequence of coordinates per axis (``None`` or
        empty for none), or a mapping from axes (indices or ``"x"``, ``"y"``,
        ``"z"``) to sequences of coordinates. Every plane must lie in
        ``[lower, upper]`` on its axis; planes at the ends add nothing.
    cutouts : dict or sequence, optional
        Boxes ``(lo, hi)`` to leave out, given as a mapping from side-set
        names to boxes or as a sequence of boxes (named ``"cutout0"``,
        ``"cutout1"``, ...), with ``lo < hi`` on every axis. A box may reach
        past ``[lower, upper]`` (a step or an iris cut through the walls
        without matching their coordinates): only its part inside the box
        counts, and that part must have a positive extent on every axis. The
        faces of that part inside the box are added to the grid planes.
        Overlapping cutouts are allowed: a facet exposed by both belongs to
        the first.

    Returns
    -------
    tensormesh.Mesh
        Float64 on the CPU, ``"triangle"`` cells in 2-D and ``"tetra"`` cells
        in 3-D, with the side sets ``"xmin"``, ``"xmax"``, ``"ymin"``,
        ``"ymax"`` (and ``"zmin"``, ``"zmax"`` in 3-D), the boundary facets on
        the faces of the box at ``lower`` and ``upper`` of each axis that
        remain after the cutouts, and one side set per cutout (possibly
        empty), registered with :meth:`tensormesh.Mesh.register_side_set`: disjoint, and
        together every boundary facet. Points are numbered with the first
        axis slowest, cells grid cell by grid cell.

    Raises
    ------
    TypeError
        For coordinates that are not real numbers (``bool`` included), a
        ``cells`` that is not an integer or a sequence of integers (a
        ``bool`` or a float is not), an ``h`` that is not a number, or
        ``planes`` / ``cutouts`` of another type.
    ValueError
        For ``lower`` and ``upper`` of different or unsupported lengths or
        with ``lower >= upper`` on an axis, when not exactly one of ``cells``
        and ``h`` is given, for a non-positive count or size, a per-axis
        value of the wrong length, a plane outside the box, a cutout with
        ``lo >= hi`` on an axis, without volume inside the box (empty or
        degenerate once clipped to it) or named like an outer side set, and
        when the cutouts leave no cell.

    Notes
    -----
    A cutout that touches the outer boundary removes that part of the outer
    side sets: the box ``[0, a2] × [0, b] × [0, L]`` minus the cutout
    ``(a1, 0, 0) – (a2, b, z0)`` is an H-plane step whose ``"zmin"`` is the
    narrow port ``[0, a1] × [0, b]``. Two cutouts that touch along an edge
    only leave a mesh whose cells meet along that edge.

    Examples
    --------
    .. code-block:: python

        guide = structured_box((0, 0, 0), (a, b, L), h=a / 12, planes={"z": (z1, z2)})
        iris = structured_box((0, 0, 0), (a, b, L), h=a / 16,
                              cutouts={"left": ((0, 0, z1), (w, b, z2)), "right": ((a - w, 0, z1), (a, b, z2))})
        square = structured_box((0, 0), (1, 1), cells=8)          # 2-D, 128 triangles
    """
    lower = _point(lower, "lower")
    upper = _point(upper, "upper", len(lower))
    dim = len(lower)
    for d in range(dim):
        if not lower[d] < upper[d]:
            raise ValueError(f"lower must be below upper on every axis, got {lower} and {upper}")
    if (cells is None) == (h is None):
        raise ValueError("give exactly one of cells (cells per axis) and h (the cell size)")
    counts = _per_axis(cells, dim, "cells", integer=True) if cells is not None else None
    sizes = _per_axis(h, dim, "h", integer=False) if h is not None else None
    extra = _planes(planes, lower, upper)
    boxes = _cutouts(cutouts, lower, upper)

    coords = []
    for d in range(dim):
        candidates = list(extra[d]) + [c for _, lo, hi in boxes for c in (lo[d], hi[d])]
        stops = _stops(candidates, lower[d], upper[d])
        spacing = sizes[d] if sizes is not None else (upper[d] - lower[d]) / counts[d]
        coords.append(_grid(stops, counts[d] if counts is not None else None, spacing))
    shape = tuple(len(c) for c in coords)                          # points per axis
    grid = np.stack(np.meshgrid(*(np.arange(s) for s in shape), indexing="ij"), -1).reshape(-1, dim)
    points = np.stack([coords[d][grid[:, d]] for d in range(dim)], 1)
    brick_shape = tuple(s - 1 for s in shape)
    base = np.stack(np.meshgrid(*(np.arange(s) for s in brick_shape), indexing="ij"), -1).reshape(-1, dim)
    simplices = []
    for axes in itertools.permutations(range(dim)):               # a path from the lowest to the highest corner
        corner = base.copy()
        ids = [np.ravel_multi_index(corner.T, shape)]
        for axis in axes:
            corner[:, axis] += 1
            ids.append(np.ravel_multi_index(corner.T, shape))
        simplices.append(np.stack(ids, 1))
    per_brick = len(simplices)
    cells_all = np.stack(simplices, 1)                              # [n_brick, D!, D + 1]

    # the grid cells each cutout removes: the first cutout that holds a brick's centre owns it
    owner = np.full(base.shape[0], -1, dtype=np.int64)
    if boxes:
        centre = np.stack([(coords[d][base[:, d]] + coords[d][base[:, d] + 1]) / 2 for d in range(dim)], 1)
        for c in reversed(range(len(boxes))):
            _, lo, hi = boxes[c]
            inside = np.all((centre > np.array(lo)) & (centre < np.array(hi)), axis=1)
            owner[inside] = c
    kept_bricks = np.flatnonzero(owner < 0)
    if kept_bricks.size == 0:
        raise ValueError("the cutouts leave no cell of the box")
    cells_old = cells_all[kept_bricks].reshape(-1, dim + 1)        # old point ids
    brick_of = np.repeat(kept_bricks, per_brick)                    # the grid cell of every simplex

    # side sets: a facet (opposite local vertex m) on a face of its grid cell is on the outer boundary when that
    # face is on the box's boundary, and exposed by a cutout when the grid cell across the face is removed
    sides = {name: [] for pair in AXIS_SIDES[:dim] for name in pair}
    sides.update({name: [] for name, _, _ in boxes})
    vertex_grid = grid[cells_old]                                    # [E, D + 1, D]
    cell_base = base[brick_of]                                       # [E, D]
    element = np.arange(cells_old.shape[0])
    for m in range(dim + 1):
        facet = vertex_grid[:, [q for q in range(dim + 1) if q != m], :]    # [E, D, D]
        flat = (facet == facet[:, :1, :]).all(1)                    # [E, D]: the facet lies in a grid plane of axis d
        for d in range(dim):
            for side, step in ((0, 0), (1, 1)):
                face = flat[:, d] & (facet[:, 0, d] == cell_base[:, d] + step)
                if not face.any():
                    continue
                neighbour = cell_base[face].copy()
                neighbour[:, d] += 2 * step - 1
                beyond = (neighbour[:, d] < 0) | (neighbour[:, d] >= brick_shape[d])
                ids = element[face]
                sides[AXIS_SIDES[d][side]].append(np.stack([ids[beyond], np.full(int(beyond.sum()), m)], 1))
                if boxes and not beyond.all():
                    inner_ids = ids[~beyond]
                    across = owner[np.ravel_multi_index(neighbour[~beyond].T, brick_shape)]
                    for c, (name, _, _) in enumerate(boxes):
                        hit = across == c
                        if hit.any():
                            sides[name].append(np.stack([inner_ids[hit], np.full(int(hit.sum()), m)], 1))

    used = np.unique(cells_old)
    if used.size < points.shape[0]:                                  # points of removed cells only: renumber
        renumber = np.full(points.shape[0], -1, dtype=np.int64)
        renumber[used] = np.arange(used.size)
        points, cells_new = points[used], renumber[cells_old]
    else:
        cells_new = cells_old
    element_type = "triangle" if dim == 2 else "tetra"
    mesh = Mesh(meshio.Mesh(points=points, cells=[(element_type, cells_new)]))
    for name, parts in sides.items():
        pairs = np.concatenate(parts) if parts else np.zeros((0, 2), dtype=np.int64)
        pairs = pairs[np.lexsort((pairs[:, 0], pairs[:, 1]))]        # by local facet, then by cell
        mesh.register_side_set(name, {element_type: torch.from_numpy(np.ascontiguousarray(pairs, dtype=np.int64))})
    return mesh


# ---------------------------------------------------------------------------
# selections
# ---------------------------------------------------------------------------
def _single_cell_type(mesh) -> torch.Tensor:
    if not isinstance(mesh, Mesh):
        raise TypeError(f"mesh must be a tensormesh.Mesh, got {type(mesh).__name__}")
    elements = mesh.elements()
    if not isinstance(elements, torch.Tensor):
        raise ValueError(f"the mesh must have one cell type, got {list(elements)}")
    return elements


def _tolerance(points: torch.Tensor) -> float:
    if points.shape[0] == 0:
        return 0.0
    return COORDINATE_RTOL * float((points.max(0).values - points.min(0).values).max())


def box_cells(mesh, lower, upper) -> torch.Tensor:
    r"""The cells of ``mesh`` inside the box ``[lower, upper]``.

    A cell is inside when all its nodes lie in the closed box, and outside
    when all its nodes lie on the far side of one of the box's planes, both
    within ``1e-9`` times the largest extent of the mesh; any other cell
    straddles the box, which is an error (build the mesh with grid planes on
    the faces of the box, e.g. :func:`structured_box` with ``planes``). The
    nodes of high-order cells count.

    Parameters
    ----------
    mesh : tensormesh.Mesh
        A mesh with one cell type.
    lower, upper : sequence of float
        The corners of the box, one coordinate per axis of the mesh,
        ``lower <= upper``; infinite values bound nothing on their axis.

    Returns
    -------
    torch.Tensor
        ``[E]`` bool on the device of the mesh: ``True`` for the cells inside
        (for a material coefficient, ``torch.where(inside, eps, 1)``).

    Raises
    ------
    TypeError
        For a mesh that is not a :class:`tensormesh.Mesh`, or corners that are not
        real numbers.
    ValueError
        For a mesh with several cell types, corners of the wrong length or
        with ``lower > upper`` on an axis, and when a cell straddles the box.
    """
    elements = _single_cell_type(mesh)
    points = mesh.points.detach().to(torch.float64)
    dim = points.shape[1]
    lo, hi = _bounds_inf(lower, upper, dim, "the box")
    tol = _tolerance(points)
    lo, hi = lo.to(points.device), hi.to(points.device)
    x = points[elements.to(points.device)]                         # [E, nodes, D]
    inside = ((x >= lo - tol) & (x <= hi + tol)).all(-1).all(-1)
    outside = ((x <= lo + tol).all(1) | (x >= hi - tol).all(1)).any(-1)
    straddling = ~(inside | outside)
    if bool(straddling.any()):
        first = int(torch.nonzero(straddling)[0])
        raise ValueError(f"{int(straddling.sum())} cells straddle the box ({tuple(lo.tolist())}, "
                         f"{tuple(hi.tolist())}), the first is cell {first}: build the mesh with grid planes on the "
                         f"faces of the box (structured_box(..., planes=...))")
    return inside.to(elements.device)


def _bounds_inf(lower, upper, dim: int, what: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """The corners ``(lo, hi)`` of a box as float64 tensors; infinite coordinates bound nothing, nan is refused."""
    def coordinates(value, name):
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().reshape(-1).tolist()
        if isinstance(value, (str, bytes)) or not isinstance(value, (Sequence, np.ndarray)):
            raise TypeError(f"{name} must be a sequence of real numbers, got {value!r}")
        out = []
        for i, v in enumerate(value):
            if isinstance(v, bool) or not isinstance(v, numbers.Real):
                raise TypeError(f"{name}[{i}] must be a real number, got {v!r}")
            if math.isnan(float(v)):
                raise ValueError(f"{name}[{i}] must not be nan")
            out.append(float(v))
        if len(out) != dim:
            raise ValueError(f"{name} must have {dim} coordinates (one per axis), got {len(out)}")
        return out
    lo = coordinates(lower, f"the lower corner of {what}")
    hi = coordinates(upper, f"the upper corner of {what}")
    if any(a > b for a, b in zip(lo, hi)):
        raise ValueError(f"the lower corner of {what} must not be above its upper corner, got {lo} and {hi}")
    return torch.tensor(lo, dtype=torch.float64), torch.tensor(hi, dtype=torch.float64)


def plane_facets(mesh, axis, coord, bounds=None) -> torch.Tensor:
    r"""The facets of ``mesh`` on the coordinate plane ``x[axis] = coord``, boundary and interior ones.

    A facet is on the plane when all its corners are, within ``1e-9`` times
    the largest extent of the mesh (the corners of curved facets are tested,
    not their interior nodes). On a periodic mesh the corners are read at the
    representative points of the identification.

    Parameters
    ----------
    mesh : tensormesh.Mesh
        A triangle or tetrahedron mesh (its :attr:`tensormesh.Mesh.entities` give the
        facets: edges in 2-D, faces in 3-D).
    axis : int or str
        ``0 .. D - 1``, or ``"x"``, ``"y"``, ``"z"``.
    coord : float
        The coordinate of the plane.
    bounds : tuple, optional
        A box ``(lo, hi)`` (two points, one coordinate per axis; infinite
        values bound nothing) that the corners of the selected facets must
        also lie in, e.g. ``((0, 0, z0), (w, b, z0))`` for the facets of a
        thin iris on ``0 <= x <= w``.

    Returns
    -------
    torch.Tensor
        ``[F]`` long, ascending facet ids (the numbering of
        ``mesh.entities``, as facet selectors take them), on the device of
        the entities; empty when no facet lies there.

    Raises
    ------
    TypeError
        For an ``axis`` that is not an integer or an axis name, a ``coord``
        that is not a real number, or ``bounds`` that are not a pair of
        points.
    ValueError
        For an axis out of range, ``bounds`` of the wrong length or with
        ``lo > hi`` on an axis.
    """
    if not isinstance(mesh, Mesh):
        raise TypeError(f"mesh must be a tensormesh.Mesh, got {type(mesh).__name__}")
    ent = mesh.entities
    dim = ent.dim
    axis = _axis(axis, dim)
    coord = _real(coord, "coord")
    points = mesh.points.detach().to(torch.float64)
    tol = _tolerance(points)
    corners = points[ent.facets.to(points.device)]                 # [n_facet, D, D]
    on = ((corners[..., axis] - coord).abs() <= tol).all(-1)
    if bounds is not None:
        try:
            lower, upper = bounds
        except (TypeError, ValueError):
            raise TypeError(f"bounds must be a box (lo, hi) of two points, got {bounds!r}") from None
        lo, hi = _bounds_inf(lower, upper, dim, "bounds")
        lo, hi = lo.to(points.device), hi.to(points.device)
        on = on & ((corners >= lo - tol) & (corners <= hi + tol)).all(-1).all(-1)
    return torch.nonzero(on).reshape(-1).to(device=ent.facets.device, dtype=torch.long)
