r"""Point identifications of periodic meshes (internal helpers of :class:`~tensormesh.Mesh`).

:meth:`tensormesh.Mesh.identify_points` stores a map of point ids,
:meth:`tensormesh.Mesh.make_periodic` builds it from translations: the
candidates (the corner points of the boundary facets), the matcher (a
KD-tree on the CPU in float64), and the geometric checks of the glued
facets (G1: translates of each other; G2: no facet of a periodic side left
unglued, a warning). The topological checks live in
:class:`~tensormesh.mesh.MeshEntities`, which numbers the quotient.
"""
import itertools
import math
import numbers
import warnings
from collections.abc import Sequence
from functools import lru_cache
from typing import List, Optional, Tuple

import numpy as np
import torch

from ..element import Tetrahedron, Triangle, element_type2element, element_type2order
from .entities import MeshEntities, _components, _embeds, _facet_keys, _group

__all__: List[str] = []

FLOAT64 = torch.float64
CPU = torch.device("cpu")


# ---------------------------------------------------------------------------
# arguments
# ---------------------------------------------------------------------------
#: the highest order of tetrahedra for which ``Tetrahedron.get_basis`` gives the reference nodes (8.7, 9.4)
MAX_TETRAHEDRON_ORDER = 4


def _entry_kinds(entries) -> set:
    """The kinds of the leaves of a Python sequence: ``"bool"``, ``"integer"``, ``"real"``, ``"complex"``, ``"other"``.

    Python's ``bool`` is an ``int``, and ``torch.as_tensor`` widens booleans mixed with numbers to the
    numbers' dtype; the leaves are therefore classified one by one, by type, 0-d tensors by dtype (on any
    device, with or without grad). NumPy's ``timedelta64`` is an integer type to :mod:`numbers` and is
    excluded explicitly.
    """
    kinds = set()
    for kind in set(map(type, entries)):
        if issubclass(kind, (bool, np.bool_)):
            kinds.add("bool")
        elif issubclass(kind, torch.Tensor):
            for e in entries:
                if isinstance(e, torch.Tensor):
                    if e.dim() != 0:
                        kinds.add("other")
                    elif e.dtype == torch.bool:
                        kinds.add("bool")
                    elif e.is_complex():
                        kinds.add("complex")
                    else:
                        kinds.add("real" if e.is_floating_point() else "integer")
        elif issubclass(kind, (np.datetime64, np.timedelta64)):
            kinds.add("other")
        elif issubclass(kind, numbers.Integral):
            kinds.add("integer")
        elif issubclass(kind, numbers.Real):
            kinds.add("real")
        elif issubclass(kind, numbers.Complex):
            kinds.add("complex")
        else:
            kinds.add("other")
    return kinds


class _Ragged(Exception):
    """A nested sequence whose rows differ in shape."""


def _walk(value) -> Tuple[tuple, list]:
    """``(shape, leaves)`` of a value nested in sequences; see :func:`_python_entries`."""
    if isinstance(value, torch.Tensor):
        if value.dim() == 0:
            return (), [value]
        items = list(value.unbind(0))
    elif isinstance(value, np.ndarray):
        if value.ndim == 0:
            return (), [value[()]]                       # the NumPy scalar (or object) it holds
        items = list(value)
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        items = list(value)
    else:
        return (), [value]
    if not items:
        tail = tuple(value.shape[1:]) if isinstance(value, (torch.Tensor, np.ndarray)) else ()
        return (0,) + tail, []
    if all(issubclass(kind, (numbers.Number, np.generic)) for kind in set(map(type, items))):
        return (len(items),), items                      # a row of numbers: no call per entry
    parts = [_walk(item) for item in items]
    shape = parts[0][0]
    if any(part[0] != shape for part in parts):
        raise _Ragged
    return (len(items),) + shape, [leaf for _, leaves in parts for leaf in leaves]


def _python_entries(value):
    """``(shape, flat leaves)`` of a Python sequence, possibly nested (or of a NumPy object array), or ``None``.

    Lists, tuples and other sequences (``range``, ...) are walked, as are tensors and NumPy arrays nested in
    them (row by row); numbers, NumPy scalars, 0-d tensors and other objects are leaves, kept as they are.
    NumPy's array coercion is never used: it would call ``Tensor.__array__`` on tensor leaves, which needs a
    CPU tensor without grad of a dtype NumPy has (not CUDA, not bfloat16). ``None`` if the nesting is not
    rectangular.
    """
    try:
        return _walk(value)
    except _Ragged:
        return None


def _leaf_value(leaf):
    """A leaf as a Python number: a 0-d tensor through ``item()`` (exact for every real dtype, any device)."""
    return leaf.detach().item() if isinstance(leaf, torch.Tensor) else leaf


def point_map(image, n_points: int, device) -> torch.Tensor:
    r"""``image`` of :meth:`Mesh.identify_points` as a long tensor ``[n_points]`` on ``device``.

    Tensors and typed NumPy arrays are judged by their dtype; Python
    sequences entry by entry, so that a boolean among integers is not
    widened into a point id and an integer beyond the range of int64 is an
    id out of range like any other.

    Raises
    ------
    TypeError
        For floating, boolean or complex data (a single boolean entry of a
        Python sequence included; typed data also when empty, an empty Python
        sequence being accepted), or values that are not integers.
    ValueError
        For a shape other than ``[n_points]``.
    IndexError
        For ids outside ``[0, n_points)``.
    """
    def check_shape(shape):
        if len(shape) != 1 or shape[0] != n_points:
            raise ValueError(f"image must have the shape [n_points] = [{n_points}], got {list(shape)}")

    def out_of_range(lo, hi):
        return IndexError(f"image holds point ids outside [0, {n_points}): min {lo}, max {hi}")

    if isinstance(image, np.ndarray) and image.dtype.kind != "O":
        if image.dtype.kind not in "iu":
            raise TypeError(f"image must hold integer point ids, got a NumPy array of {image.dtype}")
        check_shape(image.shape)
        if image.size and (int(image.min()) < 0 or int(image.max()) >= n_points):   # also for uint64
            raise out_of_range(int(image.min()), int(image.max()))
        return torch.as_tensor(image.astype(np.int64)).to(device=device).clone()
    if isinstance(image, torch.Tensor):
        ids = image.detach()
        if ids.dtype == torch.bool or ids.is_floating_point() or ids.is_complex():
            raise TypeError(f"image must hold integer point ids, got {ids.dtype}")
        check_shape(tuple(ids.shape))
        if not ids.dtype.is_signed and ids.dtype != torch.uint8:        # wide unsigned: compare in NumPy
            values = ids.cpu().numpy()
            if values.size and int(values.max()) >= n_points:
                raise out_of_range(int(values.min()), int(values.max()))
        elif ids.numel() and (int(ids.min()) < 0 or int(ids.max()) >= n_points):
            raise out_of_range(int(ids.min()), int(ids.max()))
        return ids.to(device=device, dtype=torch.long).clone()
    found = _python_entries(image)
    if found is None:
        raise TypeError(f"image must be an integer tensor, array or sequence of point ids, got a ragged "
                        f"{type(image).__name__}")
    shape, entries = found
    kinds = _entry_kinds(entries)
    if kinds - {"integer"}:
        names = ", ".join(sorted(kinds - {"integer"}))
        raise TypeError(f"image must hold integer point ids, got entries of the kinds: {names}")
    check_shape(shape)
    ids = [int(_leaf_value(e)) for e in entries]                 # Python integers: no overflow, any device
    if ids and (min(ids) < 0 or max(ids) >= n_points):
        raise out_of_range(min(ids), max(ids))
    return torch.as_tensor(np.array(ids, dtype=np.int64)).to(device=device).clone()


def simplex_cell(mesh, method: str):
    """The cell class and order of a mesh of triangles or tetrahedra of one type, else ``NotImplementedError``.

    Tetrahedra of order 5 and above are rejected too: ``Tetrahedron.get_basis`` gives no reference nodes for them
    (8.7), and the translation check of the glued facets reads the nodes there (9.4).
    """
    element_type = mesh.default_element_type
    cell = None
    if isinstance(element_type, str):
        try:
            cell = element_type2element(element_type)
        except (KeyError, IndexError):
            cell = None
    if cell not in (Triangle, Tetrahedron):
        raise NotImplementedError(
            f"{method}: only meshes of triangles or tetrahedra of one type are supported ('triangle', "
            f"'triangle6', ..., 'tetra', 'tetra10', ...), but the cells of this mesh are {element_type!r}"
        )
    order = element_type2order[element_type]
    if cell is Tetrahedron and order > MAX_TETRAHEDRON_ORDER:
        raise NotImplementedError(
            f"{method}: tetrahedra of order {order} ('{element_type}') are not supported: tetrahedra of order "
            f"{MAX_TETRAHEDRON_ORDER + 1} and above have no reference nodes (Tetrahedron.get_basis), which the check "
            f"that glued facets are translates of each other reads; identify_points works on these meshes"
        )
    return cell, order


def translation_vectors(translations, dim: int) -> torch.Tensor:
    r"""The translations of :meth:`Mesh.make_periodic` as a float64 CPU tensor ``[k, D]``.

    Tensors keep their own values (any real dtype, converted to float64);
    typed NumPy arrays of numbers are converted to float64; Python sequences
    are read leaf by leaf, directly in float64 (``torch.as_tensor`` would
    round Python floats to the default dtype, float32, first: a period of
    ``0.3`` or ``2π`` would miss by ``1e-8`` and ``1e40`` would overflow),
    0-d tensors among them exactly from their own dtype, on any device and
    with or without grad (a length computed from the points of the mesh).

    Raises
    ------
    TypeError
        For boolean (also one boolean among numbers), complex or non-numeric
        values, NumPy arrays of dates, durations, strings or records included
        (also when empty).
    ValueError
        If none is given, for a shape other than ``[D]`` (with a hint for a
        single ``[k, D]`` matrix), for a zero vector and for NaN or infinite
        entries.
    """
    if len(translations) == 0:
        raise ValueError("make_periodic: no translation given; pass one or more, e.g. "
                         "mesh.make_periodic([Lx, 0], [0, Ly])")
    vectors = []
    for k, a in enumerate(translations):
        name = f"make_periodic: translation {k}"
        if isinstance(a, torch.Tensor):
            if a.dtype == torch.bool or a.is_complex():
                raise TypeError(f"{name} must be real, got {a.dtype}")
            t = a.detach()
        elif isinstance(a, np.ndarray) and a.dtype.kind != "O":
            if a.dtype.kind not in "iuf":                  # booleans, complex numbers, dates, strings, records
                raise TypeError(f"{name} must be real, got a NumPy array of {a.dtype}")
            t = torch.as_tensor(a.astype(np.float64))
        else:
            found = _python_entries(a)
            if found is None:
                raise TypeError(f"{name} must be a sequence, array or tensor of {dim} real numbers, got a ragged "
                                f"{type(a).__name__}")
            shape, entries = found
            kinds = _entry_kinds(entries)
            if kinds - {"integer", "real"}:
                names = ", ".join(sorted(kinds - {"integer", "real"}))
                raise TypeError(f"{name} must be a sequence, array or tensor of {dim} real numbers, got entries of "
                                f"the kinds: {names}")
            try:
                values = [float(_leaf_value(e)) for e in entries]     # float64, never through float32
            except OverflowError:                                      # an integer beyond the float64 range
                raise ValueError(f"{name} has infinite entries") from None
            t = torch.tensor(values, dtype=FLOAT64).reshape(shape)
        if len(translations) == 1 and t.dim() == 2 and t.shape[-1] == dim:
            raise ValueError(
                f"make_periodic: got one [k, D] = {list(t.shape)} matrix; pass every translation as an argument of "
                f"its own: mesh.make_periodic(*translations), e.g. mesh.make_periodic([Lx, 0], [0, Ly])"
            )
        if t.dim() != 1 or t.shape[0] != dim:
            raise ValueError(f"{name} must have the shape [D] = [{dim}], got {list(t.shape)}")
        t = t.to(device=CPU, dtype=FLOAT64)
        if not bool(torch.isfinite(t).all()):
            raise ValueError(f"{name} has NaN or infinite entries: {t.tolist()}")
        if not bool((t != 0).any()):
            raise ValueError(f"{name} is zero")
        vectors.append(t)
    return torch.stack(vectors)


def tolerance(tol) -> Optional[float]:
    r"""An explicit ``tol``: a real Python number or a 0-d real tensor, positive and finite.

    Raises
    ------
    TypeError
        For anything else (``bool``, complex, strings, tensors that are not
        0-d, a one-element 1-D tensor included).
    ValueError
        For values that are not positive or not finite.
    """
    if tol is None:
        return None
    if isinstance(tol, torch.Tensor):
        if tol.dim() != 0 or tol.dtype == torch.bool or tol.is_complex():
            raise TypeError(f"make_periodic: tol must be a real number or a 0-d real tensor, got a {tol.dtype} "
                            f"tensor of the shape {list(tol.shape)}")
        value = float(tol.detach().item())
    elif isinstance(tol, (bool, np.bool_, np.datetime64, np.timedelta64)) or not isinstance(tol, numbers.Real):
        raise TypeError(f"make_periodic: tol must be a real number or a 0-d real tensor, got {type(tol).__name__}")
    else:
        try:
            value = float(tol)
        except OverflowError:                                          # an integer beyond the float64 range
            value = math.inf if tol > 0 else -math.inf
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"make_periodic: tol must be a positive finite number, got {value}")
    return value


def default_tolerance(points: torch.Tensor) -> float:
    r"""``eps^{3/4} · max(diagonal of the bounding box, largest absolute coordinate)``.

    ``eps`` is the machine epsilon of the dtype of the points.

    Raises
    ------
    ValueError
        If that scale is zero (every point at the origin) or not finite.
    """
    x = points.detach().to(FLOAT64)
    diagonal = float(torch.linalg.vector_norm(x.amax(0) - x.amin(0)))
    largest = float(x.abs().max())
    scale = max(diagonal, largest)
    if not (math.isfinite(scale) and scale > 0):
        raise ValueError(f"make_periodic: the default tolerance is eps^(3/4) times the size of the mesh, which is "
                         f"{scale} (every point at the origin, or points that are not finite); pass tol")
    return torch.finfo(points.dtype).eps ** 0.75 * scale


# ---------------------------------------------------------------------------
# candidates and matching
# ---------------------------------------------------------------------------
def boundary_corners(corners: torch.Tensor, n_points: int) -> torch.Tensor:
    r"""The corner points of the facets that have one cell, on the device of ``corners``.

    ``corners``: ``[E, D + 1]``, the corner columns of the connectivity. The
    facets are grouped by their sorted corner ids (``O(E log E)``); returns
    the point ids, ascending.

    Raises
    ------
    ValueError
        If the connectivity references points outside ``[0, n_points)``.
    """
    n_cell, nv = corners.shape
    device = corners.device
    if n_cell == 0:
        return torch.zeros(0, dtype=torch.long, device=device)
    if int(corners.min()) < 0 or int(corners.max()) >= n_points:
        raise ValueError(f"make_periodic: the connectivity references points outside [0, {n_points})")
    sorted_corners = torch.sort(corners, dim=1).values
    keep = [[r for r in range(nv) if r != k] for k in range(nv)]
    rank = torch.arange(nv, device=device).expand(n_cell, nv)
    order, starts, counts, _ = _group(_facet_keys(sorted_corners, rank, keep, max(n_points, 1)))
    single = order[starts[counts == 1]]                     # occurrence e * nv + k of every boundary facet
    del order, starts, counts
    cells = torch.div(single, nv, rounding_mode="floor")
    keep_t = torch.tensor(keep, dtype=torch.long, device=device)
    on_boundary = torch.zeros(n_points, dtype=torch.bool, device=device)
    on_boundary[sorted_corners[cells[:, None], keep_t[single - cells * nv]].reshape(-1)] = True
    return torch.nonzero(on_boundary).reshape(-1)


#: candidates queried per call of the KD-tree: an ambiguous point stops the matching after its chunk
_QUERY_CHUNK = 8192


def _describe(points: torch.Tensor, ids, p: int) -> str:
    return f"{int(ids[p])} at {[float(v) for v in points[p]]}"


def _two_partners(name: str, points, ids, p: int, sign: str, q: int, r: int, tol: float) -> ValueError:
    return ValueError(
        f"make_periodic: {name}: the point {_describe(points, ids, p)} has two {sign}a partners, the points "
        f"{int(ids[int(q)])} and {int(ids[int(r)])}, within tol = {tol:.3g}: tol is too large"
    )


def match(x: np.ndarray, ids: torch.Tensor, vectors: torch.Tensor, tol: float) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    r"""The pairs ``(i, j)`` of candidates with ``max_d |(x_j − x_i)_d − a_d| ≤ tol``, for every translation ``a``.

    ``x``: ``[n_b, D]`` float64 coordinates of the candidates on the CPU,
    ``ids``: their point ids (on the device of the mesh). For each
    translation, the two nearest candidates in the ``ℓ∞`` norm to ``x_i + a``
    and to ``x_i − a`` are queried from a KD-tree of the candidates, shifted
    by their componentwise minimum; a pair is accepted by the symmetric
    predicate above, evaluated on the returned candidates in both
    directions, so that a pair found forwards is also found backwards.

    The queries carry the upper bound ``tol + 16 eps S`` on the distance
    (``S`` bounds the shifted coordinates and the translation): a returned
    candidate satisfies the predicate only below it, so the bound changes no
    result, but it stops the search early when ``x_i ± a`` lies away from
    every candidate, where a KD-tree in the ``ℓ∞`` norm otherwise visits every
    candidate at the same (tied) distance. A query is expensive only when
    many candidates lie within the bound, that is, when the point has two
    partners: the candidates are queried in chunks, and a point whose two
    nearest candidates both satisfy the predicate raises at the end of its
    chunk, so that a ``tol`` far too large fails fast.

    Returns
    -------
    list of (torch.Tensor, torch.Tensor)
        Per translation, the point ids ``(sources, targets)`` of the pairs,
        long tensors on the device of ``ids``.

    Raises
    ------
    ValueError
        For a translation without any pair; a point with two ``+a`` or two
        ``−a`` partners; a point with both a ``+a`` and a ``−a`` partner.
    """
    from scipy.spatial import cKDTree

    n_b = x.shape[0]
    original = x
    x = x - x.min(axis=0)                     # no cancellation on boxes far from the origin
    tree = cKDTree(x)
    eps = np.finfo(np.float64).eps
    span = float(np.abs(x).max()) if n_b else 0.0
    pairs = []
    for k, vector in enumerate(vectors):
        a = vector.numpy()
        name = f"translation {k} {[float(v) for v in a]}"
        bound = tol + 16 * eps * (span + float(np.abs(a).max()))

        def holds(i, j):                     # the one predicate, for both directions
            return np.max(np.abs((x[j] - x[i]) - a), axis=1) <= tol

        found = [np.zeros(0, dtype=np.int64)]
        for start in range(0, n_b, _QUERY_CHUNK):
            rows = np.arange(start, min(start + _QUERY_CHUNK, n_b))
            own = np.repeat(rows, 2)
            # forward: the rows are sources and the returned candidates targets; backward the other way round
            for sign, shift in (("+", a), ("-", -a)):
                _, returned = tree.query(x[rows] + shift, k=2, p=np.inf, distance_upper_bound=bound)
                other = returned.reshape(-1)
                ok = other < n_b                                # n_b: no candidate within the bound
                i, j = (own, other) if sign == "+" else (other, own)
                ok[ok] = holds(i[ok], j[ok])
                twice = ok.reshape(-1, 2).all(1)                # both nearest candidates are partners
                if twice.any():
                    r = int(np.nonzero(twice)[0][0])
                    raise _two_partners(name, original, ids, int(rows[r]), sign, returned[r, 0], returned[r, 1], tol)
                found.append(i[ok] * n_b + j[ok])
        found = np.unique(np.concatenate(found))
        src, dst = found // n_b, found % n_b
        if src.size == 0:
            raise ValueError(
                f"make_periodic: {name} is a translation without any pair: no two boundary corner points x_i, x_j "
                f"have |x_j - x_i - a|_inf <= tol = {tol:.3g}, so it does not map a side of the mesh onto another "
                f"one (or tol is too small)"
            )
        for column, sign, other in ((src, "+", dst), (dst, "-", src)):
            values, counts = np.unique(column, return_counts=True)
            if (counts > 1).any():
                p = int(values[counts > 1][0])
                partners = other[column == p][:2]
                raise _two_partners(name, original, ids, p, sign, partners[0], partners[1], tol)
        both = np.intersect1d(src, dst)
        if both.size:
            p = int(both[0])
            raise ValueError(
                f"make_periodic: {name}: the point {_describe(original, ids, p)} has both a +a partner (point "
                f"{int(ids[int(dst[src == p][0])])}) and a -a partner (point {int(ids[int(src[dst == p][0])])}): "
                f"the translation is a fraction of the period"
            )
        device = ids.device
        pairs.append((ids[torch.from_numpy(src).to(device)], ids[torch.from_numpy(dst).to(device)]))
    return pairs


# ---------------------------------------------------------------------------
# G1: the two copies of every glued facet are translates of each other
# ---------------------------------------------------------------------------
@lru_cache()
def lattice_slots(cell, order: int) -> torch.Tensor:
    r"""``[len(EMBEDS), n_lattice]``: the node of the cell at each point of the facet lattice, per embedding.

    The canonical lattice of order ``m`` of a facet is the points with
    barycentric coordinates ``k / m`` (``k`` integer, ``Σ k = m``) over the
    facet's canonical vertices; embedded with ``loc = EMBEDS[c]`` (canonical
    vertex ``a`` is local vertex ``loc[a]``) it is a set of reference nodes
    of the cell of order ``m``, matched exactly in integer coordinates.
    Tetrahedra of order 5 and above raise :class:`NotImplementedError` (their
    reference nodes are not available, 8.7).
    """
    if cell is Tetrahedron and order > MAX_TETRAHEDRON_ORDER:
        raise NotImplementedError(f"make_periodic: tetrahedra of order {order} have no reference nodes "
                                  f"(Tetrahedron.get_basis), so their facet lattice has no slot table")
    with torch.inference_mode(False):                 # cached: never an inference tensor
        reference = cell.get_basis(order, FLOAT64)                         # [n_geom, D]
        nodes = {}
        for b, row in enumerate(torch.round(reference * order).long().tolist()):
            nodes[tuple(row)] = b
        vertices = torch.round(cell.points.to(FLOAT64)).long().tolist()  # 0/1 entries
        dim = cell.dim
        lattice = [k for k in itertools.product(range(order + 1), repeat=dim) if sum(k) == order]
        slots = []
        for loc in _embeds(dim):
            row = []
            for k in lattice:
                point = tuple(sum(k[a] * vertices[loc[a]][d] for a in range(dim)) for d in range(dim))
                if point not in nodes:
                    raise NotImplementedError(f"make_periodic: the reference nodes of {cell.__name__} of order {order} "
                                              f"do not contain the equispaced lattice of its facets")
                row.append(nodes[point])
            slots.append(row)
        return torch.tensor(slots, dtype=torch.long)


def _adjugate(A: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Adjugate and determinant of ``[..., D, D]``, ``D`` 2 or 3 (``A @ adj = det · I``)."""
    if A.shape[-1] == 2:
        a, b, c, d = A[..., 0, 0], A[..., 0, 1], A[..., 1, 0], A[..., 1, 1]
        return torch.stack([torch.stack([d, -b], -1), torch.stack([-c, a], -1)], -2), a * d - b * c
    r0, r1, r2 = A[..., 0, :], A[..., 1, :], A[..., 2, :]
    adj = torch.stack([torch.linalg.cross(r1, r2), torch.linalg.cross(r2, r0), torch.linalg.cross(r0, r1)], -1)
    return adj, (r0 * adj[..., 0]).sum(-1)


def _facet_name(ent: MeshEntities, f: int) -> str:
    cells = ent.facet_cells[f].tolist()
    return f"periodic facet {f} (classes of the points {ent.facets[f].tolist()}, cells {cells[0]} and {cells[1]})"


def check_translates(mesh, ent: MeshEntities, cell, order: int, tol: float) -> None:
    r"""G1: the two copies of every periodic facet are translates of each other, facing each other.

    At the canonical facet lattice of order ``m`` (the nodes, gathered by
    node index through :func:`lattice_slots`), ``d_q = x_minus(q) −
    x_plus(q)`` must stay within ``2 tol`` of the componentwise midrange
    ``d_f`` (``ℓ∞``), with ``|d_f|_∞ > 2 tol``, and the unit outward normals
    ``J_K^{-T} N̂_out`` of the two cells at the facet centroid must satisfy
    ``n_minus · n_plus < 0``. Detached, in float64.

    Raises
    ------
    ValueError
        Naming the first periodic facet that fails.
    """
    facets = ent.periodic_facets
    if facets.numel() == 0:
        return
    device = facets.device
    elements = mesh.elements().detach().long()
    points = mesh.points.detach().to(FLOAT64)
    slots = lattice_slots(cell, order).to(device)
    cells, embed = ent.facet_cells[facets], ent.facet_embed[facets]
    nodes_m = elements[cells[:, 0, None].to(elements.device), slots[embed[:, 0]].to(elements.device)]
    nodes_p = elements[cells[:, 1, None].to(elements.device), slots[embed[:, 1]].to(elements.device)]
    d = points[nodes_m.to(points.device)] - points[nodes_p.to(points.device)]          # [F, Q, D]
    shift = 0.5 * (d.amax(1) + d.amin(1))                                               # midrange d_f
    spread = (d - shift[:, None]).abs().amax((1, 2))
    bad = spread > 2 * tol
    if bool(bad.any()):
        i = int(torch.nonzero(bad)[0, 0])
        raise ValueError(
            f"make_periodic: the two copies of the {_facet_name(ent, int(facets[i]))} are not translates of each "
            f"other: the vectors between their points vary by {float(spread[i]):.3g} > 2 tol = {2 * tol:.3g} (the "
            f"identification pairs facets that do not match, or the higher-order nodes differ)"
        )
    small = shift.abs().amax(1) <= 2 * tol
    if bool(small.any()):
        i = int(torch.nonzero(small)[0, 0])
        raise ValueError(
            f"make_periodic: the two copies of the {_facet_name(ent, int(facets[i]))} coincide (shift "
            f"{shift[i].tolist()}, within 2 tol = {2 * tol:.3g})"
        )
    # unit outward normals J_K^{-T} N̂_out of both cells at the centroid of the facet
    dim, nv = cell.dim, cell.n_vertex
    with torch.inference_mode(False):
        reference = cell.points.to(FLOAT64)
        centroids = torch.stack([reference[[v for v in range(nv) if v != m]].mean(0) for m in range(nv)])
        dN = cell.get_basis_grad_fns(order, FLOAT64, CPU).map(centroids).to(points.device)   # [nv, D, n_geom]
        reference_normal = cell.get_outwards_facet_normal(FLOAT64, CPU).to(points.device)    # [nv, D]
    normals = []
    for side in (0, 1):
        m = ent.facet_local[facets, side].to(points.device)
        coords = points[elements[cells[:, side].to(elements.device)].to(points.device)]      # [F, n_geom, D]
        Jt = torch.einsum("fib,fbj->fij", dN[m], coords)                                    # ∂x_j / ∂ξ_i
        adj, det = _adjugate(Jt)
        n = torch.einsum("fij,fj->fi", adj, reference_normal[m]) / det[:, None]           # Jt^{-1} N̂ = J^{-T} N̂
        normals.append(n / torch.linalg.vector_norm(n, dim=-1, keepdim=True))
    dot = (normals[0] * normals[1]).sum(-1)
    bad = ~(dot < 0)
    if bool(bad.any()):
        i = int(torch.nonzero(bad)[0, 0])
        raise ValueError(
            f"make_periodic: the two copies of the {_facet_name(ent, int(facets[i]))} face the same way: the "
            f"outward normals of their cells give n_minus . n_plus = {float(dot[i]):.3g} >= 0 (two copies of a "
            f"periodic side are glued only where the mesh lies on opposite sides of them)"
        )


# ---------------------------------------------------------------------------
# G2: facets of a periodic side left unglued (a warning)
# ---------------------------------------------------------------------------
def warn_unglued(ent: MeshEntities, corners: torch.Tensor, pairs, n_points: int) -> None:
    r"""G2: warn about boundary facets that lie on a periodic side but were not glued.

    For a translation ``a``, a remaining boundary facet is ``+a``-matched
    when all its corners have a ``+a`` partner, ``−a``-matched likewise; a
    ``+a``-matched facet is flagged when every ``+a`` partner of its corners
    is a corner of some ``−a``-matched remaining boundary facet, and
    symmetrically. Flagged facets give one :class:`UserWarning`.
    """
    boundary = ent.boundary_facets
    if boundary.numel() == 0:
        return
    device = corners.device
    nv = corners.shape[1]
    keep_local = torch.tensor([[v for v in range(nv) if v != m] for m in range(nv)], dtype=torch.long,
                              device=device)
    rows = boundary.to(device)
    cells = ent.facet_cells[rows, 0].to(device)
    facet_corners = corners[cells[:, None], keep_local[ent.facet_local[rows, 0].to(device)]]  # [nb, D]
    flagged = torch.zeros(rows.shape[0], dtype=torch.bool, device=device)
    for src, dst in pairs:
        src, dst = src.to(device), dst.to(device)
        plus = torch.full((n_points,), -1, dtype=torch.long, device=device)
        minus = torch.full_like(plus, -1)
        plus[src], minus[dst] = dst, src
        to_plus, to_minus = plus[facet_corners], minus[facet_corners]
        plus_matched, minus_matched = (to_plus >= 0).all(1), (to_minus >= 0).all(1)
        if not (bool(plus_matched.any()) and bool(minus_matched.any())):
            continue
        in_minus = torch.zeros(n_points, dtype=torch.bool, device=device)
        in_plus = torch.zeros_like(in_minus)
        in_minus[facet_corners[minus_matched].reshape(-1)] = True
        in_plus[facet_corners[plus_matched].reshape(-1)] = True
        flagged |= plus_matched & in_minus[to_plus.clamp(min=0)].all(1)
        flagged |= minus_matched & in_plus[to_minus.clamp(min=0)].all(1)
    if bool(flagged.any()):
        i = int(torch.nonzero(flagged)[0, 0])
        warnings.warn(
            f"{int(flagged.sum())} boundary facets lie entirely on a periodic side and were not glued (the first: "
            f"facet {int(rows[i])}, of the corner points {facet_corners[i].tolist()}): if that side is periodic, "
            f"its triangulation differs from the opposite side's",
            UserWarning, stacklevel=3,
        )
