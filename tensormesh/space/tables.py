r"""Reference tables and Piola maps of :mod:`tensormesh.space` (experimental).

Everything a function space needs on the reference simplex lives here, so
that the cell evaluator (:class:`~tensormesh.space.SpaceEvaluator`) and the
facet evaluator share one implementation:

* the two reference frames of a cell and the maps between them;
* tabulation of a family, in float64 on the CPU, at arbitrary points of the
  sorted or of the mesh reference cell (:func:`tabulate_family`,
  :func:`fold_sorted`, :func:`cell_tables`);
* the facet quadrature points as every embedding of a facet into a cell
  sees them, with the geometry and family tables there
  (:func:`facet_tables`);
* the geometry shape tables of the mesh (:func:`geometry_tables`) and the
  Jacobians built from them (:func:`jacobian`, :func:`geometry`);
* the lowest order of positive weights at or above a given order
  (:func:`positive_order`), from which the default quadrature orders follow;
* the physical maps of section 3.2 of the design (:func:`push_value`,
  :func:`push_derivative`) and their transposes (:func:`pull_value`,
  :func:`pull_derivative`).

Frames. The *mesh* frame of a cell ``K`` is the reference cell of its
connectivity, with coordinates ``ξ`` and geometry map ``F_K``. Its *sorted*
frame is the reference cell whose vertex ``a`` is the vertex of ``K`` with the
``a``-th smallest global id: ``F̃_K = F_K ∘ σ_K``, where ``σ_K`` is the affine
map of the reference simplex onto itself with ``σ_K(v̂_a) = v̂_{p[a]}`` and
``p = PERMS[cell_perm[K]]``. ``PERMS`` and ``EMBEDS`` are the permutations of
:func:`perms` and :func:`embeds`, in the order of :mod:`itertools`.

Layouts. ``Jt[..., i, j] = ∂x_j / ∂ξ_i`` is the Jacobian in the layout of
:attr:`tensormesh.Transformation.jacobian`, the transpose of the
``J[i, j] = ∂x_i / ∂ξ_j`` of the design; ``K = J^{-T}`` and ``det = det J``
(signed). A table of a vector-valued family has the vector index last.

**Experimental:** the module is not part of the API reference yet and may
still change.
"""
import itertools
from functools import lru_cache
from collections.abc import Mapping
from typing import Dict, NamedTuple, Sequence, Tuple

import torch

__all__ = [
    "FLOAT64", "CPU", "FRAMES", "MAPPINGS", "DERIVATIVES",
    "perms", "embeds", "reference_vertices", "barycentric", "embed", "to_sorted", "to_mesh",
    "permutation_jacobian", "to_float64", "tabulate_family", "fold_sorted", "cell_tables", "facet_tables",
    "geometry_tables", "adjugate", "Geometry", "jacobian", "geometry", "matvec", "push_value",
    "push_derivative", "pull_value", "pull_derivative", "select_cells", "positive_rule", "positive_order",
]

FLOAT64 = torch.float64
CPU = torch.device("cpu")
FRAMES = ("sorted", "mesh")
MAPPINGS = ("identity", "covariant", "contravariant")
#: the derivative that goes with each mapping (the only combinations of section 3.2)
DERIVATIVES = {"identity": "grad", "covariant": "curl", "contravariant": "div"}


# ---------------------------------------------------------------------------
# reference simplex and its frames
# ---------------------------------------------------------------------------
@lru_cache()
def perms(dim: int) -> Tuple[Tuple[int, ...], ...]:
    """``PERMS``: the permutations of ``range(dim + 1)``, in the order of :mod:`itertools`."""
    return tuple(itertools.permutations(range(dim + 1)))


@lru_cache()
def embeds(dim: int, size: int = None) -> Tuple[Tuple[int, ...], ...]:
    """The ``size``-permutations of ``range(dim + 1)`` in the order of :mod:`itertools`.

    ``size`` defaults to ``dim``, which gives ``EMBEDS``, the embeddings of a
    facet into a cell; ``embeds(3, 2)`` are the oriented edges of a
    tetrahedron.
    """
    return tuple(itertools.permutations(range(dim + 1), dim if size is None else size))


def reference_vertices(cell) -> torch.Tensor:
    """``[D + 1, D]`` float64 vertices ``v̂_a`` of the reference cell ``cell``."""
    return cell.points.to(dtype=FLOAT64, device=CPU)


def barycentric(points: torch.Tensor) -> torch.Tensor:
    """Barycentric coordinates ``[..., d + 1]`` of points ``[..., d]`` of the reference simplex.

    ``λ_0 = 1 - Σ_j r_j`` and ``λ_a = r_{a-1}``: vertex ``0`` is the origin and
    vertex ``a`` the ``a``-th unit vector, as in :class:`~tensormesh.Triangle`
    and :class:`~tensormesh.Tetrahedron`.
    """
    return torch.cat([1 - points.sum(dim=-1, keepdim=True), points], dim=-1)


def embed(cell, loc: Sequence[int], r: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""Map points of a reference ``d``-simplex onto the sub-simplex ``loc`` of ``cell``.

    Parameters
    ----------
    cell : type
        :class:`~tensormesh.Triangle` or :class:`~tensormesh.Tetrahedron`.
    loc : sequence of int
        ``d + 1`` local vertex indices of the cell: canonical vertex ``a`` of
        the sub-entity is cell vertex ``loc[a]``.
    r : torch.Tensor
        ``[Q, d]`` points of the reference ``d``-simplex (the segment
        ``[0, 1]``, the triangle, the tetrahedron).

    Returns
    -------
    xi : torch.Tensor
        ``[Q, D]`` float64 points ``ξ = Σ_a λ_a(r) v̂_{loc[a]}`` of the cell.
    jac : torch.Tensor
        ``[D, d]`` float64, the constant Jacobian ``∂ξ/∂r``, columns
        ``v̂_{loc[a]} - v̂_{loc[0]}``. For ``loc = PERMS[π]`` it is ``Dσ_π``.
    """
    vertices = reference_vertices(cell)[list(loc)]
    xi = barycentric(r.to(dtype=FLOAT64, device=CPU)) @ vertices
    return xi, (vertices[1:] - vertices[:1]).T


def to_sorted(p: Sequence[int], xi: torch.Tensor) -> torch.Tensor:
    """``η = σ^{-1}(ξ)`` for the permutation ``p``: the sorted-frame point of ``ξ``.

    ``σ(v̂_a) = v̂_{p[a]}``, so ``λ_a(η) = λ_{p[a]}(ξ)``.
    """
    return barycentric(xi)[..., list(p[1:])]


def to_mesh(cell, p: Sequence[int], eta: torch.Tensor) -> torch.Tensor:
    """``ξ = σ(η)`` for the permutation ``p``: the mesh-frame point of ``η``."""
    return barycentric(eta) @ reference_vertices(cell)[list(p)].to(eta.dtype)


def permutation_jacobian(cell, p: Sequence[int]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(Dσ, Dσ^{-1}, det Dσ)`` of the vertex permutation ``p``, exact in float64.

    ``det Dσ`` is ``±1``; the inverse comes from the adjugate, so integer
    entries stay exact.
    """
    vertices = reference_vertices(cell)[list(p)]
    jac = (vertices[1:] - vertices[:1]).T
    adj, det = adjugate(jac)
    return jac, adj / det, det


# ---------------------------------------------------------------------------
# family tables
# ---------------------------------------------------------------------------
def to_float64(value, what: str) -> torch.Tensor:
    r"""A dense float64 CPU copy of what a family returned (a table, dual points or weights).

    The copy never aliases family-owned storage, so the caches of a space
    cannot change behind its back.

    Raises
    ------
    ValueError
        If ``value`` is complex or not convertible to a tensor.
    """
    try:
        tensor = torch.as_tensor(value)
    except Exception as error:  # depends on what a family returns
        raise ValueError(f"{what} is not convertible to a tensor: {error}") from None
    if tensor.is_complex():
        raise ValueError(f"{what} must be real, got {tensor.dtype}")
    return tensor.detach().to(dtype=FLOAT64, device=CPU, copy=True).contiguous()


def tabulate_family(space, points: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""Raw reference tables of the family of ``space`` at ``points`` of its own reference cell.

    Calls ``family.tabulate(cell, degree, points)`` and checks the result. The
    points are those of the reference cell in which the family defines its
    basis: the sorted one for ``frame = "sorted"``, the mesh one for
    ``frame = "mesh"``. Nothing is mapped or permuted here.

    Parameters
    ----------
    space : FunctionSpace
        Provides ``family``, ``cell``, ``degree``, ``nb``, ``value_shape``,
        ``derivative`` and ``derivative_shape``.
    points : torch.Tensor
        ``[P, D]`` reference points, any real dtype and device.

    Returns
    -------
    value, deriv : torch.Tensor
        ``[P, nb, *value_shape]`` and ``[P, nb, *derivative_shape]``, float64
        on the CPU.

    Raises
    ------
    ValueError
        If the family returns the wrong keys or shapes.
    """
    pts = points.detach().to(dtype=FLOAT64, device=CPU).contiguous()
    family = space.family
    out = family.tabulate(space.cell, space.degree, pts.clone())
    if not isinstance(out, Mapping) or "value" not in out or space.derivative not in out:
        raise ValueError(
            f"family {getattr(family, 'name', family)!r}: tabulate() must return a mapping with the "
            f"keys 'value' and {space.derivative!r}"
        )
    value = to_float64(out["value"], f"tabulate()['value'] of family {family.name!r}")
    deriv = to_float64(out[space.derivative], f"tabulate()[{space.derivative!r}] of family {family.name!r}")
    n = pts.shape[0]
    for name, tensor, shape in (("value", value, space.value_shape),
                                (space.derivative, deriv, space.derivative_shape)):
        expected = (n, space.nb) + tuple(shape)
        if tuple(tensor.shape) != expected:
            raise ValueError(
                f"family {family.name!r}: tabulate()[{name!r}] has the shape {tuple(tensor.shape)}, "
                f"expected [P, nb, ...] = {expected} for {n} points"
            )
    return value, deriv


def fold_sorted(space, value: torch.Tensor, deriv: torch.Tensor,
                p: Sequence[int]) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""Fold ``Dσ`` of the permutation ``p`` into raw sorted-frame tables.

    With ``η = σ^{-1}(ξ)`` the tables of section 3.2 are

    ========================  =====================================  ========================================
    mapping                   value                                  derivative
    ========================  =====================================  ========================================
    identity                  ``φ̂(η)``                               ``Dσ^{-T} grad φ̂(η)``
    covariant                 ``Dσ^{-T} φ̂(η)``                       3-D ``Dσ curl φ̂(η) / det Dσ``,
                                                                     2-D ``curl φ̂(η) / det Dσ``
    contravariant             ``Dσ φ̂(η) / det Dσ``                   ``div φ̂(η) / det Dσ``
    ========================  =====================================  ========================================

    so that the ordinary map with the mesh's ``J_K`` gives the map with
    ``J̃ = J_K Dσ``. ``value`` and ``deriv`` are the raw tables at ``η``
    (:func:`tabulate_family`); the matrices act on the last axis.
    """
    jac, inv, det = permutation_jacobian(space.cell, p)
    if space.mapping == "identity":
        return value, deriv @ inv                         # x @ (Dσ^{-T})^T
    if space.mapping == "covariant":
        curl = deriv @ jac.T / det if space.dim == 3 else deriv / det
        return value @ inv, curl
    return value @ jac.T / det, deriv / det


def cell_tables(space, points: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""Canonical tables of ``space`` at points ``ξ`` of the *mesh* reference cell.

    The arbitrary-point tabulation shared by every evaluator. For
    ``frame = "sorted"`` the result has one row per permutation ``π`` of
    ``PERMS``: the family tabulated at ``η = σ_π^{-1}(ξ)`` with ``Dσ_π``
    folded in (:func:`fold_sorted`); a cell ``K`` uses row ``cell_perm[K]``.
    For ``frame = "mesh"`` it has a single row, the family at ``ξ``.

    Parameters
    ----------
    space : FunctionSpace
    points : torch.Tensor
        ``[P, D]`` points of the mesh reference cell, any real dtype and device.

    Returns
    -------
    value, deriv : torch.Tensor
        ``[G, P, nb, *value_shape]`` and ``[G, P, nb, *derivative_shape]``,
        float64 on the CPU, ``G = len(PERMS)`` or ``1``.
    """
    xi = points.detach().to(dtype=FLOAT64, device=CPU)
    if space.frame == "mesh":
        value, deriv = tabulate_family(space, xi)
        return value[None], deriv[None]
    values, derivs = [], []
    for p in perms(space.dim):
        value, deriv = tabulate_family(space, to_sorted(p, xi))
        value, deriv = fold_sorted(space, value, deriv, p)
        values.append(value)
        derivs.append(deriv)
    return torch.stack(values), torch.stack(derivs)


def facet_tables(space, quadrature_order: int) -> Dict[str, torch.Tensor]:
    r"""Canonical tables of ``space`` at the facet quadrature points, float64 on the CPU.

    The tables of :class:`~tensormesh.space.TraceEvaluator`. The facet rule
    ``(w_q, r_q)`` is ``get_quadrature(quadrature_order)`` of the facet
    element (:class:`~tensormesh.element.Line` in 2-D,
    :class:`~tensormesh.Triangle` in 3-D), given once in the canonical frame
    of a facet: canonical vertex ``a`` is the facet's ``a``-th smallest
    vertex. A cell holds the facet through one of the embeddings
    ``loc = EMBEDS[c]`` (canonical vertex ``a`` is local vertex ``loc[a]``,
    the code ``c`` is ``facet_embed``), in which quadrature point ``q`` is
    ``ξ_q = Σ_a λ_a(r_q) v̂_{loc[a]}`` of the mesh reference cell, so the
    cells on both sides of a facet reach the same points of the facet, in the
    same order: the same physical points, or on a periodic facet (two copies
    glued by a point identification) translates of them. In the sorted
    reference cell the same point is
    ``η_q = Σ_a λ_a(r_q) v̂_{s[a]}``, where ``s`` lists the vertices other than
    ``k`` (``facet_sorted_local``) in ascending order; it depends on ``k``
    only.

    Parameters
    ----------
    space : FunctionSpace
        Provides the cell, the mesh order and the family.
    quadrature_order : int
        Exactness degree of the facet rule, ``>= 1``.

    Returns
    -------
    dict
        * ``w`` ``[Qf]``, ``r`` ``[Qf, D - 1]``: the facet rule.
        * ``xi`` ``[n_embed, Qf, D]``: ``ξ_q`` per embedding, and ``jac``
          ``[n_embed, D, D - 1]``, the constant Jacobian ``Dι = ∂ξ/∂r``
          (columns ``v̂_{loc[a]} - v̂_{loc[0]}``).
        * ``eta`` ``[D + 1, Qf, D]``: ``η_q`` per ``k``, and ``eta_jac``
          ``[D + 1, D, D - 1]``, its constant Jacobian ``Dι̃ = ∂η/∂r =
          Dσ^{-1} Dι`` (so that ``J_K Dι = J̃ Dι̃``).
        * ``N`` ``[n_embed, Qf, n_geom]``, ``dN`` ``[n_embed, Qf, D, n_geom]``:
          the geometry shape functions of the mesh and their reference
          gradients at ``ξ_q``.
        * ``value`` ``[G, Qf, nb, *value_shape]``, ``deriv``
          ``[G, Qf, nb, *derivative_shape]``: the family tabulated at ``ξ_q``
          for ``frame = "mesh"`` (``G = n_embed``, row ``facet_embed``) and at
          ``η_q`` for ``frame = "sorted"`` (``G = D + 1``, row
          ``facet_sorted_local``). Nothing is folded in: a sorted-frame table
          is mapped with ``J̃ = J_K(ξ_q) Dσ``.
        * ``normal`` ``[D + 1, D]``: the unit outward normal ``N̂_out`` of
          the facet opposite vertex ``m`` of the reference cell
          (:meth:`~tensormesh.Element.get_outwards_facet_normal`): local facet
          ``m`` in the mesh frame, the facet of rank ``k = m`` in the sorted
          frame.
        * ``perm_jac`` ``[n_perm, D, D]``, ``perm_det`` ``[n_perm]``:
          ``Dσ_π`` and its determinant (``±1``) for every ``π`` of ``PERMS``.

    Raises
    ------
    ValueError
        For a quadrature order below 1 (from the rule) and for family tables
        of the wrong shape.
    """
    cell, dim = space.cell, space.dim
    weights, r = cell.get_facet_type().get_quadrature(quadrature_order, FLOAT64, CPU)
    weights, r = weights.clone(), r.clone()
    n_q = weights.shape[0]
    pairs = [embed(cell, loc, r) for loc in embeds(dim)]
    xi = torch.stack([p[0] for p in pairs])                                  # [n_embed, Qf, D]
    jac = torch.stack([p[1] for p in pairs])                                 # [n_embed, D, D - 1]
    sorted_pairs = [embed(cell, [a for a in range(dim + 1) if a != k], r) for k in range(dim + 1)]
    eta = torch.stack([p[0] for p in sorted_pairs])                          # [D + 1, Qf, D]
    eta_jac = torch.stack([p[1] for p in sorted_pairs])                      # [D + 1, D, D - 1]
    values, grads = geometry_tables(cell, space.mesh_order, xi.reshape(-1, dim))
    n_embed = xi.shape[0]
    points = xi if space.frame == "mesh" else eta
    value, deriv = tabulate_family(space, points.reshape(-1, dim))
    head = tuple(points.shape[:2])
    jacs, dets = [], []
    for p in perms(dim):
        jac_p, _, det_p = permutation_jacobian(cell, p)
        jacs.append(jac_p)
        dets.append(det_p)
    return {
        "w": weights, "r": r, "xi": xi, "jac": jac, "eta": eta, "eta_jac": eta_jac,
        "N": values.reshape(n_embed, n_q, -1), "dN": grads.reshape(n_embed, n_q, dim, -1),
        "value": value.reshape(head + tuple(value.shape[1:])),
        "deriv": deriv.reshape(head + tuple(deriv.shape[1:])),
        "normal": cell.get_outwards_facet_normal(FLOAT64, CPU).clone(),
        "perm_jac": torch.stack(jacs), "perm_det": torch.stack(dets),
    }


def geometry_tables(cell, order: int, points: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""Geometry shape functions of the order-``order`` cell at reference points.

    Returns
    -------
    N : torch.Tensor
        ``[P, n_geom]`` values of the Lagrange basis of the mesh, float64.
    dN : torch.Tensor
        ``[P, D, n_geom]`` reference gradients ``∂N_b / ∂ξ_i``, float64, the
        layout of ``Element.get_basis_grad_fns(...).map``.
    """
    pts = points.detach().to(dtype=FLOAT64, device=CPU)
    values = cell.get_basis_fns(order, FLOAT64, CPU).map(pts)
    grads = cell.get_basis_grad_fns(order, FLOAT64, CPU).map(pts)
    return values, grads


# ---------------------------------------------------------------------------
# small linear algebra and the physical maps
# ---------------------------------------------------------------------------
def adjugate(A: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""Adjugate and determinant of a batch ``[..., D, D]`` of matrices, ``D`` 2 or 3.

    Written out elementwise (as in :func:`tensormesh.element.element.small_inverse`),
    so ``A @ adj = det · I``. Differentiable, no data-dependent branch.
    """
    dim = A.shape[-1]
    if dim == 2:
        a, b, c, d = A[..., 0, 0], A[..., 0, 1], A[..., 1, 0], A[..., 1, 1]
        adj = torch.stack([torch.stack([d, -b], -1), torch.stack([-c, a], -1)], -2)
        return adj, a * d - b * c
    if dim == 3:
        r0, r1, r2 = A[..., 0, :], A[..., 1, :], A[..., 2, :]
        # column j of the adjugate is r_{j+1} x r_{j+2}
        adj = torch.stack([torch.linalg.cross(r1, r2), torch.linalg.cross(r2, r0),
                           torch.linalg.cross(r0, r1)], -1)
        return adj, (r0 * adj[..., 0]).sum(-1)
    raise ValueError(f"adjugate: matrices of size {dim} are not supported (D is 2 or 3)")


class Geometry(NamedTuple):
    """Jacobian data at a set of points of a set of cells.

    Attributes
    ----------
    Jt : torch.Tensor
        ``[..., D, D]``, ``Jt[..., i, j] = ∂x_j / ∂ξ_i`` (the layout of
        :attr:`tensormesh.Transformation.jacobian`).
    K : torch.Tensor
        ``[..., D, D]``, ``J^{-T}``, which maps reference gradients and
        covariant vectors.
    det : torch.Tensor
        ``[...]``, the signed ``det J``.
    """
    Jt: torch.Tensor
    K: torch.Tensor
    det: torch.Tensor

    @property
    def J(self) -> torch.Tensor:
        """``J[..., i, j] = ∂x_i / ∂ξ_j`` (a view)."""
        return self.Jt.transpose(-1, -2)

    def select(self, index) -> "Geometry":
        """The rows ``index`` of the leading (cell) axis."""
        return Geometry(self.Jt[index], self.K[index], self.det[index])


def jacobian(coords: torch.Tensor, dN: torch.Tensor) -> torch.Tensor:
    r"""``Jt[e, q, i, j] = Σ_b dN[.., q, i, b] (coords[e, b, j] - coords[e, 0, j])`` from node coordinates ``[E, n_geom, D]``.

    The shape gradients sum to zero over the nodes, so subtracting the first
    node of each cell changes nothing in exact arithmetic, and the result is
    :meth:`tensormesh.Element.eval_cell_jacobian` up to round-off. In floating
    point it keeps the Jacobian of a mesh far from the origin accurate: the
    contraction sees coordinates relative to the cell (differences of nearby
    coordinates are exact), so its rounding errors scale with the size of
    the cell rather than with its distance from the origin, which matters in
    single precision. The physical points are formed from ``coords`` as
    given, elsewhere.

    ``dN`` is either one table ``[Q, D, n_geom]`` shared by every row of
    ``coords``, or one table per row, ``[E, Q, D, n_geom]`` (facet points that
    sit differently in each cell).
    """
    local = coords - coords[..., :1, :]
    if dN.dim() == 4:
        return torch.einsum("ebj,eqib->eqij", local, dN)
    return torch.einsum("ebj,qib->eqij", local, dN)


def geometry(Jt: torch.Tensor) -> Geometry:
    """:class:`Geometry` from ``Jt``; raises ``ValueError`` on a zero determinant."""
    adj, det = adjugate(Jt)
    if bool((det == 0).any()):
        raise ValueError("singular matrix: a cell has a zero Jacobian determinant")
    # adj(Jt) / det = Jt^{-1} = J^{-T}
    return Geometry(Jt, adj / det[..., None, None], det)


def matvec(A: torch.Tensor, v: torch.Tensor, extra: int = 0) -> torch.Tensor:
    r"""``out[..., i] = Σ_j A[..., i, j] v[..., j]`` with broadcasting.

    ``A`` is ``[*b, D, D]`` and ``v`` is ``[..., *b, *m, D]`` with ``extra =
    len(m)`` axes between the batch axes of ``A`` and the vector axis (the
    basis axis of a materialised table, the component axis of a gradient).
    Written as a sum of products, so ``v`` may be complex while ``A`` stays
    real, and only arrays of the size of ``v`` are formed.
    """
    if extra:
        A = A.reshape(A.shape[:-2] + (1,) * extra + A.shape[-2:])
    n = v.shape[-1]
    rows = []
    for i in range(A.shape[-2]):
        s = A[..., i, 0] * v[..., 0]
        for j in range(1, n):
            s = s + A[..., i, j] * v[..., j]
        rows.append(s)
    return torch.stack(rows, dim=-1)


def _expand(s: torch.Tensor, extra: int) -> torch.Tensor:
    return s.reshape(s.shape + (1,) * extra) if extra else s


def select_cells(index, n: int, device) -> torch.Tensor:
    r"""Positions ``0 .. n-1`` selected by ``index``, as a long tensor on ``device``.

    ``index`` is ``None`` (all), a slice, or an integer tensor / array-like
    of positions (an empty Python list selects nothing).

    Raises
    ------
    TypeError
        For boolean, floating or complex tensors, and for values that are
        not convertible to a tensor.
    IndexError
        For positions outside ``[0, n)``, negative ones included.
    """
    if index is None:
        return torch.arange(n, device=device)
    if isinstance(index, slice):
        # only the selected positions are built, not all n of them (a chunk of a large mesh)
        start, stop, step = index.indices(n)
        count = len(range(start, stop, step))
        return torch.arange(start, start + count * step, step, device=device)
    typed = isinstance(index, torch.Tensor) or hasattr(index, "dtype")
    try:
        idx = torch.as_tensor(index)
    except Exception:
        raise TypeError(f"an index must be None, a slice or integer positions, got {type(index).__name__}") from None
    if idx.dtype == torch.bool or idx.is_floating_point() or idx.is_complex():
        if typed or idx.numel() > 0:
            raise TypeError(f"an index must hold integer positions, got {idx.dtype}")
        return torch.zeros(0, dtype=torch.long, device=device)
    idx = idx.to(device=device, dtype=torch.long).reshape(-1)
    if idx.numel() and (int(idx.min()) < 0 or int(idx.max()) >= n):
        raise IndexError(f"index out of range [0, {n})")
    return idx


def push_value(mapping: str, r: torch.Tensor, geo: Geometry, extra: int = 0) -> torch.Tensor:
    r"""Physical values from mesh-frame (or ``Dσ``-folded) reference values.

    ``identity``: ``r``; ``covariant``: ``J^{-T} r``; ``contravariant``:
    ``J r / det J`` (signed determinant). ``r`` is ``[..., *b, *m, D]`` for
    vector families, ``extra = len(m)`` (see :func:`matvec`); the geometry is
    ``[*b, ...]``.
    """
    if mapping == "identity":
        return r
    if mapping == "covariant":
        return matvec(geo.K, r, extra)
    return matvec(geo.J, r, extra) / _expand(geo.det, extra + 1)


def push_derivative(derivative: str, r: torch.Tensor, geo: Geometry, dim: int,
                    extra: int = 0) -> torch.Tensor:
    r"""Physical derivatives from reference ones.

    ``grad``: ``J^{-T} r`` on the last axis; ``curl``: ``J r / det J`` in
    3-D, ``r / det J`` (scalar) in 2-D; ``div``: ``r / det J``. ``extra`` is
    the number of axes between the batch axes of the geometry and the last
    (vector) axis; for the scalar 2-D curl and the divergence, the number of
    trailing axes after the batch axes.
    """
    if derivative == "grad":
        return matvec(geo.K, r, extra)
    if derivative == "curl" and dim == 3:
        return matvec(geo.J, r, extra) / _expand(geo.det, extra + 1)
    return r / _expand(geo.det, extra)


def pull_value(mapping: str, w: torch.Tensor, geo: Geometry, extra: int = 0) -> torch.Tensor:
    r"""The transpose of :func:`push_value`: physical data ``w`` tested against reference values.

    For every ``r``, ``(pull_value(m, w, geo, extra) * r).sum() == (w *
    push_value(m, r, geo, extra)).sum()``. ``identity``: ``w``;
    ``covariant``: ``J^{-1} w = K^T w``; ``contravariant``: ``J^T w / det J``
    (signed determinant). ``extra`` as in :func:`push_value`. Written as
    sums of products, so ``w`` may be complex while the geometry stays real;
    nothing is conjugated.
    """
    if mapping == "identity":
        return w
    if mapping == "covariant":
        return matvec(geo.K.transpose(-1, -2), w, extra)
    return matvec(geo.Jt, w, extra) / _expand(geo.det, extra + 1)


def pull_derivative(derivative: str, w: torch.Tensor, geo: Geometry, dim: int,
                    extra: int = 0) -> torch.Tensor:
    r"""The transpose of :func:`push_derivative`, its mirror image.

    ``grad``: ``K^T w = J^{-1} w`` on the last axis; ``curl``: ``J^T w / det
    J`` in 3-D, ``w / det J`` (scalar) in 2-D; ``div``: ``w / det J``.
    ``extra`` as in :func:`push_derivative`.
    """
    if derivative == "grad":
        return matvec(geo.K.transpose(-1, -2), w, extra)
    if derivative == "curl" and dim == 3:
        return matvec(geo.Jt, w, extra) / _expand(geo.det, extra + 1)
    return w / _expand(geo.det, extra)


# ---------------------------------------------------------------------------
# quadrature orders
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def positive_rule(cell, order: int) -> bool:
    """Whether ``cell.get_quadrature(order)`` has only positive weights."""
    with torch.inference_mode(False):
        weights, _ = cell.get_quadrature(order, FLOAT64, CPU)
        return bool((weights > 0).all())


def positive_order(cell, q: int) -> int:
    r"""``P(q)``: the smallest order ``>= max(1, q)`` whose rule of ``cell`` has only positive weights.

    Computed from the rules themselves (``cell.get_quadrature``), not from a
    table: on triangles the rules of orders 3 and 7 have a negative weight,
    on tetrahedra those of orders 3 and 4, so ``P(3) = 4`` on triangles and
    ``P(3) = P(4) = 5`` on tetrahedra; Gauss rules on lines are positive.
    """
    order = max(1, int(q))
    while not positive_rule(cell, order):
        order += 1
    return order
