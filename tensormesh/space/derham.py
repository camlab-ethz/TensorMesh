r"""Discrete derivatives between the spaces of the de Rham complex (experimental).

The spaces of :mod:`tensormesh.space` of one degree ``k`` form the discrete
de Rham complexes

* in 3-D, ``"Lagrange"`` ``k`` → (grad) ``"N1curl"`` ``k`` → (curl) ``"RT"``
  ``k`` → (div) ``"DG"`` ``k - 1``;
* in 2-D, ``"Lagrange"`` ``k`` → (grad) ``"N1curl"`` ``k`` → (curl)
  ``"DG"`` ``k - 1``, with the scalar curl ``∂_x u_y - ∂_y u_x``, and
  ``"Lagrange"`` ``k`` → (rot) ``"RT"`` ``k`` → (div) ``"DG"`` ``k - 1``, with
  the rotated gradient ``rot u = (∂_y u, -∂_x u)``, the curl of ``u e_z``.

Each derivative maps a function of its source space into the target space,
so it has a matrix, which :func:`~tensormesh.space.discrete_derivative`
assembles as a :class:`~tensormesh.sparse.SparseMatrix` of shape
``[target.n_dofs, source.n_dofs]``: column ``j`` holds the DOFs, in the
target space, of the derivative of basis function ``j`` of the source
space. For every DOF vector ``u`` of the source, ``A @ u`` is the DOF
vector of the derivative of the function ``u``:
``W.evaluator().value(G @ u)`` equals ``V.evaluator().grad(u)`` at every
point, and so on. :func:`~tensormesh.space.discrete_gradient`,
:func:`~tensormesh.space.discrete_curl`, :func:`~tensormesh.space.discrete_rot`
and :func:`~tensormesh.space.discrete_divergence` are the same function,
with a check of the operator.

*Construction.* Every DOF of the target is a functional of its entity (see
:class:`~tensormesh.space.FunctionSpace`): the moments of the tangential
components on edges, faces and cells (``"N1curl"``), of the flux through
facets and of the field on cells (``"RT"``), the nodal values in a cell
(``"DG"``). It is applied to the derivatives of the basis functions of one
cell that holds the entity, the cell in which
:meth:`~tensormesh.space.FunctionSpace.interpolate` evaluates it (the
derivative of a source function is continuous where the functional needs
it, so every cell around the entity gives the same row). The pull-backs of
the maps cancel the geometry: the tangential components of a gradient on an
entity are the derivatives along its reference parameters, the flux of a
curl through a face is the curl of the pulled-back field, so that the
matrices of grad, curl (3-D) and rot depend on the reference cell and on
the orientations of the entities in their cells only, are computed once per
orientation in float64 and are the same on straight and on curved cells.
The scalar curl (2-D) and the divergence are ``1 / det J`` times reference
quantities, so their values are polynomials of degree ``k - 1`` only where
``det J`` is constant: they are assembled on meshes of affine cells (every
straight mesh, and higher-order meshes whose cells are straight) and raise
:class:`ValueError` on curved ones, where the derivative is not in the
``"DG"`` space (it is a polynomial over ``det J``). A cell of a
higher-order mesh is affine when, in its own coordinates, its Jacobian is
the same at every node of the geometry up to the round-off that the
precision of ``mesh.points`` allows at its size and position; degenerate
cells (a zero or non-finite ``det J``, also on meshes of order 1) and cells
whose Jacobian the precision of the points cannot resolve raise
:class:`ValueError` as well. The determinant and the division are done in
the precision of the points promoted with the requested ``dtype``.

*Complex property.* ``C @ G``, ``D @ C`` (3-D) and the 2-D products vanish to
round-off, and with ``essential`` the matrices restricted to the free DOFs
form the complex with essential (homogeneous Dirichlet) conditions: the
derivative of a source function whose trace vanishes on the selected facets
(the value for ``"Lagrange"``, the tangential trace for ``"N1curl"``, the
normal trace for ``"RT"``) has a vanishing trace there too, so no free
column reaches a removed row. The conditions fix traces, not derivatives:
the normal derivative of a ``"Lagrange"`` function that vanishes on a facet
need not vanish there. For spaces of matching degrees (``k``, ``k``, ``k``,
``k - 1``) whose DOFs all belong to cells, the dimensions of the cohomology
of both complexes are the Betti numbers of the domain (without conditions)
and of the domain relative to its boundary (with conditions on the whole
boundary). On a mesh with points that no cell uses, ``"Lagrange"`` of the
mesh order keeps a DOF at each of them (see
:class:`~tensormesh.space.FunctionSpace`), which gives a zero column of
``G`` and is not marked by ``boundary_dofs``: leave those DOFs out of
topological counts and of auxiliary-space solvers.

*Commuting diagrams.* The DOFs of ``"N1curl"`` and ``"RT"`` are the moments
of Nédélec (1980) and of Raviart and Thomas (1977), whose interpolants
commute with the derivatives: ``discrete_curl(W, Q) @ W.interpolate(E)`` is
``Q.interpolate(curl E)`` up to the quadrature error of the moments (to
round-off on affine cells for polynomial fields of degree ``<= k + 1``), and
``discrete_divergence(Q, U) @ Q.interpolate(F)`` is the L2 projection of
``div F`` onto ``"DG"`` ``k - 1`` up to the same quadrature error.
``"Lagrange"`` and ``"DG"`` interpolate at nodes, so ``G @
V.interpolate(u)`` equals ``W.interpolate(grad u)`` for ``u`` of degree
``<= k`` on affine cells (``u`` whose pull-back has degree ``<= k`` on
curved ones), up to the quadrature error of the moments of
``W.interpolate``, and differs from it by the interpolation error
otherwise. Even at ``k = 1``, where ``G @ V.interpolate(u)`` is the
difference of the end values of ``u`` along each edge, ``W.interpolate(grad
u)`` computes that circulation with the moment rule of the edge, exactly
only for ``u`` the rule integrates exactly.

The matrices are what the auxiliary-space preconditioners of Hiptmair and Xu
(2007) and of Kolev and Vassilevski (2009, 2012) take as the discrete
gradient and curl; their other ingredient, the interpolation of vector
``"Lagrange"`` fields into ``"N1curl"`` and ``"RT"``, is
:func:`~tensormesh.space.nodal_interpolation`, which applies the same target functionals
to the values of the source basis.

**Experimental:** the interface may still change.
"""
import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from ..sparse import SparseMatrix
from .families import DGFamily, LagrangeFamily, N1curlFamily, RTFamily
from .space import FunctionSpace
from .tables import (FLOAT64, adjugate, embed, fold_sorted, geometry_tables, jacobian, matvec, perms,
                     tabulate_family, to_sorted)

__all__ = ["discrete_derivative", "discrete_gradient", "discrete_curl", "discrete_rot", "discrete_divergence",
           "nodal_interpolation"]

#: an entry of a reference block at most this times the largest entry of the block is a structural zero: at
#: degrees 1 to 4 the kept entries are above 1e-3 of the largest and the round-off of the zeros below 1e-12
ZERO_TOLERANCE = 1e-9

_FAMILIES = (("Lagrange", LagrangeFamily), ("N1curl", N1curlFamily), ("RT", RTFamily), ("DG", DGFamily))

#: the kept entries ``(rows, columns, values)`` of the reference blocks, keyed by the families, degrees, cell,
#: operator, entity dimension, embedding and orientation code; the shipped families are stateless, so a block
#: computed for one mesh serves every mesh. Only the exact shipped family classes use it (a subclass may carry
#: parameters that the key does not see), and the blocks are built outside inference mode.
_BLOCKS: Dict[tuple, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

_SHIPPED = (LagrangeFamily, N1curlFamily, RTFamily, DGFamily)

#: the real dtype of the entries of a complex result
_COMPLEX = {torch.complex64: torch.float32, torch.complex128: torch.float64}

#: the affine check of a higher-order mesh works on this many cells at a time
_AFFINE_CHUNK = 16384

#: a cell is affine where its Jacobian varies, in its own coordinates, by at most this multiple of the worst-case
#: round-off of a Jacobian computed from coordinates rounded to the precision of ``mesh.points`` (straight meshes of
#: orders 2 and 3 in float32 and float64 measure at most 0.2 times that round-off)
_AFFINE_SAFETY = 4.0


def _family_name(space) -> Optional[str]:
    for name, family in _FAMILIES:
        if isinstance(space.family, family):
            return name
    return None


def _operator(source, target) -> str:
    """The derivative from ``source`` to ``target`` ("grad", "curl", "rot" or "div"), with the checks."""
    for what, space in (("source", source), ("target", target)):
        if not isinstance(space, FunctionSpace):
            raise TypeError(f"{what} must be a FunctionSpace, got {type(space).__name__}")
    if source.mesh is not target.mesh:
        raise ValueError("source and target must be spaces on the same mesh (the same Mesh object)")
    dim = source.dim
    pair = (_family_name(source), _family_name(target))
    operators = {("Lagrange", "N1curl"): "grad", ("N1curl", "RT" if dim == 3 else "DG"): "curl",
                 ("RT", "DG"): "div"}
    if dim == 2:
        operators[("Lagrange", "RT")] = "rot"
    op = operators.get(pair)
    if op is None:
        chains = ("'Lagrange' -> 'N1curl' (grad), 'N1curl' -> 'RT' (curl), 'RT' -> 'DG' (div)" if dim == 3 else
                  "'Lagrange' -> 'N1curl' (grad), 'N1curl' -> 'DG' (curl), 'Lagrange' -> 'RT' (rot), "
                  "'RT' -> 'DG' (div)")
        raise ValueError(f"no discrete derivative from {source.family.name!r} to {target.family.name!r} in "
                         f"{dim}-D; the de Rham complexes have {chains}")
    # the derivative of a degree-k source has degree k - 1 and lies in the target of degree k (k - 1 for DG)
    lowest = source.degree - (1 if pair[1] == "DG" else 0)
    if target.degree < lowest:
        raise ValueError(f"the {op} of {source.family.name!r} of degree {source.degree} is not in "
                         f"{target.family.name!r} of degree {target.degree}: the target needs degree >= {lowest}")
    return op


def _reference_block(source, target, op: str, d: int, loc: Tuple[int, ...], code: int,
                     points: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    r"""``[k, nb]`` float64: the target functionals of one entity applied to the derivatives of the source basis.

    The entity has canonical vertex ``a`` at local (mesh-frame) vertex ``loc[a]`` of a cell whose source
    tables are those of the permutation ``code`` (sorted source families). The derivative tables are those
    of the mesh reference cell (``Dσ`` folded in, :func:`~tensormesh.space.tables.cell_tables`), and the
    target's pull-back is applied with the geometry cancelled; for the identity-mapped "DG" target the
    result is ``det J`` times the functionals.
    """
    cell, dim = source.cell, source.dim
    xi, jac = embed(cell, loc, points)                       # [Q, D] mesh-frame points, [D, d] = ∂ξ/∂r
    if source.frame == "sorted":
        p = perms(dim)[code]
        value, deriv = tabulate_family(source, to_sorted(p, xi))
        _, deriv = fold_sorted(source, value, deriv, p)
    else:
        _, deriv = tabulate_family(source, xi)
    n_q, nb = deriv.shape[0], deriv.shape[1]
    if op == "grad":                       # covariant target: J_e^T ∇u = (∂ξ/∂r)^T ∇̂û
        g = torch.einsum("ia,qbi->qba", jac, deriv)
    elif op == "rot":                      # contravariant target in 2-D, rot u = J (R ∇̂û) / det J
        if d == 1:                         # flux through the edge: N_c · rot u = t · ∇u
            g = torch.einsum("i,qbi->qb", jac[:, 0], deriv)
        else:                              # adj(J̃) rot u = adj(∂ξ/∂r) R ∇̂û
            rot = torch.stack([deriv[..., 1], -deriv[..., 0]], dim=-1)
            g = matvec(adjugate(jac)[0], rot)
    elif op == "curl" and dim == 3:        # contravariant target, curl u = J ĉ / det J
        if d == 2:                         # N_c · curl u = (∂ξ/∂r_1 × ∂ξ/∂r_2) · ĉ
            g = (deriv * torch.linalg.cross(jac[:, 0], jac[:, 1])).sum(-1)
        else:                              # adj(J̃) curl u = adj(∂ξ/∂r) ĉ
            g = matvec(adjugate(jac)[0], deriv)
    else:                                  # scalar curl (2-D) or divergence into "DG": det J times the value
        g = deriv
    k = weights.shape[0]
    return torch.einsum("iqs,qbs->ib", weights.reshape(k, n_q, -1), g.reshape(n_q, nb, -1))


def _affine_tables(cell, order: int) -> torch.Tensor:
    """``[1 + P, D, n]``: the gradients of the ``n`` geometry shape functions at the centroid and the ``P`` nodes."""
    centroid = torch.full((1, cell.dim), 1.0 / (cell.dim + 1), dtype=FLOAT64)
    return geometry_tables(cell, order, torch.cat([centroid, cell.get_basis(order, FLOAT64)]))[1]


def _lebesgue(cell, order: int) -> float:
    """The largest ``Σ_n |∂N_n/∂ξ_i|`` over the centroid and the nodes and over the directions ``i``: the factor by
    which the rounding of the node coordinates can perturb the Jacobian."""
    return float(_affine_tables(cell, order).abs().sum(2).amax())


def _check_affine(cell, order: int, points: torch.Tensor, elements: torch.Tensor) -> None:
    r"""Raise :class:`ValueError` unless every cell of the order-``order`` mesh is affine to round-off.

    The Jacobian ``J`` of a cell is a polynomial of degree ``order - 1``,
    so it is constant iff it takes one value at the nodes of the geometry
    (unisolvent for degree ``order``). The check is made in float64 and in
    the cell's own coordinates: the deviation is the largest entry of
    ``J_c^{-1} J(ξ_p) - I`` over the nodes ``ξ_p``, ``J_c`` the Jacobian at
    the centroid, so that it does not depend on the size, the anisotropy or
    the position of the cell, together with the relative variation of
    ``det J`` over the nodes. A cell is affine when the deviation is at most
    :data:`_AFFINE_SAFETY` times the worst-case round-off of a Jacobian
    computed from coordinates rounded to the dtype of ``points`` (which
    grows with the distance of the cell from the origin over its size) and
    at most ``sqrt(eps)``, so that the scalar curl and the divergence carry
    at most the round-off of the geometry. Cells are rejected when they are
    degenerate (a zero or non-finite ``det J_c`` or a non-finite Jacobian),
    curved (a deviation above the round-off allowance) or unresolved (a
    deviation within the round-off allowance but above ``sqrt(eps)``: the
    precision of the points cannot tell a straight cell from a curved one).
    """
    dim = cell.dim
    grads = _affine_tables(cell, order).to(points.device)                              # [1 + P, D, n]
    lebesgue = _lebesgue(cell, order)
    eps = torch.finfo(points.dtype).eps
    eye = torch.eye(dim, dtype=FLOAT64, device=points.device)
    n_cell = elements.shape[0]
    counts = {"degenerate": 0, "curved": 0, "unresolved": 0}
    worst = {"curved": (0.0, 0.0), "unresolved": (0.0, 0.0)}
    with torch.no_grad():
        for start in range(0, n_cell, _AFFINE_CHUNK):
            coords = points.detach()[elements[start:start + _AFFINE_CHUNK]].to(FLOAT64)   # [e, n, D]
            Jt = jacobian(coords, grads)                                                  # [e, 1 + P, D, D]
            adj, det = adjugate(Jt[:, 0])
            ok = torch.isfinite(Jt).flatten(1).all(1) & torch.isfinite(det) & (det != 0)
            counts["degenerate"] += int((~ok).sum())
            safe = torch.where(ok, det, torch.ones_like(det))
            inv = adj / safe[:, None, None]
            # (J_c^{-1} J_p)^T - I = J_p^T J_c^{-T} - I, and det J_p / det J_c - 1
            deviation = (Jt[:, 1:] @ inv[:, None] - eye).abs().amax(dim=(1, 2, 3))
            ratio = (adjugate(Jt[:, 1:])[1] / safe[:, None] - 1.0).abs().amax(1)
            allowance = (_AFFINE_SAFETY * 2.0 * lebesgue * eps
                         * coords.abs().amax(dim=(1, 2)) * inv.abs().sum(dim=(1, 2)))
            curved = ok & ((deviation > allowance) | (ratio > 2.0 * dim * allowance))
            unresolved = ok & ~curved & (torch.maximum(deviation, ratio / dim) > math.sqrt(eps))
            for name, mask in (("curved", curved), ("unresolved", unresolved)):
                if bool(mask.any()):
                    counts[name] += int(mask.sum())
                    worst[name] = (max(worst[name][0], float(deviation[mask].max())),
                                   max(worst[name][1], float(ratio[mask].max())))
    if counts["degenerate"]:
        raise ValueError(
            f"{counts['degenerate']} of {n_cell} cells of the order-{order} mesh are degenerate (a zero or "
            f"non-finite Jacobian determinant): the scalar curl and the divergence divide by det J")
    if counts["curved"]:
        raise ValueError(
            f"{counts['curved']} of {n_cell} cells of the order-{order} mesh are curved (in their own coordinates "
            f"the Jacobian varies by up to {worst['curved'][0]:.1e} and det J by up to {worst['curved'][1]:.1e}, "
            f"above the round-off of {points.dtype} coordinates): there the scalar curl and the divergence of a "
            f"{dim}-D field are polynomials over det J, not functions of the identity-mapped 'DG' space, so they "
            f"have no matrix; build the space on a mesh of straight cells (a mesh whose nodes were rounded to a "
            f"lower precision counts as curved)")
    if counts["unresolved"]:
        raise ValueError(
            f"{counts['unresolved']} of {n_cell} cells of the order-{order} mesh cannot be told from curved ones: "
            f"in their own coordinates the Jacobian varies by up to {worst['unresolved'][0]:.1e} and det J by up "
            f"to {worst['unresolved'][1]:.1e}, within the round-off of {points.dtype} coordinates at their size "
            f"and position but too much for the scalar curl and the divergence; use points of a higher "
            f"precision (mesh.double()) or cells of better shape")


def _determinants(target, dtype: torch.dtype) -> torch.Tensor:
    """``det J_K`` of every cell of an affine mesh at the centroid, in ``dtype``, differentiable in ``mesh.points``.

    Raises ``ValueError`` if a cell is degenerate (a zero or non-finite determinant, also on meshes of order 1)
    or, on a higher-order mesh, curved or unresolved (see :func:`_check_affine`). Negative determinants
    (reversed cells) are kept.
    """
    mesh, cell = target.mesh, target.cell
    points = mesh.points
    elements = mesh.elements().to(points.device)
    order = target.mesh_order
    if order > 1:
        _check_affine(cell, order, points, elements)
    centroid = torch.full((1, cell.dim), 1.0 / (cell.dim + 1), dtype=FLOAT64)
    _, grads = geometry_tables(cell, order, centroid)
    Jt = jacobian(points.to(dtype)[elements], grads.to(dtype=dtype, device=points.device))  # [E, 1, D, D]
    det = adjugate(Jt[:, 0])[1]
    with torch.no_grad():
        bad = ~torch.isfinite(det) | (det == 0) | ~torch.isfinite(1.0 / det)
    if bool(bad.any()):
        raise ValueError(
            f"{int(bad.sum())} of {det.shape[0]} cells have a zero or non-finite Jacobian determinant in {dtype}, "
            f"or one whose reciprocal overflows (degenerate cells, or cells too small for {dtype}): the scalar "
            f"curl and the divergence divide by det J")
    return det


def _essential(essential) -> Tuple[bool, object]:
    """``(restricted, selector of boundary_dofs)`` from the ``essential`` argument."""
    if essential is None:
        return False, None
    if isinstance(essential, (bool, np.bool_)) or (
            isinstance(essential, torch.Tensor) and essential.dtype == torch.bool and essential.dim() == 0):
        return bool(essential), None
    return True, essential


def _free_dofs(space, selector, device, copies: int = 1) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(free, new)``: the mask of the DOFs of ``space`` off the closure of the selected facets, each repeated
    ``copies`` times (the components of a node-major vector field), and their indices among the free ones."""
    free = ~space.boundary_dofs(selector)
    if copies > 1:
        free = free.repeat_interleave(copies)
    free = free.to(device)
    return free, torch.cumsum(free.long(), 0) - 1


def _sorted_matrix(rows, cols, values, shape, dtype: torch.dtype, device) -> SparseMatrix:
    """The matrix of the parts (distinct pairs), the entries sorted by row and column."""
    n_rows, n_cols = shape
    row, col, val = _cat(rows, torch.long, device), _cat(cols, torch.long, device), _cat(values, dtype, device)
    # The indices are read back from the sorted keys, which keeps the peak memory of the sort at about twice that
    # of the result.
    stride = max(n_cols, 1)
    key = row * stride + col
    del row, col
    key, order = torch.sort(key)
    val = val[order]
    del order
    row = torch.div(key, stride, rounding_mode="floor")
    col = key - row * stride
    del key
    return SparseMatrix(val, row, col, shape=(n_rows, n_cols))


def _cat(parts, dtype: torch.dtype, device) -> torch.Tensor:
    """Concatenate and release the parts (one copy of the entries at a time)."""
    out = torch.cat(parts) if parts else torch.zeros(0, dtype=dtype, device=device)
    parts.clear()
    return out


def discrete_derivative(source, target, *, essential=None, dtype: Optional[torch.dtype] = None,
                        device=None) -> SparseMatrix:
    r"""The matrix of the derivative from ``source`` to ``target`` (experimental).

    The derivative is the one of the de Rham complex that joins the two
    spaces: ``"Lagrange"`` → ``"N1curl"`` the gradient, ``"N1curl"`` →
    ``"RT"`` (3-D) the curl, ``"N1curl"`` → ``"DG"`` (2-D) the scalar curl
    ``∂_x u_y - ∂_y u_x``, ``"Lagrange"`` → ``"RT"`` (2-D) the rotated
    gradient ``rot u = (∂_y u, -∂_x u)`` and ``"RT"`` → ``"DG"`` the
    divergence. See :mod:`tensormesh.space.derham`.

    Parameters
    ----------
    source, target : FunctionSpace
        Spaces on the same mesh (the same object). The target must contain
        the derivative of every source function: its degree is at least that
        of the source (``"N1curl"``, ``"RT"``) or that of the source minus
        one (``"DG"``).
    essential : None, bool, str or torch.Tensor, optional
        ``None`` or ``False`` (default): the matrix on all DOFs. Otherwise
        the essential (homogeneous Dirichlet) conditions on a set of facets,
        ``True`` for every boundary facet or a selector of
        :meth:`FunctionSpace.boundary_dofs` (a side-set name, a boolean facet
        mask or facet ids): the rows and the columns of the DOFs on the
        closure of these facets are left out, the others keep their order, so
        that row ``i`` of the result is the ``i``-th DOF of
        ``torch.nonzero(~target.boundary_dofs(selector))`` (``selector =
        None`` for ``True``), and likewise for the columns.
    dtype : torch.dtype, optional
        A real floating or a complex dtype; default the dtype of
        ``mesh.points``. The entries are real: a complex dtype gives the same
        values with a zero imaginary part, for products with complex
        operators (``G.T @ (A @ G)``).
    device : torch.device or str, optional
        Default the device of ``mesh.points``.

    Returns
    -------
    SparseMatrix
        ``[target.n_dofs, source.n_dofs]`` (fewer rows and columns with
        ``essential``), the entries sorted by row and column, without
        structural zeros. Gradient, curl (3-D) and rot matrices do not depend
        on the geometry, and their entries carry no graph. The scalar curl
        (2-D) and divergence matrices are ``1 / det J_K`` times reference
        blocks, differentiable in ``mesh.points``; ``det J_K`` and the
        division are computed in the precision of the points promoted with
        ``dtype`` and cast to ``dtype`` once.

    Raises
    ------
    TypeError
        If a space is not a :class:`FunctionSpace`, or ``dtype`` is neither a
        real floating nor a complex dtype.
    ValueError
        If the spaces live on different meshes, are not joined by a
        derivative of the complex, the target is of too low a degree, or the
        target is ``"DG"`` and a cell of the mesh is degenerate (a zero or
        non-finite ``det J``), curved, or not resolved at the precision of
        the points.

    Notes
    -----
    Each row is computed in the cell in which
    :meth:`FunctionSpace.interpolate` evaluates the functional of that DOF,
    from blocks of the reference cell computed once per orientation of the
    entity in the cell (and cached per process for the shipped families);
    the cost is that of gathers over the non-zeros and one sort of them.
    Meshes of order 1 are affine. On a higher-order mesh a cell is affine
    when its Jacobian, compared with the one at its centroid in the cell's
    own coordinates, is the same at every node of the geometry up to four
    times the worst-case round-off of a Jacobian computed from coordinates
    in the precision of the points, and up to ``sqrt(eps)``.

    The matrices multiply DOF vectors along their first axis; for a batch
    ``x`` of shape ``[..., V.n_dofs]``, ``(G @ x.reshape(-1,
    V.n_dofs).T).T.reshape(*x.shape[:-1], W.n_dofs)``.

    Examples
    --------
    .. code-block:: python

        from tensormesh import Mesh
        from tensormesh.space import FunctionSpace, discrete_curl, discrete_divergence, discrete_gradient

        mesh = Mesh.gen_cube(chara_length=0.3)
        k = 2
        V, W = FunctionSpace(mesh, "Lagrange", k), FunctionSpace(mesh, "N1curl", k)
        Q, U = FunctionSpace(mesh, "RT", k), FunctionSpace(mesh, "DG", k - 1)
        G, C, D = discrete_gradient(V, W), discrete_curl(W, Q), discrete_divergence(Q, U)
        u = V.interpolate(lambda x: x.sin().prod(-1))
        E = G @ u                     # the DOFs of grad u in W; C @ E vanishes
        G0 = discrete_gradient(V, W, essential=True)      # on the DOFs off the boundary
    """
    op = _operator(source, target)
    points = source.mesh.points
    dtype = points.dtype if dtype is None else dtype
    if not isinstance(dtype, torch.dtype) or not (dtype.is_floating_point or dtype in _COMPLEX):
        raise TypeError(f"dtype must be a real floating or a complex dtype, got {dtype!r}")
    device = points.device if device is None else torch.device(device)
    dim = source.dim
    # the determinant and the division in the precision of the points promoted with the requested one
    work = torch.promote_types(points.dtype, _COMPLEX.get(dtype, dtype))
    det = _determinants(target, work) if op == "div" or (op == "curl" and dim == 2) else None
    restricted, selector = _essential(essential)
    n_rows, n_cols = target.n_dofs, source.n_dofs
    if restricted:
        (free_rows, new_rows), (free_cols, new_cols) = _free_dofs(target, selector, device), \
            _free_dofs(source, selector, device)
        n_rows, n_cols = int(free_rows.sum()), int(free_cols.sum())

    cell_dofs = source.cell_dofs.to(device)
    family_key = (type(source.family), source.degree, type(target.family), target.degree, source.cell, op)
    cacheable = type(source.family) in _SHIPPED and type(target.family) in _SHIPPED
    blocks: Dict[tuple, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}       # on the device
    rows, cols, values = [], [], []
    finite = None                                        # the divided values are all finite (one sync at the end)
    dual = target._dual()
    for d in range(dim + 1):
        k = target.dofs_per_entity[d]
        if k == 0:
            continue
        r, weights = dual[d]
        for ids, cells, loc in target._embedding_groups(d):
            if source.frame == "sorted":
                codes = source._cell_perm[cells]
            else:
                codes = torch.zeros_like(cells)
            for code in torch.unique(codes).tolist():
                key = (d, tuple(loc), code)
                if key not in blocks:
                    cached = _BLOCKS.get(family_key + key) if cacheable else None
                    if cached is None:
                        with torch.inference_mode(False):             # ordinary tensors, also for the cache
                            block = _reference_block(source, target, op, d, tuple(loc), code, r, weights)
                            keep = block.abs() > ZERO_TOLERANCE * block.abs().max()
                            i, j = torch.nonzero(keep, as_tuple=True)
                            cached = (i, j, block[i, j])
                        if cacheable:
                            _BLOCKS[family_key + key] = cached
                    i, j, entries = cached
                    blocks[key] = (i.to(device), j.to(device), entries.to(device))
                i, j, entries = blocks[key]
                sel = codes == code
                ent_ids, ent_cells = ids[sel].to(device), cells[sel].to(device)
                target_dofs = target._offsets[d] + ent_ids[:, None] * k                    # [n, 1]
                row = (target_dofs + i[None, :]).reshape(-1)
                col = cell_dofs[ent_cells][:, j].reshape(-1)
                if det is None:
                    val = entries.to(dtype).expand(ent_ids.shape[0], -1).reshape(-1)
                else:
                    scale = det[ent_cells.to(det.device)].to(device=device)
                    val = (entries.to(work)[None, :] / scale[:, None]).to(dtype).reshape(-1)
                    part = torch.isfinite(val).all()
                    finite = part if finite is None else finite & part
                if restricted:                    # restrict each part, before the parts are concatenated
                    keep = free_rows[row] & free_cols[col]
                    row, col, val = new_rows[row[keep]], new_cols[col[keep]], val[keep]
                rows.append(row)
                cols.append(col)
                values.append(val)
    if finite is not None and not bool(finite):
        raise ValueError(
            f"the {op} overflows in {dtype}: its entries, reference values over det J (down to "
            f"{float(det.detach().abs().min()):.1e} in absolute value), exceed the range of {dtype}; use a wider "
            f"dtype or rescale the mesh")
    return _sorted_matrix(rows, cols, values, (n_rows, n_cols), dtype, device)


def _named(name: str, expected: Tuple[str, ...]):
    def check(source, target, **kwargs) -> SparseMatrix:
        op = _operator(source, target)
        if op not in expected:
            raise ValueError(f"{name}: the derivative from {source.family.name!r} to {target.family.name!r} in "
                             f"{source.dim}-D is the {op}, use discrete_derivative or the function of that name")
        return discrete_derivative(source, target, **kwargs)
    return check


def discrete_gradient(source, target, **kwargs) -> SparseMatrix:
    r"""The discrete gradient ``"Lagrange"`` ``k`` → ``"N1curl"`` ``k' >= k`` (experimental).

    :func:`discrete_derivative` with a check of the operator; the keywords
    are those of :func:`discrete_derivative`. Its entries do not depend on
    the geometry; from ``"Lagrange"`` 1 to ``"N1curl"`` 1 they are the signed
    edge-vertex incidences, ``-1`` at the lower and ``+1`` at the higher
    vertex id of every edge. On a mesh with points no cell uses,
    ``"Lagrange"`` of the mesh order has a DOF at each of them and the
    matrix a zero column there.
    """
    return _named("discrete_gradient", ("grad",))(source, target, **kwargs)


def discrete_curl(source, target, **kwargs) -> SparseMatrix:
    r"""The discrete curl ``"N1curl"`` ``k`` → ``"RT"`` ``k' >= k`` (3-D) or → ``"DG"`` ``k' >= k - 1`` (2-D).

    :func:`discrete_derivative` with a check of the operator (experimental).
    In 3-D its entries do not depend on the geometry (from ``"N1curl"`` 1 to
    ``"RT"`` 1 the face-edge incidences, to the round-off of the face rule);
    in 2-D it is the scalar curl ``∂_x u_y - ∂_y u_x``, ``1 / det J_K`` times
    reference blocks, on meshes of affine cells.
    """
    return _named("discrete_curl", ("curl",))(source, target, **kwargs)


def discrete_rot(source, target, **kwargs) -> SparseMatrix:
    r"""The discrete rotated gradient ``"Lagrange"`` ``k`` → ``"RT"`` ``k' >= k`` in 2-D (experimental).

    ``rot u = (∂_y u, -∂_x u)``, the curl of ``u e_z``, so that ``div rot u =
    0``: :func:`discrete_derivative` with a check of the operator. Its
    entries do not depend on the geometry.
    """
    return _named("discrete_rot", ("rot",))(source, target, **kwargs)


def discrete_divergence(source, target, **kwargs) -> SparseMatrix:
    r"""The discrete divergence ``"RT"`` ``k`` → ``"DG"`` ``k' >= k - 1`` (experimental).

    :func:`discrete_derivative` with a check of the operator: ``1 / det
    J_K`` times reference blocks, on meshes of affine cells (``ValueError``
    on degenerate, curved or unresolved cells), differentiable in
    ``mesh.points``.
    """
    return _named("discrete_divergence", ("div",))(source, target, **kwargs)


def nodal_interpolation(source, target, *, essential=None, dtype: Optional[torch.dtype] = None,
                        device=None) -> SparseMatrix:
    r"""The matrix Π of the interpolation of vector ``"Lagrange"`` fields into ``"N1curl"`` or ``"RT"`` (experimental).

    For a vector field ``v`` of ``D`` copies of the scalar ``"Lagrange"``
    space ``source``, ``Π @ v`` is the DOF vector of the interpolant of ``v``
    in ``target``: the target functionals (the moments of the tangential
    components on edges, faces and cells for ``"N1curl"``, of the flux through
    facets and of the field on cells for ``"RT"``) applied to ``v``, each in
    the cell in which :meth:`FunctionSpace.interpolate` evaluates it, so
    that ``Π @ v`` equals ``target.interpolate(v)`` for the function ``v``
    (``v`` is continuous, so every cell around an entity gives the same
    value). This is the transfer from the nodal auxiliary space of the
    preconditioners of Hiptmair and Xu (2007) and of Kolev and Vassilevski
    (2009, 2012); :class:`~tensormesh.space.AMS` and
    :class:`~tensormesh.space.ADS` build it.

    Parameters
    ----------
    source : FunctionSpace
        A ``"Lagrange"`` space of any degree; the vector field has ``D =
        mesh dimension`` components.
    target : FunctionSpace
        An ``"N1curl"`` or ``"RT"`` space on the same mesh (the same object).
    essential : None, bool, str or torch.Tensor, optional
        As for :func:`discrete_derivative`: ``True`` or a selector of
        :meth:`FunctionSpace.boundary_dofs` leaves out the rows of the target
        DOFs and the columns of all ``D`` components of the source DOFs on
        the closure of the selected facets, the others keeping their order.
    dtype : torch.dtype, optional
        A real floating or a complex dtype (real values); default the dtype
        of ``mesh.points``. The geometry is evaluated in the precision of the
        points promoted with the requested one.
    device : torch.device or str, optional
        Default the device of ``mesh.points``.

    Returns
    -------
    SparseMatrix
        ``[target.n_dofs, D * source.n_dofs]`` (fewer rows and columns with
        ``essential``), the entries sorted by row and column. The columns are
        node-major, column ``D * j + c`` the component ``c`` at DOF ``j`` of
        ``source``, the order of a vector field of :class:`SpaceField` with
        ``components = D``; ``Π[:, c::D]`` is the interpolation of the
        component ``c``. The entries depend on the geometry (the tangents and
        normals of the entities) and are differentiable in ``mesh.points``;
        an entry that vanishes for every geometry of the cells is left out
        (on a mesh of order 1, where the cells are affine, also those that
        vanish by the orthogonality of the moments), so the pattern does not
        depend on the geometry (entries that vanish for one geometry, such as
        those of an edge parallel to an axis, are kept as zeros).

    Raises
    ------
    TypeError
        If a space is not a :class:`FunctionSpace`, or ``dtype`` is not a
        real floating or a complex dtype.
    ValueError
        If the spaces live on different meshes, ``source`` is not a
        ``"Lagrange"`` space or ``target`` is not an ``"N1curl"`` or
        ``"RT"`` space.

    Notes
    -----
    On a mesh of order 1 at degree 1 the entry of an edge ``e = (a, b)``
    (vertices in ascending global id) and of the component ``c`` at a vertex
    of the edge is ``(x_b - x_a)_c / 2``: Π maps the nodal vector field to the
    tangential moments of its linear interpolant on the edges, which is the
    interpolation matrix of the lowest-order AMS (Kolev and Vassilevski,
    2009). A vector field ``v = grad φ`` of a linear ``φ`` is reproduced
    exactly, ``Π @ (∇φ at the nodes) = G @ φ`` with ``G`` the discrete
    gradient.

    Examples
    --------
    .. code-block:: python

        V, W = FunctionSpace(mesh, "Lagrange", 1), FunctionSpace(mesh, "N1curl", 1)
        Pi = nodal_interpolation(V, W)
        v = torch.stack([f(x) for f in (fx, fy, fz)], dim=-1)       # [n_nodes, 3] at the DOF points of V
        E = Pi @ v.reshape(-1)                                       # the N1curl interpolant of v
    """
    for what, space in (("source", source), ("target", target)):
        if not isinstance(space, FunctionSpace):
            raise TypeError(f"{what} must be a FunctionSpace, got {type(space).__name__}")
    if source.mesh is not target.mesh:
        raise ValueError("source and target must be spaces on the same mesh (the same Mesh object)")
    if _family_name(source) != "Lagrange" or _family_name(target) not in ("N1curl", "RT"):
        raise ValueError(f"nodal_interpolation maps vector 'Lagrange' fields into 'N1curl' or 'RT', got "
                         f"{source.family.name!r} -> {target.family.name!r}")
    mesh = source.mesh
    points = mesh.points
    dtype = points.dtype if dtype is None else dtype
    if not isinstance(dtype, torch.dtype) or not (dtype.is_floating_point or dtype in _COMPLEX):
        raise TypeError(f"dtype must be a real floating or a complex dtype, got {dtype!r}")
    device = points.device if device is None else torch.device(device)
    dim, cell = source.dim, source.cell
    # the geometry in the precision of the points promoted with the requested one
    work = torch.promote_types(points.dtype, _COMPLEX.get(dtype, dtype))
    pdevice = points.device
    coords_all = points.to(work)
    elements = mesh.elements().to(pdevice)
    restricted, selector = _essential(essential)
    n_rows, n_cols = target.n_dofs, dim * source.n_dofs
    if restricted:
        (free_rows, new_rows), (free_cols, new_cols) = _free_dofs(target, selector, device), \
            _free_dofs(source, selector, device, copies=dim)
        n_rows, n_cols = int(free_rows.sum()), int(free_cols.sum())
    cell_dofs = source.cell_dofs.to(device)
    components = torch.arange(dim, device=device)
    eye = torch.eye(dim, dtype=work, device=pdevice)
    # "N1curl" and "RT" live on simplices: a mesh of order 1 maps each cell affinely, its pull-backs do not depend
    # on the quadrature point
    affine = source.mesh_order == 1
    rows, cols, values = [], [], []
    dual = target._dual()
    for d in range(dim + 1):
        k = target.dofs_per_entity[d]
        if k == 0:
            continue
        r, weights = dual[d]
        w = weights.reshape(k, weights.shape[1], -1)                                  # [k, Q, S]
        for ids, cells, loc in target._embedding_groups(d):
            xi, jac = embed(cell, loc, r)                       # mesh-frame points [Q, D], ∂ξ/∂r [D, d]
            with torch.inference_mode(False):
                phi, _ = tabulate_family(source, xi)                                   # [Q, nb]
                scalar = torch.einsum("iqs,qj->ijqs", w.to(phi.dtype), phi)           # [k, nb, Q, S]
                # an entry is Σ_q Σ_s scalar · (the pull-back at q): on an affine cell it vanishes with Σ_q scalar
                # for every geometry, on a curved one only with scalar at every q
                size = scalar.sum(dim=2).abs().sum(dim=-1) if affine else scalar.abs().sum(dim=(2, 3))
                i, j = torch.nonzero(size > ZERO_TOLERANCE * size.max(), as_tuple=True)
                scalar = scalar[i, j]                                                  # [p, Q, S]
            _, grads = geometry_tables(cell, source.mesh_order, xi)
            coords = coords_all[elements[cells.to(pdevice)]]                           # [n, n_geom, D]
            Jt = jacobian(coords, grads.to(dtype=work, device=pdevice))                # [n, Q, D, D]
            n, n_q = coords.shape[0], xi.shape[0]
            jac = jac.to(dtype=work, device=pdevice)
            # the target pull-backs of the unit vectors: [n, Q, S, D]
            ghat = torch.stack([target._pull_back(d, eye[c].expand(n, n_q, dim), Jt, jac).reshape(n, n_q, -1)
                                for c in range(dim)], dim=-1)
            entries = torch.einsum("pqs,nqsc->npc", scalar.to(dtype=work, device=pdevice), ghat)
            i, j = i.to(device), j.to(device)
            target_dofs = target._offsets[d] + ids.to(device)[:, None] * k                # [n, 1]
            row = (target_dofs + i[None, :])[:, :, None].expand(-1, -1, dim).reshape(-1)
            col = (cell_dofs[cells.to(device)][:, j][:, :, None] * dim + components).reshape(-1)
            val = entries.to(device=device).to(dtype).reshape(-1)
            if restricted:                        # restrict each part, before the parts are concatenated
                keep = free_rows[row] & free_cols[col]
                row, col, val = new_rows[row[keep]], new_cols[col[keep]], val[keep]
            rows.append(row)
            cols.append(col)
            values.append(val)
    return _sorted_matrix(rows, cols, values, (n_rows, n_cols), dtype, device)
