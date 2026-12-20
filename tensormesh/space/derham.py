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
so it has a matrix, which :func:`discrete_derivative` assembles as a
:class:`~tensormesh.sparse.SparseMatrix` of shape ``[target.n_dofs,
source.n_dofs]``: column ``j`` holds the DOFs, in the target space, of the
derivative of basis function ``j`` of the source space. For every DOF
vector ``u`` of the source, ``A @ u`` is the DOF vector of the derivative of
the function ``u``: ``W.evaluator().value(G @ u)`` equals
``V.evaluator().grad(u)`` at every point, and so on. :func:`discrete_gradient`,
:func:`discrete_curl`, :func:`discrete_rot` and :func:`discrete_divergence`
are the same function, with a check of the operator.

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
``"DG"`` space (it is a polynomial over ``det J``).

*Complex property.* ``C @ G``, ``D @ C`` (3-D) and the 2-D products vanish to
round-off, and with ``essential`` the matrices restricted to the free DOFs
form the complex with essential (homogeneous Dirichlet) conditions: the
derivative of a source function that vanishes on the closure of the
selected facets vanishes there too, so no free column reaches a removed row.
The dimensions of the cohomology of both complexes are the Betti numbers of
the domain (without conditions) and of the domain relative to its boundary
(with conditions on the whole boundary).

*Commuting diagrams.* The DOFs of ``"N1curl"`` and ``"RT"`` are the moments
of Nédélec (1980) and of Raviart and Thomas (1977), whose interpolants
commute with the derivatives: ``discrete_curl(W, Q) @ W.interpolate(E)`` is
``Q.interpolate(curl E)`` up to the quadrature error of the moments (to
round-off for polynomial fields of degree ``<= k + 1``), and
``discrete_divergence(Q, U) @ Q.interpolate(F)`` is the L2 projection of
``div F`` onto ``"DG"`` ``k - 1``. ``"Lagrange"`` and ``"DG"`` interpolate at
nodes, so ``G @ V.interpolate(u)`` equals ``W.interpolate(grad u)`` for ``u``
of degree ``<= k`` (any ``u`` at ``k = 1``), and differs from it by the
interpolation error otherwise.

The matrices are what the auxiliary-space preconditioners of Hiptmair and Xu
(2007) and of Kolev and Vassilevski (2009, 2012) take as the discrete
gradient and curl; their other ingredient, the interpolation of vector
``"Lagrange"`` fields into ``"N1curl"`` and ``"RT"``, would apply the same
target functionals to the values of the source basis.

**Experimental:** the interface may still change.
"""
import math
from typing import Dict, Optional, Tuple

import torch

from ..sparse import SparseMatrix
from .families import DGFamily, LagrangeFamily, N1curlFamily, RTFamily
from .space import FunctionSpace
from .tables import (FLOAT64, adjugate, embed, fold_sorted, geometry_tables, jacobian, matvec, perms,
                     tabulate_family, to_sorted)

__all__ = ["discrete_derivative", "discrete_gradient", "discrete_curl", "discrete_rot", "discrete_divergence"]

#: an entry of a reference block at most this times the largest entry of the block is a structural zero: at
#: degrees 1 to 4 the kept entries are above 1e-3 of the largest and the round-off of the zeros below 1e-12
ZERO_TOLERANCE = 1e-9

_FAMILIES = (("Lagrange", LagrangeFamily), ("N1curl", N1curlFamily), ("RT", RTFamily), ("DG", DGFamily))

#: the kept entries ``(rows, columns, values)`` of the reference blocks, keyed by the families, degrees, cell,
#: operator, entity dimension, embedding and orientation code; the shipped families are stateless, so a block
#: computed for one mesh serves every mesh
_BLOCKS: Dict[tuple, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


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


def _determinants(target) -> torch.Tensor:
    """``det J_K`` of every cell of an affine mesh, in the dtype and on the device of ``mesh.points``.

    Raises ``ValueError`` if a cell of a higher-order mesh is curved (its Jacobian differs between the
    nodes of the geometry by more than ``sqrt(eps)`` of its size).
    """
    mesh, cell = target.mesh, target.cell
    points = mesh.points
    elements = mesh.elements().to(points.device)
    order = target.mesh_order
    centroid = torch.full((1, cell.dim), 1.0 / (cell.dim + 1), dtype=FLOAT64)
    if order > 1:
        # the Jacobian is a polynomial of degree order - 1: constant iff equal at the geometry nodes
        nodes = cell.get_basis(order, FLOAT64)
        _, grads = geometry_tables(cell, order, nodes)
        with torch.no_grad():
            coords = points.detach()[elements].to(FLOAT64)
            Jt = jacobian(coords, grads.to(device=coords.device))                         # [E, P, D, D]
            spread = (Jt - Jt[:, :1]).abs().amax(dim=(1, 2, 3))
            size = Jt[:, :1].abs().amax(dim=(1, 2, 3))
            curved = spread > math.sqrt(torch.finfo(points.dtype).eps) * size
            n_curved = int(curved.sum())
        if n_curved:
            raise ValueError(
                f"{n_curved} of {curved.shape[0]} cells of the order-{order} mesh are curved: there the scalar "
                f"curl and the divergence of a {target.dim}-D field are polynomials over det J, not functions "
                f"of the identity-mapped 'DG' space, so they have no matrix; build the space on a mesh of "
                f"straight cells")
    _, grads = geometry_tables(cell, order, centroid)
    Jt = jacobian(points[elements], grads.to(dtype=points.dtype, device=points.device))  # [E, 1, D, D]
    return adjugate(Jt[:, 0])[1]


def _free(space, essential) -> torch.Tensor:
    selector = None if essential is True else essential
    return ~space.boundary_dofs(selector)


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
        A real floating dtype; default the dtype of ``mesh.points``.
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
        blocks, differentiable in ``mesh.points``.

    Raises
    ------
    TypeError
        If a space is not a :class:`FunctionSpace`, or ``dtype`` is not a
        real floating dtype.
    ValueError
        If the spaces live on different meshes, are not joined by a
        derivative of the complex, the target is of too low a degree, or the
        target is ``"DG"`` and a cell of the mesh is curved.

    Notes
    -----
    Each row is computed in the cell in which
    :meth:`FunctionSpace.interpolate` evaluates the functional of that DOF,
    from blocks of the reference cell computed once per orientation of the
    entity in the cell; the cost is linear in the number of non-zeros. A
    mesh is affine where the Jacobian of every cell is the same at its
    geometry nodes up to ``sqrt(eps)`` of its size (always on meshes of
    order 1).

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
    if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
        raise TypeError(f"dtype must be a real floating dtype, got {dtype!r}")
    device = points.device if device is None else torch.device(device)
    dim = source.dim
    det = _determinants(target) if op == "div" or (op == "curl" and dim == 2) else None

    cell_dofs = source.cell_dofs.to(device)
    family_key = (type(source.family), source.degree, type(target.family), target.degree, source.cell, op)
    blocks: Dict[tuple, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}       # on the device
    rows, cols, values = [], [], []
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
                    if family_key + key not in _BLOCKS:
                        block = _reference_block(source, target, op, d, tuple(loc), code, r, weights)
                        keep = block.abs() > ZERO_TOLERANCE * block.abs().max()
                        i, j = torch.nonzero(keep, as_tuple=True)
                        _BLOCKS[family_key + key] = (i, j, block[i, j])
                    i, j, entries = _BLOCKS[family_key + key]
                    blocks[key] = (i.to(device), j.to(device), entries.to(device))
                i, j, entries = blocks[key]
                sel = codes == code
                ent_ids, ent_cells = ids[sel].to(device), cells[sel].to(device)
                target_dofs = target._offsets[d] + ent_ids[:, None] * k                    # [n, 1]
                rows.append((target_dofs + i[None, :]).reshape(-1))
                cols.append(cell_dofs[ent_cells][:, j].reshape(-1))
                if det is None:
                    values.append(entries.to(dtype).expand(ent_ids.shape[0], -1).reshape(-1))
                else:
                    scale = det[ent_cells.to(det.device)].to(device=device)
                    values.append((entries.to(scale.dtype)[None, :] / scale[:, None]).to(dtype).reshape(-1))
    n_rows, n_cols = target.n_dofs, source.n_dofs
    row, col, val = _cat(rows, torch.long, device), _cat(cols, torch.long, device), _cat(values, dtype, device)
    if essential is not None and essential is not False:
        free_rows = _free(target, essential).to(device)
        free_cols = _free(source, essential).to(device)
        keep = free_rows[row] & free_cols[col]
        new_rows = torch.cumsum(free_rows.long(), 0) - 1
        new_cols = torch.cumsum(free_cols.long(), 0) - 1
        row, col, val = new_rows[row[keep]], new_cols[col[keep]], val[keep]
        n_rows, n_cols = int(free_rows.sum()), int(free_cols.sum())
    # Sort by row and column (the pairs are distinct). The indices are read back from the sorted keys, which
    # keeps the peak memory of the sort at about twice that of the result.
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
    the geometry; at ``k = 1`` they are the signed edge-vertex incidences,
    ``-1`` at the lower and ``+1`` at the higher vertex id of every edge.
    """
    return _named("discrete_gradient", ("grad",))(source, target, **kwargs)


def discrete_curl(source, target, **kwargs) -> SparseMatrix:
    r"""The discrete curl ``"N1curl"`` ``k`` → ``"RT"`` ``k' >= k`` (3-D) or → ``"DG"`` ``k' >= k - 1`` (2-D).

    :func:`discrete_derivative` with a check of the operator (experimental).
    In 3-D its entries do not depend on the geometry (at ``k = 1`` the
    face-edge incidences); in 2-D it is the scalar curl ``∂_x u_y - ∂_y
    u_x``, ``1 / det J_K`` times reference blocks, on meshes of affine cells.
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
    on curved ones), differentiable in ``mesh.points``.
    """
    return _named("discrete_divergence", ("div",))(source, target, **kwargs)
