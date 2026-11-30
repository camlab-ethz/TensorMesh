r"""Nédélec (first kind) and Raviart–Thomas elements of degree 1 to 4 by moments (private).

The construction behind the families ``"N1curl"`` and ``"RT"`` of
:mod:`tensormesh.space.families` above degree 1; at degree 1 the families keep
their closed forms (Whitney 1-forms, lowest-order Raviart–Thomas functions),
which this construction reproduces to round-off.

Notation: ``D`` the dimension of the cell, ``k`` the degree, ``η`` the
coordinates of the sorted reference cell (vertices ``0, e_1, …, e_D``),
``P_m`` the polynomials of total degree ``<= m`` (``{0}`` for ``m < 0``) and
``P̃_m`` the homogeneous ones. An entity of dimension ``d`` has canonical
parameters ``r`` in the unit ``d``-simplex (vertices ``0, e_1, …, e_d``),
its vertices taken in ascending global id; on the sorted reference cell that
is :func:`~tensormesh.space.tables.embed` of the rows of ``cell.edge`` and
``cell.face``.

* :func:`monomials`: the exponents ``α`` of the monomials ``r^α`` of ``P_m``,
  by ascending total degree and, within a degree, the exponent tuple in
  descending lexicographic order (``1; r_1, r_2; r_1², r_1 r_2, r_2²; …``).
* :func:`orthonormal_basis`: the test basis ``q_0, q_1, …`` of ``P_m`` on the
  unit ``d``-simplex, the Gram–Schmidt orthonormalisation of those monomials
  for ``⟨p, q⟩ = d! ∫ p q``, each ``q_j`` with a positive coefficient on its
  own monomial (``q_0 = 1``; ``q_1 = √3 (2r − 1)`` on an edge). The
  orthogonalisation is exact (rational arithmetic); only the normalisation
  is rounded. A vector test space ``P_m^c`` has the basis ``q_s e_i``,
  numbered ``j = s · c + i``.
* :func:`dual`: the DOFs, moments ``ℓ_j(g) = ∫ ĝ(r) · q_j(r) dr`` of the
  entity-intrinsic pull-back ``ĝ`` (``J_e^T g`` for ``"N1curl"`` on edges,
  faces and cells; ``N_c · g`` on facets and ``adj(J̃) g`` on cells for
  ``"RT"``, as :class:`~tensormesh.space.FunctionSpace` computes them) as
  quadrature rules in the format of the family protocol, with the rules
  ``Line.get_quadrature(max(9, 2k))`` on edges,
  ``Triangle.get_quadrature(max(8, 2k))`` on triangles and
  ``Tetrahedron.get_quadrature(max(8, 2k))`` on tetrahedra.
* The basis ``φ̂_i`` is the one dual to these functionals on the sorted
  reference cell, ordered by entity dimension, within a dimension by
  ``cell.edge`` / ``cell.face``, within an entity by ``j``. It is computed from
  a spanning set ``s_m`` of the space (:func:`spanning_set`: ``p e_c`` for
  ``p`` in an orthonormal basis of ``P_{k−1}`` on the reference cell, and
  ``η p`` (``"RT"``), ``rot(η) p`` (2-D ``"N1curl"``, ``rot(η) = (−η_2,
  η_1)``) or ``η × (p e_i)`` (3-D ``"N1curl"``) for the same ``p``, a
  redundant set), the generalised Vandermonde matrix ``A[i, m] = ℓ_i(s_m)``
  (the same rules, exact for these products) and a right inverse ``C`` of
  ``A`` (``A C = I``, the minimum-norm one from a singular value
  decomposition, in float64): ``φ̂_i = Σ_m C[m, i] s_m``, kept as coefficients
  of the monomials of ``P_k``. ``A`` has full row rank because the
  functionals are unisolvent; any right inverse and any spanning set give the
  same functions. The orthonormal polynomials keep ``A`` well conditioned
  (condition number below 300 up to ``k = 4``); with monomials in their place
  it reaches about ``6 · 10⁴`` at ``k = 4`` in 3-D, and the derivatives lose
  two more digits.
* :func:`tabulate`: values and the curl or divergence at any points from
  those coefficients, the derivatives taken on the coefficients
  (``∂_l r^α = α_l r^{α − e_l}``, kept over the monomials of ``P_{k−1}``),
  so that no negative power is evaluated. Points given as tensors keep
  their graph; nested sequences and arrays are read as float64.
* :func:`element`: everything above for one (family, cell, degree), built
  once per process outside :func:`torch.inference_mode` (a first use under
  inference mode does not leave inference tensors in the cache), with the
  duality residual of the cached tables; :func:`dual` returns copies.
* :func:`check` raises :class:`NotImplementedError` for everything
  :func:`supported` rejects; :func:`tabulate`, :func:`dual` and
  :func:`dofs_per_entity` call it first, and so do the families at every
  degree, degree 1 included.

**Experimental and private:** the interface may change.
"""
import functools
import itertools
import math
import numbers
from fractions import Fraction
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import torch

from ..element import Line, Tetrahedron, Triangle
from .tables import CPU, FLOAT64, adjugate, embed

__all__ = ["FAMILIES", "MAX_DEGREE", "supported", "check", "as_points", "dofs_per_entity", "moment_space",
           "monomials", "orthonormal_basis", "monomial_values", "spanning_set", "element", "dual", "tabulate"]

#: the families built here
FAMILIES = ("N1curl", "RT")
#: the highest supported degree
MAX_DEGREE = 4
_CELLS = (Triangle, Tetrahedron)
_DERIVATIVE = {"N1curl": "curl", "RT": "div"}


def supported(cell, degree) -> bool:
    """Whether the families exist on ``cell`` at ``degree``: triangles and tetrahedra, integers 1 to 4.

    ``bool`` is not an integer here, nor are floats such as ``1.0``.
    """
    return (cell in _CELLS and isinstance(degree, numbers.Integral) and not isinstance(degree, bool)
            and 1 <= degree <= MAX_DEGREE)


def check(family: str, cell, degree) -> int:
    r"""``degree`` as an ``int`` if :func:`supported` accepts ``cell`` and ``degree``.

    Raises
    ------
    ValueError
        For a family other than ``"N1curl"`` and ``"RT"``.
    NotImplementedError
        For everything :func:`supported` rejects: a cell other than a
        triangle or a tetrahedron, a degree that is not an integer from 1 to
        4 (``True``, ``1.0`` and ``5`` included).
    """
    if family not in FAMILIES:
        raise ValueError(f"family must be one of {FAMILIES}, got {family!r}")
    if not supported(cell, degree):
        raise NotImplementedError(f"{family!r} of degree {degree!r} on {getattr(cell, '__name__', cell)} cells is "
                                  f"not supported: degrees 1 to {MAX_DEGREE} on triangles and tetrahedra")
    return int(degree)


def dofs_per_entity(family: str, cell, degree) -> Tuple[int, ...]:
    """DOFs per vertex, edge, (face,) cell of ``family`` of degree ``k`` on ``cell``.

    ``"N1curl"``: ``(0, k, k(k − 1))`` in 2-D, ``(0, k, k(k − 1), k(k − 1)(k − 2)/2)`` in 3-D;
    ``"RT"``: ``(0, k, k(k − 1))`` in 2-D, ``(0, 0, k(k + 1)/2, k(k − 1)(k + 1)/2)`` in 3-D.
    :class:`NotImplementedError` (:func:`check`) for what :func:`supported` rejects.
    """
    k = check(family, cell, degree)
    if family == "N1curl":
        return (0, k, k * (k - 1)) if cell.dim == 2 else (0, k, k * (k - 1), k * (k - 1) * (k - 2) // 2)
    return (0, k, k * (k - 1)) if cell.dim == 2 else (0, 0, k * (k + 1) // 2, k * (k - 1) * (k + 1) // 2)


def as_points(points) -> torch.Tensor:
    r"""Points as a float64 CPU tensor: tensors are converted with ``.to`` (the graph is kept), anything else
    (a nested sequence, an array) is read as float64, never through the default (float32) dtype."""
    if isinstance(points, torch.Tensor):
        return points.to(dtype=FLOAT64, device=CPU)
    return torch.as_tensor(points, dtype=FLOAT64, device=CPU)


def moment_space(family: str, dim: int, degree: int, d: int) -> Optional[Tuple[int, int]]:
    """The test space ``P_m^c`` of the moments on entities of dimension ``d``, as ``(m, c)``.

    ``c`` is the number of components of the pull-back ``ĝ`` (``0`` for the
    scalar flux of ``"RT"`` on facets). ``None`` where the entity has no DOF.
    """
    k = int(degree)
    if family == "N1curl":
        m, c = (k - d, d) if d >= 1 else (-1, 0)          # P_{k-1} on edges, P_{k-2}^2 on faces, P_{k-3}^3
    elif d == dim - 1:
        m, c = k - 1, 0
    elif d == dim:
        m, c = k - 2, dim
    else:
        m, c = -1, 0
    return (m, c) if m >= 0 else None


# ---------------------------------------------------------------------------
# monomials and the orthonormal test bases
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def monomials(d: int, m: int) -> Tuple[Tuple[int, ...], ...]:
    """Exponents ``α`` of the monomials ``r^α``, ``|α| <= m``, of ``P_m`` in ``d`` variables.

    Ordered by ascending total degree and, within a degree, by the exponent
    tuple ``(α_1, …, α_d)`` in descending lexicographic order: in 2-D
    ``(0, 0); (1, 0), (0, 1); (2, 0), (1, 1), (0, 2); …``; at degree 2 in 3-D
    ``(2,0,0), (1,1,0), (1,0,1), (0,2,0), (0,1,1), (0,0,2)``. Empty for ``m < 0``.
    """
    out: List[Tuple[int, ...]] = []
    for n in range(m + 1):
        out.extend(sorted((a for a in itertools.product(range(n + 1), repeat=d) if sum(a) == n), reverse=True))
    return tuple(out)


def _simplex_moment(alpha: Sequence[int]) -> Fraction:
    """``∫ r^α dr`` over the unit ``d``-simplex, ``d = len(α)``: ``Π α_l! / (|α| + d)!``."""
    numerator = 1
    for a in alpha:
        numerator *= math.factorial(a)
    return Fraction(numerator, math.factorial(sum(alpha) + len(alpha)))


@functools.lru_cache(maxsize=None)
def _orthogonal(d: int, m: int) -> Tuple[Tuple[Tuple[Fraction, ...], ...], Tuple[Fraction, ...]]:
    r"""Exact Gram–Schmidt of :func:`monomials` ``(d, m)`` for ``⟨p, q⟩ = d! ∫ p q``.

    Returns the coefficients of the orthogonal ``q̃_j`` over the monomials
    (row ``j`` has ``j + 1`` entries and a unit coefficient on monomial
    ``j``) and the squared norms ``⟨q̃_j, q̃_j⟩``, all exact rationals.
    """
    mono = monomials(d, m)
    scale = math.factorial(d)
    gram = [[scale * _simplex_moment([a + b for a, b in zip(x, y)]) for y in mono] for x in mono]
    coefs: List[List[Fraction]] = []
    norms: List[Fraction] = []
    for j in range(len(mono)):
        v = [Fraction(0)] * (j + 1)
        v[j] = Fraction(1)
        for i in range(j):
            projection = sum((c * gram[a][j] for a, c in enumerate(coefs[i])), Fraction(0)) / norms[i]
            for a, c in enumerate(coefs[i]):
                v[a] -= projection * c
        norm = sum((v[a] * v[b] * gram[a][b] for a in range(j + 1) for b in range(j + 1)), Fraction(0))
        coefs.append(v)
        norms.append(norm)
    return tuple(tuple(c) for c in coefs), tuple(norms)


def orthonormal_basis(d: int, m: int) -> torch.Tensor:
    r"""Coefficients of the orthonormal test basis of ``P_m`` on the unit ``d``-simplex.

    Returns
    -------
    torch.Tensor
        ``[n, n]`` float64, lower triangular with a positive diagonal: row
        ``j`` holds the coefficients of ``q_j`` over :func:`monomials`
        ``(d, m)``. ``[0, 0]`` for ``m < 0``.
    """
    coefs, norms = _orthogonal(d, m)
    n = len(coefs)
    out = torch.zeros(n, n, dtype=FLOAT64, device=CPU)
    for j, (row, norm) in enumerate(zip(coefs, norms)):
        # c / sqrt(N) = sign(c) sqrt(c^2 / N): one rounding of an exact rational, one of the root
        out[j, :j + 1] = torch.tensor([math.copysign(math.sqrt(c * c / norm), c) for c in row],
                                      dtype=FLOAT64, device=CPU)
    return out


def monomial_values(points: torch.Tensor, exponents: torch.Tensor) -> torch.Tensor:
    r"""``[P, n]``: the monomials ``r^α`` (rows ``α`` of ``exponents [n, d]``) at ``points [P, d]``.

    Products of powers built by repeated multiplication, so ``0^0 = 1`` and
    no negative power occurs; differentiable in the points.
    """
    n_points, d = points.shape
    top = int(exponents.max()) if exponents.numel() else 0
    powers = [torch.ones_like(points)]
    for _ in range(top):
        powers.append(powers[-1] * points)
    table = torch.stack(powers, dim=-1)                                     # [P, d, top + 1]
    axes = torch.arange(d, device=points.device)[None, :]
    picked = table[:, axes, exponents.to(points.device)]                   # [P, n, d]
    out = picked[..., 0] if d else points.new_ones(n_points, exponents.shape[0])
    for axis in range(1, d):
        out = out * picked[..., axis]
    return out


def _exponents(d: int, m: int) -> torch.Tensor:
    return torch.tensor(monomials(d, m), dtype=torch.long, device=CPU).reshape(-1, d)


# ---------------------------------------------------------------------------
# spanning sets
# ---------------------------------------------------------------------------
def _levi_civita(a: int, b: int, c: int) -> int:
    return (a - b) * (b - c) * (c - a) // 2


def spanning_set(family: str, dim: int, degree: int, kind: str = "orthonormal") -> torch.Tensor:
    r"""A spanning set of the space of ``family`` of degree ``k`` on the ``dim``-simplex.

    ``kind = "orthonormal"`` (the one the basis is built from): ``p e_c`` for
    ``p`` in the orthonormal basis of ``P_{k−1}`` on the reference cell
    (:func:`orthonormal_basis`) and ``c = 0 … D − 1``, then, for the same
    ``p``, ``η p`` (``"RT"``), ``rot(η) p = (−η_2 p, η_1 p)`` (2-D
    ``"N1curl"``) or ``η × (p e_i)``, ``i = 0, 1, 2`` (3-D ``"N1curl"``).
    The set is redundant (``η p`` for ``p ∈ P_{k−2}`` lies in ``P_{k−1}^D``;
    ``η × (η p) = 0``). ``kind = "monomial"``: the monomial fields ``η^α e_c``
    of ``P_{k−1}^D``, then the same products with the monomials of
    ``P̃_{k−1}`` only (redundant for 3-D ``"N1curl"`` only), the construction
    of the design, kept for cross-checks: its Vandermonde matrix is much
    worse conditioned.

    Returns
    -------
    torch.Tensor
        ``[M, n, D]`` float64: the coefficients of each field over the
        monomials of ``P_k`` (:func:`monomials` ``(D, k)``), per component.
    """
    k = int(degree)
    mono = monomials(dim, k)
    index = {a: i for i, a in enumerate(mono)}
    low = monomials(dim, k - 1)
    if kind == "monomial":
        scalars = torch.eye(len(low), dtype=FLOAT64, device=CPU)
        tops = scalars[[i for i, a in enumerate(low) if sum(a) == k - 1]]
    elif kind == "orthonormal":
        scalars = tops = orthonormal_basis(dim, k - 1)
    else:
        raise ValueError(f"kind must be 'monomial' or 'orthonormal', got {kind!r}")

    def shifted(alpha, axis):
        return index[tuple(a + (i == axis) for i, a in enumerate(alpha))]

    fields = []
    for p in scalars:                                                       # P_{k-1}^D
        for c in range(dim):
            f = torch.zeros(len(mono), dim, dtype=FLOAT64, device=CPU)
            f[[index[a] for a in low], c] = p
            fields.append(f)
    for p in tops:                                                          # the extension of P_{k-1}^D
        if family == "RT" or dim == 2:
            f = torch.zeros(len(mono), dim, dtype=FLOAT64, device=CPU)
            for alpha, coef in zip(low, p.tolist()):
                if family == "RT":                                          # η q
                    for c in range(dim):
                        f[shifted(alpha, c), c] += coef
                else:                                                       # rot(η) q = (-η_2 q, η_1 q)
                    f[shifted(alpha, 1), 0] -= coef
                    f[shifted(alpha, 0), 1] += coef
            fields.append(f)
        else:                                                               # η × (q e_i)
            for i in range(3):
                f = torch.zeros(len(mono), dim, dtype=FLOAT64, device=CPU)
                for alpha, coef in zip(low, p.tolist()):
                    for c in range(3):
                        for j in range(3):
                            sign = _levi_civita(c, j, i)
                            if sign:
                                f[shifted(alpha, j), c] += sign * coef
                fields.append(f)
    return torch.stack(fields)


# ---------------------------------------------------------------------------
# functionals, Vandermonde matrix, basis
# ---------------------------------------------------------------------------
def _rule(d: int, degree: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(weights [Q], points [Q, d])``: the named rule on the unit ``d``-simplex, float64 CPU copies."""
    if d == 1:
        weights, points = Line.get_quadrature(max(9, 2 * degree), FLOAT64, CPU)
    elif d == 2:
        weights, points = Triangle.get_quadrature(max(8, 2 * degree), FLOAT64, CPU)
    else:
        weights, points = Tetrahedron.get_quadrature(max(8, 2 * degree), FLOAT64, CPU)
    return weights.clone(), points.clone()


def _functionals(family: str, cell, degree: int) -> Tuple[Optional[Tuple[torch.Tensor, torch.Tensor]], ...]:
    """The output of :func:`dual`: per entity dimension ``None`` or ``(points [Q, d], weights [k_d, Q, *shape])``."""
    dim = cell.dim
    out: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = []
    for d in range(dim + 1):
        space = moment_space(family, dim, degree, d)
        if space is None:
            out.append(None)
            continue
        m, c = space
        w, r = _rule(d, degree)
        q = monomial_values(r, _exponents(d, m)) @ orthonormal_basis(d, m).T      # [Q, n_s]: q_s(r_q)
        wq = (w[:, None] * q).T.contiguous()                                       # [n_s, Q]
        if c == 0:
            weights = wq
        else:                                                                      # q_s e_i, j = s * c + i
            n_s, n_q = wq.shape
            eye = torch.eye(c, dtype=FLOAT64, device=CPU)
            weights = torch.einsum("sq,ij->siqj", wq, eye).reshape(n_s * c, n_q, c)
        out.append((r, weights.contiguous()))
    return tuple(out)


def _entities(cell) -> Dict[int, List[Tuple[int, ...]]]:
    """The entities of the reference cell with DOFs, by dimension: ``cell.edge``, ``cell.face``, the cell."""
    dim = cell.dim
    out = {1: [tuple(int(v) for v in e) for e in cell.edge.tolist()]}
    if dim == 3:
        out[2] = [tuple(f) for f in cell.face]
    out[dim] = [tuple(range(dim + 1))]
    return out


def _pull_back(family: str, dim: int, d: int, g: torch.Tensor, jac: torch.Tensor) -> torch.Tensor:
    """``ĝ`` of fields ``g [M, Q, D]`` on an entity of the reference cell, ``jac = ∂η/∂r [D, d]``."""
    if family == "N1curl":
        return g @ jac                                                   # J_e^T g, [M, Q, d]
    if d == dim - 1:
        if dim == 2:
            t = jac[:, 0]
            normal = torch.stack([t[1], -t[0]])                          # N_c = (t_2, -t_1)
        else:
            normal = torch.linalg.cross(jac[:, 0], jac[:, 1])            # ∂η/∂r_1 × ∂η/∂r_2
        return g @ normal                                                # [M, Q]
    adj, _ = adjugate(jac)
    return g @ adj.T                                                     # adj(J) g, [M, Q, D]


def vandermonde(family: str, cell, degree: int, span: torch.Tensor,
                functionals=None) -> torch.Tensor:
    r"""``A [N, M]``, ``A[i, m] = ℓ_i(s_m)``: the functionals of :func:`dual` applied to fields ``s_m``.

    ``span`` holds the fields as in :func:`spanning_set` (``[M, n, D]`` over
    the monomials of ``P_k``); they are evaluated on the entities of the
    sorted reference cell, pulled back as in ``FunctionSpace`` and weighted
    with the rules of :func:`dual`. Rows are in the order of the basis.
    """
    dim = cell.dim
    k = int(degree)
    functionals = _functionals(family, cell, k) if functionals is None else functionals
    exponents = _exponents(dim, k)
    blocks = []
    for d, entities in sorted(_entities(cell).items()):
        if functionals[d] is None:
            continue
        r, weights = functionals[d]
        for loc in entities:
            xi, jac = embed(cell, loc, r)
            g = torch.einsum("qa,mac->mqc", monomial_values(xi, exponents), span)          # [M, Q, D]
            ghat = _pull_back(family, dim, d, g, jac)
            blocks.append(weights.reshape(weights.shape[0], -1) @ ghat.reshape(ghat.shape[0], -1).T)
    return torch.cat(blocks)


class Element(NamedTuple):
    r"""The cached data of one (family, cell, degree).

    Attributes
    ----------
    exponents : torch.Tensor
        ``[n, D]`` long, the monomials of ``P_k`` (:func:`monomials`).
    value : torch.Tensor
        ``[nb, n, D]`` float64, the coefficients of every basis function.
    deriv : torch.Tensor
        ``[nb, n', 3]`` (3-D curl) or ``[nb, n']`` (2-D curl, divergence),
        float64, the coefficients of the derivative over the monomials of
        ``P_{k−1}``, the first ``n'`` rows of ``exponents``.
    dual : tuple
        What :func:`dual` returns (``None`` or ``(points, weights)`` per
        entity dimension).
    singular_values : torch.Tensor
        ``[nb]``, the singular values of the Vandermonde matrix, descending.
    residual : float
        ``max |ℓ_i(φ̂_j) − δ_ij|``: the functionals of :func:`dual` applied, on
        the sorted reference cell, to the basis evaluated from ``value`` as
        :func:`tabulate` evaluates it (the residual of the cached tables, not
        that of the solve in the spanning set).
    """
    family: str
    cell: type
    degree: int
    exponents: torch.Tensor
    value: torch.Tensor
    deriv: torch.Tensor
    dual: tuple
    singular_values: torch.Tensor
    residual: float

    @property
    def condition(self) -> float:
        """The 2-norm condition number of the Vandermonde matrix."""
        s = self.singular_values
        return float(s[0] / s[-1])


def _derivative_coefficients(family: str, exponents: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """Coefficients of the curl or divergence of fields with monomial coefficients ``value [nb, n, D]``.

    Over the monomials of degree ``<= k - 1``, the first rows of ``exponents``
    (the order of :func:`monomials` is by ascending total degree).
    """
    dim = exponents.shape[1]
    rows = [tuple(e) for e in exponents.tolist()]
    top = max((sum(a) for a in rows), default=0)
    n_low = sum(1 for a in rows if sum(a) < top) if top else len(rows)
    index = {a: i for i, a in enumerate(rows[:n_low])}
    grad = torch.zeros((value.shape[0], n_low, dim, dim), dtype=FLOAT64, device=CPU)   # [nb, n', comp., dir.]
    for a, alpha in enumerate(rows):
        for axis in range(dim):
            if alpha[axis]:
                lower = tuple(e - (i == axis) for i, e in enumerate(alpha))
                grad[:, index[lower], :, axis] = alpha[axis] * value[:, a, :]
    if family == "RT":
        return sum(grad[..., c, c] for c in range(dim))
    if dim == 2:
        return grad[..., 1, 0] - grad[..., 0, 1]                            # ∂_1 φ_2 - ∂_2 φ_1
    return torch.stack([grad[..., 2, 1] - grad[..., 1, 2], grad[..., 0, 2] - grad[..., 2, 0],
                        grad[..., 1, 0] - grad[..., 0, 1]], dim=-1)


def _build(family: str, cell, degree: int, kind: str = "orthonormal") -> Element:
    dim = cell.dim
    functionals = _functionals(family, cell, degree)
    span = spanning_set(family, dim, degree, kind)
    A = vandermonde(family, cell, degree, span, functionals)                 # [N, M]
    U, S, Vh = torch.linalg.svd(A, full_matrices=False)
    C = Vh.T @ (U.T / S[:, None])                                            # [M, N], A C = I
    value = torch.einsum("mi,mac->iac", C, span).contiguous()                # [nb, n, D]
    # the residual of the tables that are cached: the functionals applied to the basis evaluated from `value`
    L = vandermonde(family, cell, degree, value, functionals)                # [N, N], ℓ_i(φ̂_j)
    residual = float((L - torch.eye(L.shape[0], dtype=FLOAT64, device=CPU)).abs().max())
    exponents = _exponents(dim, degree)
    deriv = _derivative_coefficients(family, exponents, value).contiguous()
    return Element(family, cell, degree, exponents, value, deriv, functionals, S, residual)


_CACHE: Dict[Tuple[str, type, int], Element] = {}


def element(family: str, cell, degree: int) -> Element:
    r"""The cached :class:`Element` of ``family`` on ``cell`` at ``degree`` (built on first use).

    Built under ``torch.inference_mode(False)``, so that the cached tensors
    are ordinary tensors also when the first use is under inference mode.

    Raises
    ------
    ValueError
        For a family other than ``"N1curl"`` and ``"RT"``.
    NotImplementedError
        For a cell other than a triangle or a tetrahedron, or a degree that
        is not an integer from 1 to 4.
    """
    degree = check(family, cell, degree)
    key = (family, cell, degree)
    out = _CACHE.get(key)
    if out is None:
        with torch.inference_mode(False):
            out = _build(family, cell, degree)
        _CACHE[key] = out
    return out


def dual(family: str, cell, degree: int) -> list:
    r"""The dual functionals in the format of the family protocol (copies of the cached tensors).

    One entry per entity dimension ``0 .. D``: ``None`` without DOFs, else
    ``(points [Q_d, d], weights [k_d, Q_d, *shape])`` with ``weights[j, q, …]
    = w_q q_j(r_q)`` and ``shape`` ``(1,)`` on ``"N1curl"`` edges, ``(2,)``
    on faces, ``(D,)`` on cells, ``()`` on ``"RT"`` facets.
    """
    out = element(family, cell, degree).dual
    return [None if item is None else (item[0].clone(), item[1].clone()) for item in out]


def tabulate(family: str, cell, degree: int, points) -> Dict[str, torch.Tensor]:
    r"""Values and derivative of the basis at points ``[P, D]`` of the sorted reference cell.

    Returns
    -------
    dict
        ``{"value": [P, nb, D], "curl": [P, nb, 3] or [P, nb]}`` (``"N1curl"``)
        or ``{"value": [P, nb, D], "div": [P, nb]}`` (``"RT"``), float64 on
        the CPU, for any ``P`` (zero included).

    Raises
    ------
    ValueError
        If ``points`` is not ``[P, D]``.
    NotImplementedError
        For what :func:`supported` rejects (:func:`check`).
    """
    el = element(family, cell, degree)
    pts = as_points(points)
    if pts.dim() != 2 or pts.shape[1] != cell.dim:
        raise ValueError(f"points must have the shape [P, {cell.dim}], got {tuple(pts.shape)}")
    mono = monomial_values(pts, el.exponents)                                 # [P, n]
    value = torch.einsum("pa,iac->pic", mono, el.value)
    low = mono[:, :el.deriv.shape[1]]                                         # the monomials of P_{k-1}
    if el.deriv.dim() == 2:
        deriv = torch.einsum("pa,ia->pi", low, el.deriv)
    else:
        deriv = torch.einsum("pa,iac->pic", low, el.deriv)
    return {"value": value, _DERIVATIVE[family]: deriv}
