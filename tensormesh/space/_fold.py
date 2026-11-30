r"""Positions of the entries of one COO pattern in another (private).

The boundary assembler of :mod:`tensormesh.space` puts its matrix on the row
and column tensors of a given matrix ``K`` (``like=K``) so that the two can
be added: every entry of the boundary pattern is looked up in the pattern of
``K``, and the boundary values are scattered to the positions found. The
lookup is here, apart from any assembler, so that the interior-facet
assembler can build a union pattern on it.

**Experimental:** private; the interface may change.
"""
import math

import torch

__all__ = ["coo_positions"]

#: the largest number of columns whose keys ``r * n_cols + c`` (``r, c < n_cols``) fit into int64
MAX_COLS = math.isqrt(2 ** 63 - 1)


def coo_positions(rows: torch.Tensor, cols: torch.Tensor, onto_rows: torch.Tensor, onto_cols: torch.Tensor,
                  n_cols: int) -> torch.Tensor:
    r"""Position in the pattern ``(onto_rows, onto_cols)`` of every entry ``(rows, cols)``.

    Parameters
    ----------
    rows, cols : torch.Tensor
        ``[m]`` integer tensors, the entries to place, in any order.
    onto_rows, onto_cols : torch.Tensor
        ``[nnz]`` integer tensors on the same device, the target pattern in
        its storage order; it may repeat entries.
    n_cols : int
        Number of columns of the matrices, which are square (row indices are
        below ``n_cols`` too): entry ``(r, c)`` has the key ``r * n_cols + c``,
        an int64, so ``n_cols`` is at most :data:`MAX_COLS` (3 037 000 499).

    Returns
    -------
    torch.Tensor
        ``[m]`` long, on the device of the target: for every entry the
        smallest position ``k`` in storage order with ``(onto_rows[k],
        onto_cols[k]) = (rows[i], cols[i])``.

    Raises
    ------
    ValueError
        If an entry does not occur in the target, also when its key is larger
        than every key of the target and when the target has no entries; the
        message names the first such entry in the order of ``rows``. If
        ``n_cols`` exceeds :data:`MAX_COLS`, where the keys would overflow.

    Notes
    -----
    The keys of the target are sorted stably, so repeated entries keep their
    storage order, and each key is looked up by a lower-bound search
    (:func:`torch.searchsorted`), which lands on the first of the repeats. The
    position found is clamped to the last key before the keys are compared,
    so a key beyond the last one is reported as missing instead of being read
    out of range. Nothing here depends on the values of either matrix, and
    the result is an ordinary tensor when the inputs are. Besides the result,
    the sorted keys and their permutation (``[nnz]`` each) are the largest
    temporaries.
    """
    if n_cols > MAX_COLS:
        raise ValueError(f"the keys row * n_cols + col of a matrix with {n_cols} columns overflow int64; at most "
                         f"{MAX_COLS} columns are supported")
    device = onto_rows.device
    query = rows.to(device=device, dtype=torch.long) * n_cols + cols.to(device=device, dtype=torch.long)
    if query.numel() == 0:
        return torch.zeros(0, dtype=torch.long, device=device)
    keys = onto_rows.to(dtype=torch.long) * n_cols + onto_cols.to(dtype=torch.long)
    if keys.numel() == 0:
        _missing(rows, cols, 0, query.numel(), "the target pattern has no entries")
    ordered, order = torch.sort(keys, stable=True)                # repeats keep their storage order
    del keys
    position = torch.searchsorted(ordered, query)                 # lower bound: the first of equal keys
    position.clamp_(max=ordered.numel() - 1)
    found = ordered[position] == query
    if not bool(found.all()):
        missing = ~found
        first = int(torch.nonzero(missing)[0, 0])
        _missing(rows, cols, first, int(missing.sum()), None)
    return order[position]


def _missing(rows: torch.Tensor, cols: torch.Tensor, first: int, count: int, reason) -> None:
    detail = f" ({reason})" if reason else ""
    raise ValueError(
        f"{count} entr{'y' if count == 1 else 'ies'} of the form are not in the pattern of the matrix given as "
        f"like=, the first is (row {int(rows[first])}, column {int(cols[first])}){detail}. like= needs a matrix "
        f"whose pattern holds every entry of the form: assembled on the same fields and spaces, with the same "
        f"numbering, by a form that executes every pair of fields this one executes"
    )
