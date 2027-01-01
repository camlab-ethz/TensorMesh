r"""Evaluation of DOF vectors at the quadrature points of the cells (experimental).

:class:`SpaceEvaluator` is the batched, differentiable operator "DOF vector →
values and derivatives at quadrature points" of a
:class:`~tensormesh.space.FunctionSpace`, for any family, without assembling
a matrix or materialising mapped basis tables, and its transpose
:meth:`~SpaceEvaluator.load` (values and derivatives at quadrature points →
DOF vector). :class:`EvaluatorBase` holds what every evaluator of the
subpackage shares: the points buffer, :meth:`~EvaluatorBase.update_points`,
the caching rules for geometry, the cast and move semantics, the working
copies of the canonical tables, the checks of DOF vectors and derivative
names, and the contraction of local DOFs with reference tables grouped by
table row, in both directions.

**Experimental:** the interface may still change.
"""
import numbers
from types import MappingProxyType
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.autograd import forward_ad

from .tables import (Geometry, geometry, jacobian, perms, positive_order, pull_derivative, pull_value,
                     push_derivative, push_value, select_cells)

__all__ = ["EvaluatorBase", "SpaceEvaluator"]


def _version_counter(tensor: torch.Tensor):
    """In-place modification counter of ``tensor`` (``None`` for inference tensors)."""
    try:
        return tensor._version
    except RuntimeError:
        return None


#: the probes of torch.func: whether a tensor is wrapped by a transform, whether any transform is active
_WRAPPED = getattr(getattr(torch._C, "_functorch", None), "is_functorch_wrapped_tensor", None)
_ACTIVE = getattr(torch._C, "_are_functorch_transforms_active", None)
#: every torch.func transform off for what runs inside: a context manager (torch 2.1 on), or a guard that holds
#: while the object lives (torch 2.0)
_DISABLE = getattr(torch._C, "_DisableFuncTorch", None)


def _outside_transforms(build):
    """``build()`` with every :mod:`torch.func` transform disabled: what it makes from plain tensors is plain, as
    if made before the transforms began. Only for plain inputs: a wrapped one would lose its derivatives."""
    guard = _DISABLE()
    if hasattr(guard, "__enter__"):
        with guard:
            return build()
    try:
        return build()
    finally:
        del guard


def _keepable(*tensors) -> bool:
    """Whether ``tensors`` may outlive the read that made them: none (``None`` skipped) is wrapped by a
    :mod:`torch.func` transform or a forward-mode dual tensor. Where torch cannot tell wrapped tensors, only
    while no transform is active; with neither probe, never. Inference mode and a transform hide the tangent of
    a dual tensor: while a dual level is open it is looked for with both off (under a transform that this torch
    cannot disable, nothing is kept)."""
    if _WRAPPED is None:
        if _ACTIVE is None or _ACTIVE():
            return False
    elif any(t is not None and _WRAPPED(t) for t in tensors):
        return False
    if getattr(forward_ad, "_current_level", 0) < 0:               # no dual level open: no tensor has a tangent
        return True
    if _ACTIVE is None or _ACTIVE():
        return _DISABLE is not None and _outside_transforms(lambda: _no_tangent(tensors))
    return _no_tangent(tensors)


def _no_tangent(tensors) -> bool:
    with torch.inference_mode(False):
        return not any(t is not None and forward_ad.unpack_dual(t).tangent is not None for t in tensors)


def _graph(tensor: torch.Tensor) -> Optional[bool]:
    """Whether ``tensor`` carries a graph (a ``grad_fn``); ``None`` where torch refuses to tell (such as a view
    made without grad of a base that requires grad, once the base or a view of it was changed in place). Never
    raises."""
    try:
        return tensor.grad_fn is not None
    except RuntimeError:
        return None


class _Memo:
    """Geometry of one points tensor at one version and one connectivity: the label holds the tensors themselves
    (compared with ``is``: neither is freed and its address reused meanwhile), never changes; ``values`` only grows.
    ``given``: begun for points with a graph given to :meth:`~EvaluatorBase.update_points` (or begun again for them
    after an in-place change)."""

    __slots__ = ("given", "index", "points", "values", "version")

    def __init__(self, points, version, index, given=False):
        self.points, self.version, self.index, self.values, self.given = points, version, index, {}, given


#: the memo of an evaluator that has nothing cached: it names no tensor and is never written
_UNBOUND = _Memo(None, None, None)

#: the geometry buffers of earlier versions, which kept the cache in the module state (left in their pickles)
_OLD_BUFFERS = frozenset(f"_geo_{name}" for name in ("Jt", "K", "det", "x", "JxW", "FxW", "normal", "orientation",
                                                      "minus_Jt", "minus_K", "minus_det", "plus_Jt", "plus_K",
                                                      "plus_det"))


def _drop_after_load(module, incompatible_keys):
    # A load can give the points held other data at a version seen before (assign=True, or a swap under
    # torch.__future__.set_swap_module_params_on_conversion(True)): the cache is dropped whatever it did.
    # torch runs this hook once the module is loaded, before it raises for any error the load collected;
    # an exception raised during the load skips it (EvaluatorBase._load_from_state_dict drops it first).
    module._drop_geometry()
    points = module._buffers.get("points")
    if points is not None and not points.is_contiguous():
        with torch.inference_mode(points.is_inference()):
            module._buffers["points"] = points.contiguous()


class EvaluatorBase(nn.Module):
    r"""Machinery shared by the evaluators of :mod:`tensormesh.space` (experimental).

    A subclass registers its index buffers on the device of ``mesh.points``,
    names in ``_GEOMETRY_INDEX`` the connectivity buffer whose identity labels
    its geometry (the ``elements`` a :class:`SpaceEvaluator` computes it from;
    the ``facets`` of a :class:`~tensormesh.space.TraceEvaluator`, which
    computes it from index buffers derived from them), keeps its reference
    tables in ``_canonical``, implements :meth:`_make_working` from them,
    plans its contractions with :meth:`_register_groups` and calls
    :meth:`update_points` at the end of its constructor.

    * ``points`` is the only floating-point buffer, and it is always a
      contiguous real tensor. Reference tables are float64 tables cached on
      the space; :meth:`_working` derives copies of them in the current dtype
      and on the current device, never buffers, and keeps one set until a cast
      or a move of the module (also one that changes nothing, such as
      ``.to("cpu")`` on the CPU) or a read in another dtype or on another
      device (also for points of another dtype given to a call). Under a
      :mod:`torch.func` transform that wraps what it computes they are built
      with the transforms disabled (they are constants of the transform) from
      plain reference tables, and kept; on a torch without that switch or
      without either probe (of wrapped tensors, of active transforms) they are
      built inside the read, as before, and kept only if they come out plain.
    * Geometry is cached outside the module state, in one memo labelled with
      the points tensor it was computed from (the tensor itself, compared with
      ``is``), its version counter and the connectivity buffer. A read serves
      the memo only for the tensors the module holds at that moment, and
      otherwise computes from them and releases a memo it cannot serve: points
      that an assignment or :func:`torch.func.functional_call` puts in the
      buffer get their own geometry, and no read changes the registered names.
      :meth:`update_points`, an assignment to ``points`` (or ``del``),
      :meth:`register_buffer`, loads, casts and moves release at once a memo
      of points no longer held (an assignment or a registration of the tensor
      held keeps its memo); a direct write to the module's buffer dict, which
      is how :func:`~torch.func.functional_call` swaps tensors, is by design
      noticed only at the next geometry read.
      No new geometry is kept while the points require grad with grad mode
      on (every call then builds its own graph, the rule of
      :class:`~tensormesh.Transformation`, #68), checked again once a result
      is computed, and no result that carries a graph; geometry kept before
      for the tensors held, without grad, stays for the reads without grad.
      Nothing is kept for points without a version counter (such as tensors
      created under :func:`torch.inference_mode`, whose in-place changes
      cannot be tracked), for :mod:`torch.func` and dual tensors (a tangent
      that inference mode or a transform hides is looked for with both off),
      or if the points change during the computation; under
      :func:`torch.inference_mode` the memo is read but not written. The
      memo is dropped by :meth:`update_points` with other points, by
      ``load_state_dict`` (also one that raises) and by every cast or move of
      the module (``.float()``, ``.double()``, ``.to(...)``, ``.cuda()``, …),
      which also drops the working tables: derived state is recomputed from
      the cast points, never converted. With the default ``assign=False`` a
      load copies into the points tensor held, which is ``mesh.points`` itself
      until ``update_points``, a cast or a move. Copies (``copy``,
      ``deepcopy``, pickling) and :class:`~torch.nn.DataParallel` replicas
      start without cached geometry. After a call that read geometry of other
      points without grad, the memo keeps those points, if they carry no
      graph, until the next geometry read or one of those replacements.
      Not noticed: changes no version counter records (``points.data``
      edits), in-place changes of returned geometry (a read may return the
      cached tensor itself). Calls and reads must be serialized: one that
      overlaps a call of another thread can see the buffers of that call.
    * For points that carry a graph (a ``grad_fn``) only :meth:`update_points`
      begins a memo, for the points the module holds after it (it holds them
      and their graph anyway; replacing them releases the memo at once), and
      a read after an in-place change of them begins it again; a read begins
      none for other such points, which would hold the points of a call and
      their graph after the call, nor for points whose graph torch refuses to
      read (a view made without grad of a base that requires grad, changed in
      place since). Such points held are therefore computed at every read
      after a direct assignment (``ev.points = q`` begins no memo; assigning
      the tensor held again keeps its memo), once their memo is released or
      dropped (by a call that read geometry of other points or of another
      connectivity tensor, a load, a cast or a move), and in copies and
      replicas, until they are given to :meth:`update_points`
      (``ev.update_points(ev.points)``). A memo that :meth:`update_points`
      begins inside a :func:`~torch.func.functional_call` keeps the points it
      was given after the call, until the next geometry read.
    * Under :func:`torch.inference_mode`, the tensors an evaluator keeps stay
      usable by autograd afterwards: index buffers are built outside inference
      mode, and a copy of the points (contiguous, moved or cast) keeps the
      kind of its source, ordinary for ordinary points, inference for
      inference points.
    """

    #: the connectivity buffer whose identity is part of the memo's label (for a trace its facets, from which
    #: the index buffers its geometry is computed from are derived)
    _GEOMETRY_INDEX: str = ""
    #: no memo until a read or update_points begins one, no working tables until a read builds them: class
    #: defaults (replaced, never changed in place) the constructor does not set, which pays for the hooks below
    _memo: _Memo = _UNBOUND
    _work: Mapping[Tuple[torch.dtype, torch.device], Dict[str, torch.Tensor]] = MappingProxyType({})

    def __init__(self, space, quadrature_order: int):
        super().__init__()
        if isinstance(quadrature_order, bool) or not isinstance(quadrature_order, numbers.Integral):
            raise ValueError(f"quadrature_order must be an integer >= 1, got {quadrature_order!r}")
        self.space = space
        self.quadrature_order = int(quadrature_order)
        self._n_points = space.mesh.n_points
        self._plans: Dict[str, Tuple[str, List[Tuple[int, int, int]], bool]] = {}
        self.register_load_state_dict_post_hook(_drop_after_load)

    # ------------------------------------------------------------------ #
    # points, casts and moves
    # ------------------------------------------------------------------ #
    def update_points(self, points: torch.Tensor) -> None:
        r"""New geometry, same topology.

        The cached geometry is dropped unless it is that of the tensors held
        (``points`` is the tensor already held, not modified in place since,
        and the connectivity is the one held); an in-place change of the held
        tensor is also noticed on the next read of the cache.
        ``points`` may require grad; it keeps its dtype, which becomes the
        working dtype, and is moved to the device of the evaluator (and made
        contiguous, which copies a non-contiguous tensor). Points that carry
        a graph (a ``grad_fn``) are cached for the reads without grad from
        here on, also after an in-place change of them, while the module
        holds them and until a call reads geometry of other points or of
        another connectivity tensor, or the module is loaded, cast or moved;
        other such points assigned directly (``ev.points = q``) or held by a
        copy or a replica are computed at every read. Call ``update_points``
        with the tensor held (``ev.update_points(ev.points)``) to cache them.

        Parameters
        ----------
        points : torch.Tensor
            ``[n_points, D]`` real coordinates of all mesh nodes.

        Raises
        ------
        TypeError
            If ``points`` is not a real floating-point tensor.
        ValueError
            If its shape is not ``[n_points, D]``.
        """
        if not isinstance(points, torch.Tensor):
            with torch.inference_mode(False):
                points = torch.as_tensor(points)
        if not points.is_floating_point():
            raise TypeError(f"points must be a real floating-point tensor, got {points.dtype}")
        expected = (self._n_points, self.space.dim)
        if tuple(points.shape) != expected:
            raise ValueError(f"points must have the shape {list(expected)}, got {list(points.shape)}")
        held = self._buffers.get("points")
        # A copy keeps the kind of its source: made from ordinary points it is an
        # ordinary tensor also under inference mode (autograd can use it later),
        # made from inference points it stays an inference tensor.
        with torch.inference_mode(points.is_inference()):
            if held is not None and points.device != held.device:
                points = points.to(held.device)
            points = points.contiguous()
        unchanged = points is held and self._current(self._memo)
        self.register_buffer("points", points)        # as every registration (a subclass that overrides it sees it)
        points = self._buffers["points"]              # what was installed (a registration hook may replace it)
        if not (unchanged and points is held):
            self._drop_geometry()
            if _graph(points):       # never raises; held, with their graph: a memo of theirs holds nothing more
                self._begin(points, given=True)

    def __setattr__(self, name: str, value) -> None:
        # An assignment to ``points`` releases at once a memo of points no longer held, which would hold them (and
        # their graph) until the next read. functional_call writes the buffer dict itself: its swaps keep it.
        nn.Module.__setattr__(self, name, value)
        if name == "points":
            self._release_displaced()

    def register_buffer(self, name: str, tensor: Optional[torch.Tensor], persistent: bool = True) -> None:
        # So does a registration of ``points``. With this override nn.Module.__setattr__ inspects its signature
        # at every assignment to a buffer (torch 2.5 on), which takes about 5 us more.
        nn.Module.register_buffer(self, name, tensor, persistent)
        if name == "points":
            self._release_displaced()

    def __delattr__(self, name: str) -> None:
        nn.Module.__delattr__(self, name)
        if name == "points":
            self._release_displaced()

    def _release_displaced(self) -> None:
        memo = self._memo
        if memo.points is not None and memo.points is not getattr(self, "points", None):
            self._memo = _UNBOUND

    @property
    def dtype(self) -> torch.dtype:
        """The working dtype, that of the points buffer."""
        return self.points.dtype

    @property
    def device(self) -> torch.device:
        """The device of the points buffer (and of every index buffer)."""
        return self.points.device

    def _drop_geometry(self) -> None:
        """Release the cached geometry: nothing cached so far is served again."""
        self._memo = _UNBOUND

    def _load_from_state_dict(self, *args, **kwargs):
        # The cache is dropped as the load of this module begins, and again once the load ends
        # (_drop_after_load): an exception raised during the load (by a hook or a child) skips the post
        # hooks. An override, not one more hook: nothing is added to the module state or its pickles.
        self._drop_geometry()
        super()._load_from_state_dict(*args, **kwargs)

    def _apply(self, fn, *args, **kwargs):
        # Derived state is dropped before every cast or move, also one that changes nothing (.to("cpu") on the CPU),
        # never converted: it is recomputed from the cast points on the next use. Other arguments (recurse, from
        # torch 2.1 on) go to Module._apply as they come.
        self._drop_geometry()
        self._work = {}

        def real_only(t):
            # geometry stays real when the module is cast to a complex dtype;
            # complex content enters through the DOF vectors. A converted tensor
            # keeps the kind of its source, as in update_points.
            with torch.inference_mode(t.is_inference()):
                out = fn(t)
                if out.is_complex():
                    out = out.real.clone(memory_format=torch.contiguous_format)
            return out

        module = super()._apply(real_only, *args, **kwargs)
        points = self._buffers.get("points")
        if points is not None and not points.is_contiguous():
            with torch.inference_mode(points.is_inference()):
                self._buffers["points"] = points.contiguous()
        return module

    def _replicate_for_data_parallel(self):
        # A replica shares no cache container: it starts cold (held points with a graph are computed at every
        # read of it, until replica.update_points(replica.points)).
        replica = super()._replicate_for_data_parallel()
        replica._memo, replica._work = _UNBOUND, {}
        return replica

    def __getstate__(self):
        # A copy (copy, deepcopy, pickling) starts without cached geometry and working tables: the
        # memo is never copied or saved (held points with a graph are computed at every read of the
        # copy, until copy.update_points(copy.points)). A shallow copy gets a buffer dict of its own, so
        # update_points on it does not reach the original. _points_version lets a version that
        # cached geometry in buffers read the pickle.
        state = super().__getstate__() if "__getstate__" in vars(nn.Module) else self.__dict__.copy()  # torch 2.0
        state["_buffers"] = type(state["_buffers"])(state["_buffers"])
        state["_work"] = {}
        state.pop("_memo", None)
        state["_points_version"] = None
        return state

    def __setstate__(self, state):
        super().__setstate__(state)
        self._memo = _UNBOUND
        # pickled by a version that cached geometry in buffers: drop what is left of it
        self.__dict__.pop("_points_version", None)
        for name in _OLD_BUFFERS.intersection(self._buffers):
            del self._buffers[name]
        self._non_persistent_buffers_set.difference_update(_OLD_BUFFERS)

    # ------------------------------------------------------------------ #
    # geometry cache and working tables
    # ------------------------------------------------------------------ #
    def _lookup(self):
        """``(points, memo)``: the points held now and the memo to read and fill for them (``None``: none may be).

        A geometry method computes from these ``points``, keeps its result in
        this ``memo`` and passes the pair to what it derives from: a read looks
        once, and a memo holds only what was computed from its tensor.
        """
        buffers = self._buffers
        points = buffers.get("points")
        if points is None:
            points = self.points                                      # assigned as an nn.Parameter
        memo = self._memo
        if (memo.points is points and memo.index is buffers.get(self._GEOMETRY_INDEX)
                and not (points.requires_grad and torch.is_grad_enabled())):
            try:
                if memo.version == points._version:
                    return points, memo                               # the warm read ends here
            except RuntimeError:     # the same tensor, now an inference tensor (a load in swap mode)
                pass
        return points, self._other(points)

    def _other(self, points: torch.Tensor):
        """A new memo for ``points``, or ``None`` if nothing may be kept. A memo that this read cannot serve is
        released either way; one of the tensors held now is left while the points require grad, for the reads
        without grad. A read begins no memo for points that carry a graph (a ``grad_fn``): it would hold them,
        and their graph, after the call that passed them; only :meth:`update_points` begins one, for the points
        it installs (assigned directly, they are computed at every read). That memo, read again after an in-place
        change of these very points (the same tensor and connectivity, which it holds), is begun again at their
        new version. Points whose graph torch refuses to read (:func:`_graph`) get no memo: computed at every read."""
        memo = self._memo
        graph = _graph(points)
        again = (graph and memo.given and memo.points is points
                 and memo.index is self._buffers.get(self._GEOMETRY_INDEX))
        if points.requires_grad and torch.is_grad_enabled():
            if not self._current(memo):
                if again:
                    self._begin(points, given=True)
                else:
                    self._memo = _UNBOUND
            return None
        if graph is not False:                        # a graph, or one torch refuses to read
            if again:
                return self._begin(points, given=True)
            self._memo = _UNBOUND
            return None
        return self._begin(points)

    def _begin(self, points: torch.Tensor, given: bool = False):
        """A new, empty memo for ``points``, now the evaluator's one memo; ``None``, and no memo, if nothing may be
        kept for them. ``given``: for points with a graph given to :meth:`update_points`, which the module holds,
        begun also under inference mode (where nothing is written in it)."""
        version, index = _version_counter(points), self._buffers.get(self._GEOMETRY_INDEX)
        if version is None or (torch.is_inference_mode_enabled() and not given) or not _keepable(points, index):
            self._memo = _UNBOUND
            return None
        memo = self._memo = _Memo(points, version, index, given)
        return memo

    def _current(self, memo: _Memo) -> bool:
        """Whether the label of ``memo`` names the tensors held now (the points unchanged since)."""
        points = self._buffers.get("points")
        if points is None:
            points = self.points
        return (memo.points is points and memo.index is self._buffers.get(self._GEOMETRY_INDEX)
                and memo.version == _version_counter(points))

    def _keep(self, memo, name: str, value) -> None:
        """Keep ``value`` (a tensor or a tuple of them, whole), computed from ``memo.points``, in ``memo``: not
        under inference mode (inference tensors), if the label no longer holds, while the points require grad
        with grad mode on (checked again: either may have changed since the lookup), or if a part carries a
        graph or is not keepable."""
        parts = value if isinstance(value, tuple) else (value,)
        if (memo is not None and not torch.is_inference_mode_enabled() and self._current(memo)
                and not (memo.points.requires_grad and torch.is_grad_enabled())
                and not any(t is not None and t.requires_grad for t in parts) and _keepable(*parts)):
            memo.values[name] = value

    def _cached_geometry(self) -> Tuple[str, ...]:
        """The names of the geometry cached for the tensors held now (for tests and debugging)."""
        return tuple(self._memo.values) if self._current(self._memo) else ()

    def _working(self) -> Dict[str, torch.Tensor]:
        """Working copies of the canonical tables in the current dtype and on the current device.

        They are constants of any transform. Under a :mod:`torch.func` transform they are built with the
        transforms disabled if every canonical table is plain (neither wrapped nor dual, and none requires
        grad), and so kept as outside it; tables that a transform wraps are used, not kept. One set is kept
        until a cast or a move (also one that changes nothing) or a read in another dtype or on another device.
        """
        key = (self.points.dtype, self.points.device)
        work = self._work.get(key)
        if work is None:
            with torch.inference_mode(False):        # normal tensors, usable by autograd later
                if _DISABLE is not None and _ACTIVE is not None and _ACTIVE() and self._plain_canonical():
                    work = _outside_transforms(lambda: self._make_working(*key))
                else:
                    work = self._make_working(*key)
            if _keepable(*work.values()):
                self._work = {key: work}
        return work

    def _plain_canonical(self) -> bool:
        """Whether every canonical table, the only tensors :meth:`_make_working` reads, is plain: none is
        wrapped by a transform or dual (as far as torch can tell), and none requires grad."""
        tables = tuple(self._canonical.values())
        return not any(t.requires_grad for t in tables) and _keepable(*tables)

    def _make_working(self, dtype: torch.dtype, device: torch.device) -> Dict[str, torch.Tensor]:
        raise NotImplementedError

    @staticmethod
    def _cast(table: torch.Tensor, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        """A copy of a canonical table in ``dtype`` on ``device``, never an alias of it."""
        return table.to(dtype=dtype, device=device, copy=True)

    # ------------------------------------------------------------------ #
    # DOF vectors, derivatives and the grouped contraction
    # ------------------------------------------------------------------ #
    def _check_u(self, u) -> torch.Tensor:
        """``u`` as a tensor ``[..., n_dofs]`` on the device of the evaluator."""
        u = torch.as_tensor(u)
        n_dofs = self.space.n_dofs
        if u.dim() == 0 or u.shape[-1] != n_dofs:
            raise ValueError(f"u must have the shape [..., n_dofs] = [..., {n_dofs}], got {list(u.shape)}")
        if u.device != self.points.device:
            u = u.to(self.points.device)
        return u

    def _check_derivative(self, name: str) -> None:
        if name != self.space.derivative:
            raise ValueError(
                f"the {getattr(self.space.family, 'name', self.space.family)!r} space has no {name!r}; "
                f"its derivative is {self.space.derivative!r}"
            )

    def _register_groups(self, prefix: str, codes: torch.Tensor, dofs_buffer: str, n_codes: int) -> None:
        r"""Plan the contraction of the local DOFs of ``N`` items with per-code tables.

        Item ``n`` (a cell, or a cell on one side of a facet) contracts its
        local DOFs, row ``n`` of the buffer ``dofs_buffer`` (``[N, nb]``), with
        table row ``codes[n]``. The items are grouped by code once: the DOFs
        reordered by code, the sorting permutation (``order``, which
        :meth:`load` reads) and its inverse become buffers, the group
        boundaries a Python list.

        Parameters
        ----------
        prefix : str
            Name of the plan, used by :meth:`_contract_groups`.
        codes : torch.Tensor
            ``[N]`` long, the table row of each item, in ``0 .. n_codes - 1``.
        dofs_buffer : str
            Name of a registered ``[N, nb]`` long buffer.
        n_codes : int
            Number of table rows.
        """
        dofs = self._buffers[dofs_buffer]
        codes = codes.detach().cpu().long()
        n_item = codes.shape[0]
        order = torch.argsort(codes, stable=True)
        groups, start = [], 0
        for code, count in enumerate(torch.bincount(codes, minlength=n_codes).tolist()):
            if count:
                groups.append((code, start, start + count))
                start += count
        reorder = not torch.equal(order, torch.arange(n_item))
        name = dofs_buffer
        if reorder:
            name = f"_{prefix}_sorted_dofs"
            inverse = torch.empty_like(order)
            inverse[order] = torch.arange(n_item)
            self.register_buffer(name, dofs[order.to(dofs.device)], persistent=False)
            self.register_buffer(f"_{prefix}_inverse", inverse.to(dofs.device), persistent=False)
            self.register_buffer(f"_{prefix}_order", order.to(dofs.device), persistent=False)
        self._plans[prefix] = (name, groups, reorder)

    def _contract_groups(self, u: torch.Tensor, prefix: str, table: torch.Tensor) -> torch.Tensor:
        r"""``[..., N, S]``: the local DOFs of every item contracted with its table row.

        ``u`` is ``[..., n_dofs]`` (checked), ``table`` ``[n_codes, nb, S]``
        (a working table). Real tables are promoted to the dtype of complex
        ``u``. The result is differentiable in ``u`` also when ``N = 0``.
        """
        name, groups, reorder = self._plans[prefix]
        dtype = torch.promote_types(u.dtype, table.dtype)
        if table.dtype != dtype:
            table = table.to(dtype)
        local = u[..., self._buffers[name]]                          # [..., N, nb], grouped by code
        if local.dtype != dtype:                     # promoted after the gather: proportional to N
            local = local.to(dtype)
        if len(groups) <= 1:
            r = torch.matmul(local, table[groups[0][0] if groups else 0])
        else:
            axis = local.dim() - 2
            parts = [torch.matmul(local[..., start:stop, :], table[code]) for code, start, stop in groups]
            del local
            r = torch.cat(parts, dim=axis)
            del parts                                                # free the pieces before the reordering copy
            if reorder:
                r = r.index_select(axis, self._buffers[f"_{prefix}_inverse"])
        return r

    # ------------------------------------------------------------------ #
    # the transpose: values and derivatives at points -> DOF vector
    # ------------------------------------------------------------------ #
    def _load_arguments(self, value, derivative, n_item: int, n_point: int):
        r"""The checked arguments of :meth:`load`, on the evaluator's device in the result dtype.

        Returns ``(value, derivative, lead, dtype)``: the two tensors (``None``
        if not given), their common leading shape and the promotion of the
        evaluator's precision with their dtypes.

        Raises
        ------
        TypeError
            For an argument that is not a tensor, or a boolean or integer one.
        ValueError
            If neither is given, for a wrong trailing shape, and if the
            leading shapes of the two differ.
        """
        space = self.space
        given: Dict[str, Tuple[torch.Tensor, Tuple[int, ...]]] = {}
        for name, arg, shape in (("value", value, space.value_shape),
                                 ("derivative", derivative, space.derivative_shape)):
            if arg is None:
                continue
            if not isinstance(arg, torch.Tensor):
                raise TypeError(f"load: {name} must be a tensor (or None), got {type(arg).__name__}")
            if not (arg.is_floating_point() or arg.is_complex()):
                raise TypeError(f"load: {name} must be a real or complex floating-point tensor, got {arg.dtype}")
            trailing = (n_item, n_point) + tuple(shape)
            k = len(trailing)
            if arg.dim() < k or tuple(arg.shape[arg.dim() - k:]) != trailing:
                what = space.derivative if name == "derivative" else "value"
                raise ValueError(f"load: {name} must have the shape [..., {', '.join(map(str, trailing))}] "
                                 f"(the shape the {what} of this evaluator returns), got {list(arg.shape)}")
            given[name] = (arg, tuple(arg.shape[:arg.dim() - k]))
        if not given:
            raise ValueError("load needs value=, derivative= or both")
        leads = [lead for _, lead in given.values()]
        if leads[0] != leads[-1]:
            raise ValueError(f"load: the leading dimensions of value {list(leads[0])} and of derivative "
                             f"{list(leads[-1])} differ")
        dtype = self.points.dtype
        for arg, _ in given.values():
            dtype = torch.promote_types(dtype, arg.dtype)
        device = self.points.device
        out = [given[name][0].to(device=device, dtype=dtype) if name in given else None
               for name in ("value", "derivative")]
        return out[0], out[1], leads[0], dtype

    def _load_groups(self, parts: Sequence[Tuple[torch.Tensor, torch.Tensor]], prefix: str,
                     lead: Tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        r"""``[*lead, n_dofs]``: the transpose of :meth:`_contract_groups`, summed over ``parts``.

        Every part is ``(w, table)``, ``w`` ``[*lead, N, S]`` pulled back to
        the reference frame, in the order of the items, and ``table``
        ``[n_codes, nb, S]`` (a working table). Item ``n`` contributes ``w[...,
        n, :] @ table[codes[n]].T`` to its local DOFs, the items grouped by code
        as in the contraction (reordered with the plan's ``order``), and the
        local contributions are scattered out of place with
        :meth:`torch.Tensor.index_add`, so DOFs shared by items (and items
        listed twice) receive every contribution. No ``[N, Q, nb, ...]`` table
        is formed. Without items the result is zero and still depends on the
        ``w`` (an empty scatter).
        """
        name, groups, reorder = self._plans[prefix]
        rows = self._buffers[name]                                       # [N, nb], grouped by code
        n_item, nb = rows.shape
        if reorder:
            order = self._buffers[f"_{prefix}_order"]
            parts = [(w.index_select(w.dim() - 2, order), table) for w, table in parts]
        parts = [(w, table if table.dtype == dtype else table.to(dtype)) for w, table in parts]

        def block(code: int, start: Optional[int], stop: Optional[int]) -> torch.Tensor:
            out = None
            for w, table in parts:
                piece = w if start is None else w[..., start:stop, :]
                term = torch.matmul(piece, table[code].transpose(-1, -2))     # [*lead, n, nb]
                out = term if out is None else out + term
            return out

        if len(groups) <= 1:
            local = block(groups[0][0] if groups else 0, None, None)
        else:
            local = torch.cat([block(code, start, stop) for code, start, stop in groups], dim=len(lead))
        del parts
        out = torch.zeros(tuple(lead) + (self.space.n_dofs,), dtype=dtype, device=rows.device)
        return out.index_add(len(lead), rows.reshape(n_item * nb),
                             local.reshape(tuple(lead) + (n_item * nb,)))


class SpaceEvaluator(EvaluatorBase):
    r"""Values and derivatives of a function space at the cell quadrature points (experimental).

    Built by :meth:`FunctionSpace.evaluator`. An :class:`torch.nn.Module` that
    holds its own copies of the index arrays it needs and a ``points`` buffer
    (initialised from ``mesh.points``), and derives the geometry from the
    points the way :class:`~tensormesh.Transformation` does. It defines no
    ``forward``.

    The reference tables are not buffers: they are float64 tables cached on
    the :class:`FunctionSpace`, from which the evaluator derives working
    copies in the dtype and on the device of its points, so no dtype cast of
    the module can degrade them. Like :class:`~tensormesh.Transformation`,
    ``.float()`` truncates the points buffer: after returning to float64,
    pass the full-precision points again with :meth:`update_points`. Any cast
    or move drops the cached geometry, which is recomputed from the cast
    points. The replicas of :class:`torch.nn.DataParallel` start without
    cached geometry and rebuild it, with the working tables, in every
    forward. In one measurement on two GPUs their forward outputs equalled
    those of one GPU exactly, the gradients of the points differed from them
    by up to 1.42e-14, and the rebuild cost about 3 ms more per forward
    (6.69–7.09 ms, against 3.65–4.27 ms before #150). Casting the module to
    a complex dtype leaves the geometry real; complex DOF vectors need no
    cast.

    Parameters
    ----------
    space : FunctionSpace
    quadrature_order : int, optional
        Exactness degree of the cell rule ``Element.get_quadrature``, the rule
        :class:`~tensormesh.Transformation` uses. Default: ``max(2, 2 k)`` for
        a space of degree ``k``, or the lowest higher order whose rule has
        only positive weights where that rule has a negative one (``k = 2`` on
        tetrahedra: 5); exact for products of two functions of the space on
        straight cells.

    Attributes
    ----------
    space : FunctionSpace
    quadrature_order : int
    x : torch.Tensor
        ``[E, Q, D]`` physical quadrature points.
    JxW : torch.Tensor
        ``[E, Q]`` quadrature weights times ``|det J|``.

    Notes
    -----
    ``value`` and the derivative contract the local DOFs with the reference
    tables first (cells grouped by ``cell_perm`` for sorted-frame families)
    and map the ``[..., E, Q, D]`` result, so ``[E, Q, nb, D]`` is never
    formed; :meth:`load`, their transpose, pulls data back and contracts it
    the same way; :meth:`basis` materialises mapped tables for chosen cells.
    Everything is differentiable with respect to the DOF vector and to the
    points. Geometry is cached under the rules of ``EvaluatorBase``; on
    meshes of order 1 the Jacobian is computed once per cell. ``vmap`` over a
    batch of point sets is not supported (singular cells are detected with a
    data-dependent check); batch geometries as disjoint unions.

    Examples
    --------
    .. code-block:: python

        ev = V.evaluator(quadrature_order=2)
        energy = (ev.value(u) ** 2).sum(-1).mul(ev.JxW).sum()     # u: [n_dofs] or [B, n_dofs]
    """

    _GEOMETRY_INDEX = "elements"

    def __init__(self, space, quadrature_order: Optional[int] = None):
        if quadrature_order is None:
            quadrature_order = positive_order(space.cell, max(2, 2 * space.degree))
        super().__init__(space, quadrature_order)
        self._canonical = space._cell_tables(self.quadrature_order)     # ValueError for orders < 1
        mesh = space.mesh
        device = mesh.points.device
        self._affine = space.mesh_order == 1
        n_cell = space.cell_dofs.shape[0]
        with torch.inference_mode(False):            # index buffers that autograd can use later
            self.register_buffer("elements", mesh.elements().detach().to(device=device, dtype=torch.long).clone(),
                                 persistent=False)
            self.register_buffer("cell_dofs", space.cell_dofs.to(device=device).clone(), persistent=False)
            if space.frame == "sorted":
                self.register_buffer("cell_perm", space._cell_perm.to(device=device).clone(), persistent=False)
                codes, n_codes = space._cell_perm, len(perms(space.dim))
            else:
                codes, n_codes = torch.zeros(n_cell, dtype=torch.long), 1
            self._register_groups("cells", codes, "cell_dofs", n_codes)
        self.update_points(mesh.points)

    @property
    def n_quadrature(self) -> int:
        """Number of quadrature points per cell."""
        return self._canonical["w"].shape[0]

    def _make_working(self, dtype, device) -> Dict[str, torch.Tensor]:
        canonical = self._canonical
        work = {"w": self._cast(canonical["w"], dtype, device),
                "N": self._cast(canonical["N"], dtype, device),
                "dN": self._cast(canonical["dN"][:1] if self._affine else canonical["dN"], dtype, device)}
        for name in ("value", "deriv"):
            table = self._cast(canonical[name], dtype, device)               # [G, Q, nb, *shape]
            n_group, _, nb = table.shape[:3]
            work[name] = table
            work[name + "_mm"] = table.movedim(2, 1).reshape(n_group, nb, -1).contiguous()
        return work

    # ------------------------------------------------------------------ #
    # geometry
    # ------------------------------------------------------------------ #
    def _geometry(self, cells=None, looked=None) -> Geometry:
        """Jacobians at the quadrature points (one point per cell on affine meshes).

        For a subset of ``cells`` the cache is read if present but never
        written: chunked evaluation does not compute the whole mesh.
        ``looked`` is the ``(points, memo)`` of a read that looked up already.
        """
        points, memo = self._lookup() if looked is None else looked
        geo = memo.values.get("map") if memo is not None else None
        if geo is not None:
            return geo if cells is None else geo.select(cells)
        elements = self.elements if cells is None else self.elements[cells]
        geo = geometry(jacobian(points[elements], self._working()["dN"]))
        if cells is None:
            self._keep(memo, "map", geo)                              # Jt, K and det together
        return geo

    @property
    def x(self) -> torch.Tensor:
        """``[E, Q, D]`` physical quadrature points ``F_K(ξ_q)``."""
        points, memo = self._lookup()
        x = memo.values.get("x") if memo is not None else None
        if x is None:
            x = torch.einsum("qb,ebd->eqd", self._working()["N"], points[self.elements])
            self._keep(memo, "x", x)
        return x

    @property
    def JxW(self) -> torch.Tensor:
        """``[E, Q]`` quadrature weights times ``|det J|``, as :attr:`Transformation.JxW`."""
        looked = self._lookup()
        memo = looked[1]
        jxw = memo.values.get("JxW") if memo is not None else None
        if jxw is None:                                               # [E, Q] (det is [E, 1] if affine)
            jxw = self._working()["w"] * self._geometry(looked=looked).det.abs()
            self._keep(memo, "JxW", jxw)
        return jxw

    # ------------------------------------------------------------------ #
    # evaluation
    # ------------------------------------------------------------------ #
    def _contract(self, u, key: str) -> torch.Tensor:
        """``[..., E, Q, *shape]``: local DOFs contracted with the reference table ``key``."""
        tables = self._working()
        r = self._contract_groups(self._check_u(u), "cells", tables[key + "_mm"])
        table = tables[key]
        return r.reshape(r.shape[:-1] + (table.shape[1],) + tuple(table.shape[3:]))

    def value(self, u) -> torch.Tensor:
        r"""Values at the quadrature points.

        Parameters
        ----------
        u : torch.Tensor
            ``[..., n_dofs]``, real or complex; leading dimensions are free.
            On another device it is moved to the evaluator's; its dtype is
            promoted with the evaluator's.

        Returns
        -------
        torch.Tensor
            ``[..., E, Q, *value_shape]``.
        """
        r = self._contract(u, "value")
        if self.space.mapping == "identity":
            return r
        return push_value(self.space.mapping, r, self._geometry())

    def _derivative(self, u, name: str) -> torch.Tensor:
        self._check_derivative(name)
        r = self._contract(u, "deriv")
        return push_derivative(name, r, self._geometry(), self.space.dim, self.space._grad_extra)

    def grad(self, u) -> torch.Tensor:
        """Gradients ``[..., E, Q, *value_shape, D]`` (identity-mapped spaces only, else ``ValueError``)."""
        return self._derivative(u, "grad")

    def curl(self, u) -> torch.Tensor:
        """Curls ``[..., E, Q, 3]`` in 3-D, ``[..., E, Q]`` (``∂_x u_y - ∂_y u_x``) in 2-D (covariant spaces only)."""
        return self._derivative(u, "curl")

    def div(self, u) -> torch.Tensor:
        """Divergences ``[..., E, Q]`` (contravariant spaces only, else ``ValueError``)."""
        return self._derivative(u, "div")

    def load(self, *, value: Optional[torch.Tensor] = None,
             derivative: Optional[torch.Tensor] = None) -> torch.Tensor:
        r"""The transpose of evaluation: data at the quadrature points tested with every basis function.

        ``r[..., i] = Σ_e Σ_q (value[..., e, q] · φ_i(x_eq) + derivative[...,
        e, q] · Dφ_i(x_eq))``, the dot summing over all components, with the
        mapped basis functions ``φ_i`` of the space and their derivative
        ``Dφ_i`` (gradient, curl or divergence). No quadrature weight is
        applied (multiply the data by :attr:`JxW`) and nothing is conjugated,
        so for every ``u`` and ``w``, ``(ev.load(value=w) * u).sum() == (w *
        ev.value(u)).sum()`` and likewise for the derivative, to round-off.

        **Experimental.**

        Parameters
        ----------
        value : torch.Tensor, optional
            ``[..., E, Q, *value_shape]``, the shape :meth:`value` returns;
            real or complex.
        derivative : torch.Tensor, optional
            ``[..., E, Q, *derivative_shape]``, the shape of the space's
            derivative (:meth:`grad`, :meth:`curl` or :meth:`div`); real or
            complex.

        Returns
        -------
        torch.Tensor
            ``[..., n_dofs]`` on the evaluator's device, in the promotion of
            its precision with the dtypes of the arguments given. Without
            cells it is zero and still depends on the arguments.

        Raises
        ------
        TypeError
            For an argument that is not a tensor, or a boolean or integer
            tensor.
        ValueError
            If neither argument is given, for a wrong trailing shape, and when
            the leading dimensions of the two arguments differ.

        Notes
        -----
        The arguments are moved to the evaluator's device, pulled back with
        the transposes of the maps of :meth:`value` and of the derivative
        (``J^{-1}``, ``J^T / det J``, ``1 / det J`` with the signed
        determinant, so cells of either orientation are handled), contracted
        with the reference tables, cells grouped as in :meth:`value`, and
        scattered out of place (:meth:`torch.Tensor.index_add`). No ``[E, Q,
        nb, ...]`` table is formed. The result is differentiable, also twice,
        in the arguments and in the points.

        Examples
        --------
        .. code-block:: python

            ev = V.evaluator(quadrature_order=4)
            b = ev.load(value=f(ev.x) * ev.JxW)                    # ∫ f φ_i
            r = ev.load(derivative=F * ev.JxW[..., None])          # ∫ F · ∇φ_i, F [E, Q, D]
        """
        n_cell = self.cell_dofs.shape[0]
        value, derivative, lead, dtype = self._load_arguments(value, derivative, n_cell, self.n_quadrature)
        space, tables = self.space, self._working()
        lead = tuple(lead)
        geo, parts = None, []
        if value is not None:
            if space.mapping != "identity":
                geo = self._geometry()
                value = pull_value(space.mapping, value, geo)
            table = tables["value_mm"]
            parts.append((value.reshape(lead + (n_cell, table.shape[-1])), table))
        if derivative is not None:
            if geo is None:
                geo = self._geometry()
            derivative = pull_derivative(space.derivative, derivative, geo, space.dim, space._grad_extra)
            table = tables["deriv_mm"]
            parts.append((derivative.reshape(lead + (n_cell, table.shape[-1])), table))
        return self._load_groups(parts, "cells", lead, dtype)

    def basis(self, index=None, derivative: bool = True) -> Dict[str, torch.Tensor]:
        r"""Mapped basis functions of selected cells at the quadrature points.

        Parameters
        ----------
        index : None, slice or torch.Tensor, optional
            The cells: all (default), a slice, or a long tensor of cell
            indices. This is how an assembler chunks.
        derivative : bool, optional
            Also the derivative table (default). With ``False`` it is neither
            computed nor returned (and an identity-mapped space needs no
            geometry at all).

        Returns
        -------
        dict
            ``{"value": [E', Q, nb, *value_shape], derivative: [E', Q, nb,
            *derivative_shape]}``; contracting with ``u[cell_dofs[index]]``
            over the basis axis gives :meth:`value` and the derivative.

        Raises
        ------
        IndexError
            For cell indices out of range, negative ones included.
        TypeError
            For a boolean or floating index.
        """
        space = self.space
        cells = select_cells(index, self.cell_dofs.shape[0], self.cell_dofs.device)
        tables = self._working()
        pick = self.cell_perm[cells] if space.frame == "sorted" else torch.zeros_like(cells)
        if not derivative and space.mapping == "identity":
            return {"value": tables["value"][pick]}
        geo = self._geometry() if index is None else self._geometry(cells)   # only all cells fill the cache
        out = {"value": push_value(space.mapping, tables["value"][pick], geo, extra=1)}
        if derivative:
            out[space.derivative] = push_derivative(space.derivative, tables["deriv"][pick], geo, space.dim,
                                                    extra=1 + space._grad_extra)
        return out

    def extra_repr(self) -> str:
        space = self.space
        return (f"{getattr(space.family, 'name', space.family)!r}, degree={space.degree}, "
                f"quadrature_order={self.quadrature_order}, n_cell={self.cell_dofs.shape[0]}, "
                f"n_quadrature={self.n_quadrature}")
