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
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .tables import (Geometry, geometry, jacobian, perms, positive_order, pull_derivative, pull_value,
                     push_derivative, push_value, select_cells)

__all__ = ["EvaluatorBase", "SpaceEvaluator"]


def _version_counter(tensor: torch.Tensor):
    """In-place modification counter of ``tensor`` (``None`` for inference tensors)."""
    try:
        return tensor._version
    except RuntimeError:
        return None


def _drop_after_load(module, incompatible_keys):
    # A load can give the points tensor held other data at a version counter seen before: under
    # torch.__future__.set_swap_module_params_on_conversion(True) it swaps the loaded data into that
    # tensor (torch.utils.swap_tensors), with the version counter of the loaded tensor if assign=True.
    # Every geometry tensor cached before is forgotten, wherever it is held, whatever the load did.
    module._drop_geometry()
    points = module._buffers.get("points")
    if points is not None and not points.is_contiguous():
        with torch.inference_mode(points.is_inference()):
            module._buffers["points"] = points.contiguous()


class EvaluatorBase(nn.Module):
    r"""Machinery shared by the evaluators of :mod:`tensormesh.space` (experimental).

    A subclass registers its index buffers on the device of ``mesh.points``,
    lists its cached geometry buffers in ``_GEOMETRY_BUFFERS``, implements
    :meth:`_make_working`, plans its contractions with
    :meth:`_register_groups` and calls :meth:`update_points` at the end of
    its constructor.

    * ``points`` is the only floating-point buffer besides cached geometry,
      and it is always a contiguous real tensor. Reference tables are float64
      tables cached on the space; :meth:`_working` derives copies of them in
      the current dtype and on the current device, never buffers.
    * Geometry is cached in the non-persistent buffers named in
      ``_GEOMETRY_BUFFERS`` (registered at construction, ``None`` while
      empty) with :meth:`_store`, and served through :meth:`_is_cached`.
      A filled buffer has at most one record: the tensor stored there, the
      points tensor it was computed from (``points``, a buffer or a
      parameter) and that tensor's version counter. A buffer is served only
      if it holds the tensor of its record and the evaluator holds that
      points tensor, not modified in place since; a read checks every buffer
      it uses. So whatever :func:`torch.func.functional_call` swaps in and
      puts back (the points, the geometry or both, all or some of it), a
      buffer that holds any other tensor is not served, and the geometry is
      computed again.
    * A read that does not find all it needs, every read made without the
      cache (below) and :meth:`update_points` given the points held,
      unchanged, drop the record of every buffer not of the current points
      and leave a detached alias of its tensor in it (the same data, no
      autograd graph), which is never served. No read and no call takes a
      filled buffer out of ``named_buffers()``, so the dictionary a call
      was given, into which ``functional_call`` writes what the buffers
      hold at its end, can be given again with ``strict=True``. The buffers
      are emptied, and every record dropped, only by :meth:`update_points`
      when it drops the cache (other points, or the points held changed in
      place since), by a load and by every cast or move, as in earlier
      versions, which also emptied them at the first read after an in-place
      change of the points.
    * Besides its points and what its buffers hold, an evaluator keeps alive
      what its records name and its buffers do not: at most one geometry
      tensor per buffer and one other points tensor, with its autograd
      graph (the points held when the last record was made), such as the
      tensors a call computed and the points it was given. Reads served from
      the cache keep them; they are released when the evaluator next
      computes geometry (a read that does not find all it needs, or one made
      without the cache), at :meth:`update_points`, at a load and at a cast
      or move. A call given a copy of ``x`` with the points held, for
      example, leaves the ``x`` it computed alive through any number of
      reads of ``JxW``, until the next read of ``x``. A buffer that is not
      served keeps what it holds (an alias, or the geometry a call put back)
      until its quantity is stored again or the buffers are emptied. The
      evaluator takes no weak reference to the points.
    * A call with other points that reads geometry computes it inside the
      call, and the first read after it computes it again: once inside and
      once after each call, for calls alternating with ordinary reads. A call
      given the dictionary the previous call wrote back into, or the points
      alone, finds the geometry that call computed for the same points
      tensor: three such calls in a row build 1, 0 and 0 times inside, then
      once at the first read after them. Given all named buffers collected
      afresh, each call builds it again.
    * Nothing is cached while the points require grad with grad mode on
      (every call then builds its own graph, the rule of
      :class:`~tensormesh.Transformation`, #68), nor for points whose
      in-place modifications cannot be tracked (inference tensors); under
      :func:`torch.inference_mode` the cache is read but not written. Cached
      geometry is not served after :meth:`update_points` with other points
      or an in-place modification of the points, and every cast or move of
      the module (``.float()``, ``.double()``, ``.to(...)``, ``.cuda()``, …)
      empties the cache and drops the working tables: derived state is
      recomputed from the cast points, never converted. ``load_state_dict``
      empties the cache and drops every record, whatever it loaded: under
      ``torch.__future__.set_swap_module_params_on_conversion(True)`` it
      swaps the loaded data into the points tensor held; with the default
      ``assign=False`` it copies into that tensor, which is ``mesh.points``
      itself until ``update_points``, a cast or a move. Copies made by
      ``deepcopy`` or pickling start without cached geometry.
    * A read of geometry (``x``, ``JxW``, and on traces ``FxW``, ``normal``
      and ``orientation``) may return the cached tensor itself: treat what it
      returns as read-only, since an in-place change of it (``JxW.zero_()``)
      changes what later reads return. Of the changes of the points, the
      cache notices those that advance the version counter of the tensor
      held (in-place operations on it), :meth:`update_points` with another
      tensor, and any other new tensor in the ``points`` buffer. A change
      made through ``.data`` (``points.data = ...``,
      ``points.data.add_(...)``) advances no version counter and is not
      noticed: the geometry of the old coordinates stays cached.
    * :func:`torch.func.functional_call` changes the module it is given for
      the duration of the call, so a call that swaps the points of an
      evaluator (or of a module holding it) must not overlap with any other
      use of that evaluator from another thread: serialise them. A read in
      one thread while another thread has swapped the points in can store
      geometry of the old points under the new ones, which later calls with
      those points then serve.
    * Under :func:`torch.inference_mode`, the tensors an evaluator keeps stay
      usable by autograd afterwards: index buffers are built outside inference
      mode, and a copy of the points (contiguous, moved or cast) keeps the
      kind of its source, ordinary for ordinary points, inference for
      inference points.
    """

    _GEOMETRY_BUFFERS: Tuple[str, ...] = ()

    def __init__(self, space, quadrature_order: int):
        super().__init__()
        if isinstance(quadrature_order, bool) or not isinstance(quadrature_order, numbers.Integral):
            raise ValueError(f"quadrature_order must be an integer >= 1, got {quadrature_order!r}")
        self.space = space
        self.quadrature_order = int(quadrature_order)
        self._n_points = space.mesh.n_points
        self._work: Dict[Tuple[torch.dtype, torch.device], Dict[str, torch.Tensor]] = {}
        self._plans: Dict[str, Tuple[str, List[Tuple[int, int, int]], bool]] = {}
        # The record of each geometry buffer the evaluator filled: name -> (the tensor stored there, the
        # points tensor it was computed from, that tensor's version counter, never None: nothing is
        # stored for points without one). One per buffer at most, dropped whenever the evaluator stops
        # serving the buffer, however long the geometry tensor itself lives elsewhere (see _drop_stale).
        self._records: Dict[str, Tuple[torch.Tensor, torch.Tensor, int]] = {}
        self.register_load_state_dict_post_hook(_drop_after_load)

    # ------------------------------------------------------------------ #
    # points, casts and moves
    # ------------------------------------------------------------------ #
    def update_points(self, points: torch.Tensor) -> None:
        r"""New geometry, same topology.

        The cached geometry is dropped unless ``points`` is the tensor already
        held and has not been modified in place since; an in-place change of
        the held tensor is also noticed on the next read of the cache. Only
        changes that advance its version counter count: one made through
        ``points.data`` is noticed by neither.
        ``points`` may require grad; it keeps its dtype, which becomes the
        working dtype, and is moved to the device of the evaluator (and made
        contiguous, which copies a non-contiguous tensor).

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
        version = _version_counter(points)
        # The points held, of which no record was made at another version (no in-place change since):
        # every geometry buffer keeps a tensor, and the records of the buffers not of them go
        # (_drop_stale). Other points, or the points held changed in place, empty every geometry buffer
        # and drop every record.
        unchanged = (points is held and version is not None
                     and all(record[1] is not points or record[2] == version for record in self._records.values()))
        self.register_buffer("points", points)
        self._register_geometry()
        if unchanged:
            self._drop_stale()
        else:
            self._drop_geometry()

    @property
    def dtype(self) -> torch.dtype:
        """The working dtype, that of the points buffer."""
        return self.points.dtype

    @property
    def device(self) -> torch.device:
        """The device of the points buffer (and of every index buffer)."""
        return self.points.device

    def _register_geometry(self) -> None:
        # Every geometry buffer stays registered, empty (None) while nothing is cached: the buffers
        # torch.func.functional_call swapped are put back by assignment, which makes a name that is
        # no longer among the buffers an ordinary attribute.
        for name in self._GEOMETRY_BUFFERS:
            if name not in self._buffers:
                self.register_buffer(name, None, persistent=False)

    def _drop_geometry(self) -> None:
        """Empty every geometry buffer and drop every record: nothing cached so far is served again."""
        for name in self._GEOMETRY_BUFFERS:
            if self._buffers.get(name) is not None:
                self._buffers[name] = None
        self._records = {}

    def _apply(self, fn, recurse: bool = True):
        # Derived state is dropped before the cast or move, never converted: it
        # is recomputed from the cast points on the next use. A cast of points
        # that are a parameter can keep the tensor and change its data
        # (swap_module_params_on_conversion): nothing cached before is served.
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

        module = super()._apply(real_only, recurse=recurse)
        points = self._buffers.get("points")
        if points is not None and not points.is_contiguous():
            with torch.inference_mode(points.is_inference()):
                self._buffers["points"] = points.contiguous()
        return module

    def __getstate__(self):
        # A copy (deepcopy, pickling) starts without cached geometry, records and working tables: its
        # points are a new tensor.
        state = super().__getstate__()
        buffers = state["_buffers"]
        state["_buffers"] = type(buffers)((name, None if name in self._GEOMETRY_BUFFERS else value)
                                          for name, value in buffers.items())
        state["_work"] = {}
        state["_records"] = {}
        return state

    def __setstate__(self, state):
        super().__setstate__(state)
        self._records = {}                     # also for an evaluator pickled by an earlier version
        self._register_geometry()              # an evaluator pickled by an earlier version has no empty buffers

    # ------------------------------------------------------------------ #
    # geometry cache and working tables
    # ------------------------------------------------------------------ #
    def _caching(self) -> bool:
        """Whether cached geometry may be served (and, outside inference mode, stored).

        Not while the points require grad with grad mode on, and not for points
        without a version counter (inference tensors), whose in-place changes
        cannot be detected.
        """
        if torch.is_grad_enabled() and self.points.requires_grad:
            return False
        return _version_counter(self.points) is not None

    def _owned(self, name: str, points: torch.Tensor, version) -> bool:
        """Whether the geometry buffer ``name`` holds the tensor of its record, computed from ``points`` at
        ``version``."""
        record = self._records.get(name)
        return (record is not None and record[0] is self._buffers.get(name) and record[1] is points
                and record[2] == version)

    def _drop_stale(self) -> None:
        """Drop the record of every geometry buffer that does not hold geometry of the current points (see
        :meth:`_owned`), and leave in that buffer, if it holds a tensor, a detached alias of it.

        The alias (same data, no autograd graph) is never served, as it is the tensor of no record, and
        keeps the name among the named buffers: ``torch.func.functional_call`` writes what the buffers
        hold at the end of a call back into the dictionary it was given, which ``strict=True`` checks
        against the named buffers when it is given again. Every record that survives names the current
        points tensor and version, and :meth:`_store` only adds records of them: all records of an
        evaluator name one points tensor.
        """
        points = self.points
        version = _version_counter(points)
        buffers, records = self._buffers, self._records
        for name in self._GEOMETRY_BUFFERS:
            if not self._owned(name, points, version):
                held = buffers.get(name)
                if held is not None:
                    buffers[name] = held.detach()
                records.pop(name, None)

    def _is_cached(self, *names: str) -> bool:
        """Whether the geometry buffers ``names`` all hold geometry of the current points (see :meth:`_owned`).

        If not, and whenever nothing may be served (:meth:`_caching`), every
        geometry buffer holding anything else loses its record and keeps a
        detached alias of what it holds (:meth:`_drop_stale`): geometry of
        other points, of the points before an in-place change, or a tensor
        put there by ``torch.func.functional_call``.
        """
        points = self.points
        version = _version_counter(points)
        if version is not None and not (points.requires_grad and torch.is_grad_enabled()):  # _caching()
            records, buffers = self._records, self._buffers
            for name in names:
                record = records.get(name)
                if (record is None or record[0] is not buffers.get(name) or record[1] is not points
                        or record[2] != version):
                    break
            else:
                return True
        self._drop_stale()
        return False

    def _store(self, name: str, value: torch.Tensor) -> None:
        """Cache ``value``, computed from the current points, in the geometry buffer ``name``, with its record.

        Nothing is stored under :func:`torch.inference_mode`: its results are
        inference tensors, which autograd could not use afterwards.
        """
        if not self._caching() or torch.is_inference_mode_enabled():
            return
        points = self.points
        self.register_buffer(name, value, persistent=False)
        self._records[name] = (value, points, _version_counter(points))

    def _working(self) -> Dict[str, torch.Tensor]:
        """Working copies of the canonical tables in the current dtype and on the current device."""
        key = (self.points.dtype, self.points.device)
        work = self._work.get(key)
        if work is None:
            with torch.inference_mode(False):        # normal tensors, usable by autograd later
                work = self._make_working(*key)
            self._work = {key: work}
        return work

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
    points. Casting the module to a complex dtype leaves the geometry real;
    complex DOF vectors need no cast.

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
    points. Geometry is cached under the rules of ``EvaluatorBase``: ``x``
    and ``JxW`` may return the cached tensors themselves, which are
    read-only; the cache notices changes of the points that advance their
    version counter, :meth:`update_points` with another tensor and a new
    ``points`` buffer, not changes made through ``points.data``; a
    :func:`torch.func.functional_call` that swaps the points must not
    overlap with other uses of the evaluator from other threads. On meshes
    of order 1 the Jacobian is computed once per cell. ``vmap`` over a
    batch of point sets is not supported (singular cells are detected with a
    data-dependent check); batch geometries as disjoint unions.

    Examples
    --------
    .. code-block:: python

        ev = V.evaluator(quadrature_order=2)
        energy = (ev.value(u) ** 2).sum(-1).mul(ev.JxW).sum()     # u: [n_dofs] or [B, n_dofs]
    """

    _GEOMETRY_BUFFERS = ("_geo_Jt", "_geo_K", "_geo_det", "_geo_x", "_geo_JxW")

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
    def _geometry(self, cells=None) -> Geometry:
        """Jacobians at the quadrature points (one point per cell on affine meshes).

        For a subset of ``cells`` the cache is read if present but never
        written: chunked evaluation does not compute the whole mesh.
        """
        if self._is_cached("_geo_Jt", "_geo_K", "_geo_det"):
            geo = Geometry(self._geo_Jt, self._geo_K, self._geo_det)
            return geo if cells is None else geo.select(cells)
        elements = self.elements if cells is None else self.elements[cells]
        geo = geometry(jacobian(self.points[elements], self._working()["dN"]))
        if cells is None:
            self._store("_geo_Jt", geo.Jt)
            self._store("_geo_K", geo.K)
            self._store("_geo_det", geo.det)
        return geo

    @property
    def x(self) -> torch.Tensor:
        """``[E, Q, D]`` physical quadrature points ``F_K(ξ_q)``."""
        if self._is_cached("_geo_x"):
            return self._geo_x
        x = torch.einsum("qb,ebd->eqd", self._working()["N"], self.points[self.elements])
        self._store("_geo_x", x)
        return x

    @property
    def JxW(self) -> torch.Tensor:
        """``[E, Q]`` quadrature weights times ``|det J|``, as :attr:`Transformation.JxW`."""
        if self._is_cached("_geo_JxW"):
            return self._geo_JxW
        jxw = self._working()["w"] * self._geometry().det.abs()       # [E, Q] (det is [E, 1] if affine)
        self._store("_geo_JxW", jxw)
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
