r"""Matrices and vectors of forms over boundary facets, for fields in function spaces (experimental).

:class:`SpaceFacetAssembler` is the boundary counterpart of
:class:`~tensormesh.space.SpaceAssembler`: it integrates bilinear and linear
forms over a set of boundary facets, with the fields in
:class:`~tensormesh.space.FunctionSpace`\ s, for the natural and mixed
boundary conditions of every family. Absorbing and impedance boundaries and
port excitation of H(curl) problems, pressure data of mixed Poisson problems,
Robin, Neumann and Nitsche terms of Lagrange problems:

.. code-block:: python

    from tensormesh.space import FunctionSpace, SpaceAssembler, SpaceFacetAssembler, SpaceField

    class Absorbing(SpaceFacetAssembler):
        fields = [SpaceField(trial="E", test="F")]

        def forward(self, E, F, n, gamma):                 # one facet point, one basis pair
            Et = torch.linalg.cross(n, E)
            Ft = torch.linalg.cross(n, F)
            return gamma * (Et * Ft).sum()

        def forward_vector(self, F, g):                    # linear form
            return (g * F).sum()

    vol = Maxwell.from_spaces({"E": V})                    # a SpaceAssembler
    K = vol(scalar_data={"k2": k * k})
    bnd = Absorbing.from_assembler(vol, facets="port")     # same spaces, same numbering
    B = bnd(scalar_data={"gamma": 1j * k}, like=K)         # on the row and column tensors of K
    A = K + B                                              # layout_signature of K
    b = bnd.assemble_vector(quadrature_data={"g": g_q})    # [N], g_q at bnd.x

The field arguments are the traces from the cell behind each facet, all
components, with the derivative the space has; ``n`` is the unit outward
normal. In 2-D the tangential trace of a vector ``E`` is the scalar
``n[0] * E[1] - n[1] * E[0]``, in 3-D ``torch.linalg.cross(n, E)``.

**Experimental:** the interface may still change.
"""
import weakref
from collections import OrderedDict
from collections.abc import Mapping
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ..sparse import SparseMatrix
from ._fold import coo_positions
from .assembler import _E, _Q, SpaceField, _check_fields, _Data, _placeholder, _Plan, _SpaceFormAssembler
from .space import FunctionSpace
from .tables import select_cells

__all__ = ["SpaceFacetAssembler"]

#: the kinds of facets a selection may be restricted to
FACET_KINDS = ("boundary", "interior", "any")

#: number of maps onto the patterns of other matrices (``like=``) an assembler keeps
LIKE_CACHE_SIZE = 4


def _select_facets(mesh, selector=None, kind: str = "boundary") -> torch.Tensor:
    r"""The facet ids of ``mesh`` that ``selector`` selects, checked against ``kind`` and for repeats.

    ``None`` selects every facet of ``kind``: the boundary facets, the
    interior facets, or all facets. Any other selector is parsed by
    :meth:`FunctionSpace.boundary_dofs`'s own parser: the name of a side set,
    a boolean mask ``[n_facet]``, or integer facet ids (any integer dtype,
    lists, tuples, arrays, any shape, flattened; an empty list selects
    nothing), on any device.

    Parameters
    ----------
    mesh : tensormesh.Mesh
    selector : None, str, torch.Tensor or sequence, optional
    kind : str, optional
        ``"boundary"`` (default): every selected facet must be a boundary
        facet; ``"interior"``: an interior one; ``"any"``: no restriction.

    Returns
    -------
    torch.Tensor
        ``[F]`` long on the CPU, a new tensor. Ids from ``None``, a side set
        or a mask are ascending; given ids keep their order.

    Raises
    ------
    KeyError
        Unknown side set.
    TypeError
        A selector that is neither boolean nor integer (a floating one, also
        when empty).
    IndexError
        A facet id out of range, negative ones included.
    ValueError
        A mask of the wrong length, a facet of the wrong kind, a facet
        selected twice, or an unknown ``kind``.
    """
    if kind not in FACET_KINDS:
        raise ValueError(f"kind must be one of {FACET_KINDS}, got {kind!r}")
    ent = mesh.entities
    if selector is None:                              # every facet of the kind, ascending
        if kind == "boundary":
            ids = ent.boundary_facets
        elif kind == "interior":
            ids = ent.interior_facets
        else:
            ids = torch.arange(ent.n_facet, device=ent.facet_cells.device)
        return ids.detach().to(device="cpu", dtype=torch.long).clone()
    ids = FunctionSpace._select_facets(selector, ent).reshape(-1).to(dtype=torch.long)
    if ids.numel() == 0:
        return ids.clone()
    if kind != "any":
        plus = ent.facet_cells[ids.to(ent.facet_cells.device), 1].cpu()
        wrong = plus >= 0 if kind == "boundary" else plus < 0
        if bool(wrong.any()):
            first, count = int(ids[wrong][0]), int(wrong.sum())
            if kind == "boundary":
                raise ValueError(f"{count} of the selected facets are interior facets (with a cell on both sides), "
                                 f"the first is facet {first}; this assembler integrates over boundary facets only")
            raise ValueError(f"{count} of the selected facets are boundary facets, the first is facet {first}; "
                             f"interior facets only are allowed here")
    ordered = torch.sort(ids).values
    repeated = ordered[1:] == ordered[:-1]
    if bool(repeated.any()):
        raise ValueError(f"facet {int(ordered[1:][repeated][0])} is selected more than once; every facet may "
                         f"appear once in a selection")
    return ids.clone()


class SpaceFacetAssembler(_SpaceFormAssembler):
    r"""Assemble bilinear and linear forms over boundary facets of function spaces (experimental).

    Declare the fields in the class attribute ``fields`` (a non-empty list of
    :class:`~tensormesh.space.SpaceField`), write the scalar integrand of the
    bilinear form in :meth:`forward` and that of the linear form in
    :meth:`forward_vector` (or pass ``func=``), and build with
    :meth:`from_spaces` or, to share the spaces and the numbering of a volume
    assembler, with :meth:`from_assembler`. ``forward`` describes one facet
    quadrature point and one pair of basis functions; it is evaluated under
    nested :func:`torch.vmap` over facets, points, test and trial basis
    functions and components, so it must be pure tensor code. Everything not
    said here is as in :class:`~tensormesh.space.SpaceAssembler`, with
    cell → facet and ``element_data`` → ``facet_data``.

    Arguments of ``forward``, dispatched by name, for a field with names
    ``u`` / ``v`` on a space ``V`` (``d = V.derivative``):

    * ``u``, ``v``: the one-sided trace from the cell behind the facet, all
      components (not only the tangential or the normal part),
      ``V.value_shape`` or ``[c]`` with ``components = c``;
    * ``d + "u"``, ``d + "v"`` (``gradu``, ``curlE``, ``divq``): the
      derivative in the cell behind the facet, ``V.derivative_shape`` or
      ``[c, D]``;
    * ``x``: the physical point ``[D]``; ``n``: the unit outward normal
      ``[D]`` (in the complex dtype of the basis with ``complex_basis``);
    * a ``scalar_data`` key: the value itself;
    * a ``facet_data`` key: ``t[f]`` of ``t [F, ...]``, in the order of
      :attr:`facets`;
    * a ``quadrature_data`` key: ``t[f, q]`` of ``t [F, Qf, ...]``, given at
      the points :attr:`x`;
    * a ``point_data`` key ``k``: the values ``[n_points, *S]`` at the mesh
      nodes interpolated on the facet with the geometry basis, ``[*S]``;
      ``"grad" + k`` the full gradient ``[*S, D]`` from the cell behind the
      facet;
    * a ``field_data`` key ``w``: ``(W, w)`` with ``W`` a space on the same
      mesh, or ``(name, values)`` of a declared field: the trace of ``w`` from
      the cell behind the facet and ``W.derivative + "w"``.

    Any other name raises :class:`ValueError`; ``gradx`` and ``gradn`` are
    not available, and ``x``, ``gradx``, ``n`` and ``gradn`` are not valid
    data keys.

    Attributes
    ----------
    fields : list of SpaceField
        Class attribute, the declaration. No field may be named ``n``.
    complex_basis : bool
        Class attribute, as in :class:`~tensormesh.space.SpaceAssembler`;
        with ``True`` the normal ``n`` is passed in the complex dtype too
        (:attr:`normal` and ``x`` stay real), so that ``gradu @ n`` and
        ``torch.linalg.cross(n, E)`` work with complex basis arguments.
        Neither ``@`` nor :func:`torch.linalg.cross` promotes a real operand
        with a complex one (``cross`` not even ``float32`` with ``float64``):
        with complex data and real basis arguments write
        ``torch.linalg.cross(n.to(g.dtype), g)`` or contract elementwise.
    always_probe : bool
        Class attribute, also settable on an assembler, as in
        :class:`~tensormesh.space.SpaceAssembler`: ``True`` probes
        bilinearity on every call instead of keeping the verdict.
    facets : torch.Tensor
        ``[F]`` long, the selected facet ids, on the assembler's device.
    x : torch.Tensor
        ``[F, Qf, D]`` physical quadrature points.
    FxW : torch.Tensor
        ``[F, Qf]`` facet quadrature weights times the area element.
    normal : torch.Tensor
        ``[F, Qf, D]`` unit outward normals at the quadrature points (they
        vary along a curved facet).
    quadrature_order : int
        Exactness degree of the facet rule.
    n_quadrature : int
        Points per facet ``Qf``.
    dtype, device
        Those of the points.
    layout : SpaceLayout
        The global DOF numbering, an object of its own; with the same fields
        and spaces it numbers like the volume assembler.
    mesh : tensormesh.Mesh
        The mesh of the spaces (not a submodule).

    Notes
    -----
    *Matrix.* Without ``like`` the matrix is ``[N, N]`` on the assembler's
    own pattern: for every executed pair the unique (row, column) pairs of
    the DOFs of the cells behind the selected facets, cached per set of
    executed pairs as in :class:`~tensormesh.space.SpaceAssembler`. All DOFs
    of such a cell are used, also those whose trace vanishes on the facet
    (the integrand may use derivatives, the full trace of an ``"N1curl"``
    function does not vanish, ``"DG"`` has no DOF on a facet). With
    ``like=K`` the result is on the row and column tensors of ``K`` (the same
    objects, so ``K + B`` works and keeps the ``layout_signature`` of ``K``),
    see :meth:`__call__`.

    *Memory.* Every chunk materialises the mapped tables ``[F', Qf, nb,
    ...]`` of the cells behind its facets and the integrand values of each
    executed pair; with ``batch_size`` set nothing of the size of the whole
    selection times ``[Qf, D, D]`` is formed, also with points that require
    grad. No table is shared between facets: also for ``"Lagrange"`` and
    ``"DG"`` the values on a facet depend on how the facet sits in its cell.

    *State.* As in :class:`~tensormesh.space.SpaceAssembler` (casts, moves,
    :meth:`update_points`, ``state_dict``, ``deepcopy``, pickling, inference
    mode, ``type``); a ``load_state_dict`` writes into points of the
    assembler's own, so it reaches neither ``mesh.points`` nor the assembler
    given to or built by :meth:`from_assembler`. In addition the maps onto
    the patterns of ``like`` matrices are dropped by a move to another device
    and are not copied by ``deepcopy`` or pickling.

    Examples
    --------
    .. code-block:: python

        class Robin(SpaceFacetAssembler):          # Robin and Neumann data of a Poisson problem
            fields = [SpaceField(trial="u", test="v")]

            def forward(self, u, v, alpha):
                return alpha * u * v

            def forward_vector(self, v, g):
                return g * v

        vol = Poisson.from_spaces({"u": FunctionSpace(mesh, "Lagrange", 2)})
        K = vol()
        bnd = Robin.from_assembler(vol)                     # every boundary facet
        A = K + bnd(scalar_data={"alpha": 2.0}, like=K)
        b = vol.assemble_vector(quadrature_data={"f": f(vol.x)}) \
            + bnd.assemble_vector(quadrature_data={"g": g(bnd.x)})
    """

    fields: List[SpaceField] = []
    complex_basis: bool = False
    always_probe: bool = False

    _ITEM = "the facet at position"
    _ITEM_CHANNEL = "facet_data"
    _ITEM_AXES = ("F", "Qf")
    _GEOMETRY_ARGUMENTS = {"x": "x", "n": "normal"}
    _UNAVAILABLE = {"gradx": "'gradx' is not available; 'x' is the physical point",
                    "gradn": "'gradn' is not available; 'n' is the unit outward normal"}
    _RESERVED = {"x": "the coordinate argument 'x'", "gradx": "'gradx', the gradient of the coordinates",
                 "n": "the normal argument 'n'", "gradn": "'gradn', the gradient of the normal"}
    _SIDE = ("minus",)

    __autodoc__ = ["__call__", "assemble_vector", "forward", "forward_vector", "__post_init__", "from_spaces",
                   "from_assembler", "update_points", "layout"]

    def __init__(self, spaces, facets=None, quadrature_order: Optional[int] = None, *args, **kwargs):
        super().__init__()
        self._build(spaces, facets, quadrature_order, None)
        self.__post_init__(*args, **kwargs)

    def _build(self, spaces, facets, quadrature_order, source) -> None:
        """Everything but ``__post_init__``; with ``source`` (an assembler) on its device, dtype and points."""
        self._like_maps: "OrderedDict[tuple, tuple]" = OrderedDict()
        fields, layout, quadrature_order = self._declare(spaces, quadrature_order)
        mesh = layout.space(fields[0].trial).mesh
        with torch.inference_mode(False):            # index tensors that autograd can use later
            ids = _select_facets(mesh, facets, "boundary")
        self._init_forms(fields, layout, quadrature_order, lambda V: V.trace(ids, quadrature_order))
        self._n_items = int(ids.shape[0])
        if source is not None:
            points = source._evaluators[0].points
            if self.device != points.device:
                self.to(points.device)
            self.update_points(points)               # the same tensor: aliases what the source aliases

    @staticmethod
    def _rule_cell(cell):
        """The reference cell of the quadrature rule for spaces on ``cell``: its facet."""
        return cell.get_facet_type()

    def _check_declaration(self, fields) -> None:
        named = [name for f in fields for name in (f.trial, f.test) if name == "n"]
        if named:
            raise ValueError(f"{type(self).__name__}.fields: a field argument named 'n' collides with the unit "
                             f"outward normal 'n'; rename the field")

    @classmethod
    def from_spaces(cls, spaces, facets=None, quadrature_order: Optional[int] = None, *args, **kwargs):
        r"""Build the assembler on function spaces and a set of boundary facets.

        Parameters
        ----------
        spaces : Mapping[str, FunctionSpace]
            The space of every field, keyed by the field's **trial** name;
            all on the same mesh object.
        facets : None, str, torch.Tensor or sequence, optional
            The facets, as the selector of :meth:`FunctionSpace.boundary_dofs`:
            ``None`` (every boundary facet, default), the name of a side set,
            a boolean mask ``[n_facet]``, or integer facet ids (a long tensor
            or a list), on any device. Ids from ``None``, a side set or a mask
            are ascending; given ids keep their order, which ``facet_data``
            and ``quadrature_data`` follow. An empty selection is valid.
        quadrature_order : int, optional
            Exactness degree of the facet rule (``get_quadrature`` of the
            facet element). Default: the lowest order ``>= max(1, 2 * max
            degree)`` whose rule has only positive weights, which is ``max(1,
            2 * max degree)`` itself on the facets of triangles and
            tetrahedra (the triangle rules with a negative weight, of orders
            3 and 7, are odd).
        *args, **kwargs
            Passed to :meth:`__post_init__`.

        Raises
        ------
        ValueError
            For an invalid declaration (also a field named ``n``), invalid
            spaces, an invalid ``quadrature_order``, a mask of the wrong
            length, an interior facet or a facet selected twice.
        KeyError
            For an unknown side set.
        TypeError
            For a floating selector.
        IndexError
            For a facet id out of range.
        """
        return cls(spaces, facets, quadrature_order, *args, **kwargs)

    @classmethod
    def from_assembler(cls, asm, facets=None, quadrature_order: Optional[int] = None, *args, **kwargs):
        r"""Build the assembler on the spaces of another assembler.

        Only the spaces of ``asm`` are taken, so the numbering is the same:
        the class's ``fields`` must declare the trial names of ``asm`` with
        the same components in the same order (test names may differ). The
        new assembler starts on the device, in the dtype and at the current
        points of ``asm`` (the same points tensor, so it aliases
        ``mesh.points`` when ``asm`` does), already when :meth:`__post_init__`
        runs; later ``update_points``, casts, moves and loads of either
        assembler do not reach the other. The instance is built here, not
        through ``__init__``: keep parameters in :meth:`__post_init__`.

        Parameters
        ----------
        asm : SpaceAssembler or SpaceFacetAssembler
            The assembler whose spaces are used.
        facets : optional
            As in :meth:`from_spaces`; ``None`` is every boundary facet, not
            the facets of ``asm``.
        quadrature_order : int, optional
            As in :meth:`from_spaces`; not inherited from ``asm``.
        *args, **kwargs
            Passed to :meth:`__post_init__`.

        Raises
        ------
        TypeError
            If ``asm`` is not an assembler over function spaces.
        ValueError
            If the trial names or components differ from those of ``asm``,
            and as :meth:`from_spaces`.
        """
        if not isinstance(asm, _SpaceFormAssembler):
            raise TypeError(f"from_assembler needs a SpaceAssembler or a SpaceFacetAssembler, got "
                            f"{type(asm).__name__}")
        fields = _check_fields(cls.fields, f"{cls.__name__}.fields")
        ours = [(f.trial, f.components) for f in fields]
        theirs = [(f.trial, f.components) for f in asm._fields]
        if ours != theirs:
            raise ValueError(f"{cls.__name__}.fields must declare the trial names and components of the fields of "
                             f"{type(asm).__name__}, in the same order: {theirs} (as (trial, components)), got {ours}")
        spaces = {f.trial: asm.layout.space(f.trial) for f in asm._fields}
        self = cls.__new__(cls)
        nn.Module.__init__(self)
        self._build(spaces, facets, quadrature_order, asm)
        self.__post_init__(*args, **kwargs)
        return self

    def __post_init__(self):
        r"""Override to store parameters; receives the extra arguments of the two builders."""

    @_placeholder
    def forward(self, *args, **kwargs):
        r"""Scalar integrand of the bilinear form at one facet quadrature point, for one basis pair.

        Override in subclasses. The arguments are requested by name (see the
        class docstring); the result must be a 0-d tensor, linear in the
        trial and in the test arguments.
        """
        raise NotImplementedError(f"{type(self).__name__}.forward is not implemented")

    @_placeholder
    def forward_vector(self, *args, **kwargs):
        r"""Scalar integrand of the linear form assembled by :meth:`assemble_vector`.

        Override in subclasses (or pass ``func=``). Takes test arguments and
        data only; the result must be a 0-d tensor, linear in the test
        arguments.
        """
        raise NotImplementedError(f"{type(self).__name__}.forward_vector is not implemented")

    # ------------------------------------------------------------------ #
    # state
    # ------------------------------------------------------------------ #
    @property
    def facets(self) -> torch.Tensor:
        """``[F]`` long: the selected facet ids, in the order of ``facet_data``, on the assembler's device."""
        return self._evaluators[0].facets

    @property
    def x(self) -> torch.Tensor:
        """``[F, Qf, D]`` physical quadrature points (``quadrature_data`` is given there)."""
        return self._evaluators[0].x

    @property
    def FxW(self) -> torch.Tensor:
        """``[F, Qf]`` facet quadrature weights times the area element."""
        return self._evaluators[0].FxW

    @property
    def normal(self) -> torch.Tensor:
        """``[F, Qf, D]`` unit outward normals at the quadrature points (real)."""
        return self._evaluators[0].normal

    def _make_evaluator(self, space: FunctionSpace):
        return space.trace(self.facets, self.quadrature_order)

    def __getstate__(self):
        # The like maps hold weak references: pickling one raises TypeError, and copy.deepcopy of one
        # returns the same reference (to the original's tensors). nn.Module has no __deepcopy__, so
        # deepcopy goes through this method too: the copy gets an empty cache, the original keeps its own.
        state = super().__getstate__()
        state["_like_maps"] = OrderedDict()
        return state

    def _apply(self, fn, recurse: bool = True):
        evaluators = self.__dict__.get("_modules", {}).get("_evaluators")
        before = evaluators[0].points.device if evaluators is not None and len(evaluators) else None
        module = super()._apply(fn, recurse=recurse)
        if before is not None and self.device != before:
            self._like_maps.clear()                  # the maps live on the old device
        return module

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, n_facet={self._n_items}"

    # ------------------------------------------------------------------ #
    # public calls
    # ------------------------------------------------------------------ #
    def __call__(self, points: Optional[torch.Tensor] = None, func: Optional[Callable] = None, *,
                 like: Optional[SparseMatrix] = None, scalar_data: Optional[Mapping] = None,
                 facet_data: Optional[Mapping] = None, quadrature_data: Optional[Mapping] = None,
                 point_data: Optional[Mapping] = None, field_data: Optional[Mapping] = None,
                 batch_size: int = -1) -> SparseMatrix:
        r"""Assemble the bilinear form over the facets into a sparse matrix ``[N, N]``.

        Parameters
        ----------
        points : torch.Tensor, optional
            New mesh points ``[n_points, D]``: ``bnd(points=p)`` is
            ``bnd.update_points(p)`` followed by the assembly. The result is
            differentiable with respect to them (the weights and the normals
            depend on them).
        func : Callable, optional
            Another integrand with the same fields, in place of
            :meth:`forward`.
        like : SparseMatrix, optional
            A matrix ``[N, N]`` on the assembler's device whose pattern holds
            every entry of this form, typically the volume matrix of the same
            fields: the result is then on the row and column tensors of
            ``like`` (the same objects, hence its ``layout_signature``), with
            the boundary values at the matching positions and zeros
            elsewhere, so that ``like + B`` is a valid sum and a
            :class:`~tensormesh.Condenser` built on ``like`` accepts it. The
            values of ``like`` are not read; a repeated (row, column) entry of
            ``like`` receives the value in its first occurrence.
        scalar_data : Mapping[str, numbers.Number or torch.Tensor], optional
            Values passed unchanged to every point.
        facet_data : Mapping[str, torch.Tensor], optional
            ``[F, ...]`` per facet, in the order of :attr:`facets`.
        quadrature_data : Mapping[str, torch.Tensor], optional
            ``[F, Qf, ...]`` at the points :attr:`x`.
        point_data : Mapping[str, torch.Tensor], optional
            ``[n_points, ...]`` at the mesh nodes, interpolated on the facets
            with the geometry basis; ``"grad" + key`` is the full gradient in
            the cell behind the facet.
        field_data : Mapping[str, tuple], optional
            ``{key: (W, w)}`` or ``{key: (name, values)}`` as in
            :meth:`SpaceAssembler.__call__`; the trace from the cell behind
            the facet.
        batch_size : int, optional
            Facets per chunk; ``-1`` (default) all facets at once.

        Returns
        -------
        SparseMatrix
            ``[N, N]`` with ``N = bnd.layout.n_dofs``, in the dtype the
            integrand returns (also with ``like``: a real ``like`` and a
            complex form give a complex matrix). Without facets it has no
            entries, or with ``like`` zeros on its tensors, in the promotion
            of the assembler's precision with the data the integrand uses
            (complex with ``complex_basis``).

        Raises
        ------
        TypeError
            If ``like`` is not a :class:`~tensormesh.sparse.SparseMatrix`.
        ValueError
            For ``like`` of the wrong shape, on another device, with index
            tensors created in inference mode, or without an entry of the
            form in its pattern (the first missing (row, column) is named);
            otherwise as :meth:`SpaceAssembler.__call__`.
        KeyError
            For an unknown field name in ``field_data``.

        Notes
        -----
        The map from the entries of the form to the positions in ``like`` is
        built once, outside inference mode, per (set of executed pairs, row
        tensor, column tensor of ``like``): it is found through
        ``like.layout_signature`` and used only while weak references to the
        two tensors still give back the tensors of ``like``, since a freed
        pattern's address can be reused. The four most recently used maps
        are kept. Bilinearity is probed as in
        :meth:`SpaceAssembler.__call__`, at the first quadrature point of the
        facets at positions ``0``, ``F // 2`` and ``F - 1``; without facets
        it is skipped.
        """
        if like is not None:
            self._check_like(like)
        return self._assemble(False, points, func, scalar_data, facet_data, quadrature_data, point_data,
                              field_data, batch_size, like)

    def assemble_vector(self, points: Optional[torch.Tensor] = None, func: Optional[Callable] = None, *,
                        scalar_data: Optional[Mapping] = None, facet_data: Optional[Mapping] = None,
                        quadrature_data: Optional[Mapping] = None, point_data: Optional[Mapping] = None,
                        field_data: Optional[Mapping] = None, batch_size: int = -1) -> torch.Tensor:
        r"""Assemble the linear form over the facets into the global vector ``[N]``.

        The integrand (:meth:`forward_vector` or ``func=``) takes test
        arguments and data only, and is probed for linearity like the
        bilinear form. Arguments as in :meth:`__call__` (without ``like``).

        Returns
        -------
        torch.Tensor
            ``[N]``, in the dtype the integrand returns; zero without facets.

        Raises
        ------
        ValueError
            As :meth:`__call__`, and for a trial argument or no test argument.
        KeyError
            For an unknown field name in ``field_data``.
        """
        return self._assemble(True, points, func, scalar_data, facet_data, quadrature_data, point_data,
                              field_data, batch_size)

    # ------------------------------------------------------------------ #
    # inputs of a set of facets
    # ------------------------------------------------------------------ #
    def _positions(self, cells) -> torch.Tensor:
        """Positions of the facets ``cells`` (a slice or a long tensor) as a long tensor on the device."""
        if isinstance(cells, torch.Tensor):
            return cells
        return select_cells(cells, self._n_items, self.device)

    def _point_evaluator(self):
        """A declared trace whose map is in the mesh frame, if there is one (its cached geometry serves)."""
        for evaluator in list(self._evaluators)[:self._n_declared]:
            if evaluator.space.frame == "mesh":
                return evaluator
        return self._evaluators[0]

    def _geometry_inputs(self, cells, plan: _Plan, data: _Data):
        kinds = {a.kind for a in plan.args}
        first = self._evaluators[0]
        positions = None if cells is None else self._positions(cells)
        if positions is None:                        # through the cache of the trace
            weights, normal, _ = first._frame()
            x = first.x if "x" in kinds else None
        else:                                        # the chunk only; the cache is read, never written
            weights, normal, _ = first._frame_at(positions)
            x = first._x_at(positions) if "x" in kinds else None
        frame = {}
        if "x" in kinds:
            frame["x"] = x
        if "normal" in kinds:
            frame["normal"] = normal.to(self._basis_dtype) if self.complex_basis else normal
        args: Dict[str, Tuple[torch.Tensor, Tuple[int, ...]]] = {}
        point_args = [a for a in plan.args if a.kind in ("point", "gradpoint")]
        if not point_args:
            return weights, frame, args
        # geometry shape functions of the cell behind each facet; the gradient with its mesh-frame Jacobian
        rows, N, gradient = self._point_evaluator()._point_tables(
            positions, gradient=any(a.kind == "gradpoint" for a in point_args))
        n_q = self.n_quadrature
        coefs: Dict[str, torch.Tensor] = {}
        for a in point_args:
            coef = coefs.get(a.key)
            if coef is None:
                coef = coefs[a.key] = data.point[a.key][rows]                       # [F', n_geom, *S]
            if a.kind == "point":
                args[a.name] = (torch.einsum("nqb,nb...->nq...", N.to(coef.dtype), coef), (_E, _Q))
            else:
                grad = torch.einsum("nqbd,nb...->nq...d", gradient.to(coef.dtype), coef)
                if grad.shape[1] != n_q:                                          # affine: one point per facet
                    grad = grad.expand((grad.shape[0], n_q) + tuple(grad.shape[2:]))
                args[a.name] = (grad, (_E, _Q))
        return weights, frame, args

    def _tables(self, cells, needs: Dict[int, List[bool]]) -> Dict[int, Dict[str, Tuple[torch.Tensor, bool]]]:
        """Mapped tables of the cells behind the facets, per evaluator slot; every table has the facet axis."""
        out = {}
        for slot, (need_value, need_deriv) in needs.items():
            evaluator, V = self._evaluators[slot], self._space_refs[slot]
            tables = evaluator.basis("minus", cells, derivative=need_deriv)
            entry = {}
            if need_value:
                entry["value"] = (tables["value"], True)
            if need_deriv:
                entry["deriv"] = (tables[V.derivative], True)
            out[slot] = entry
        return out

    def _local_dofs(self, slot: int, cells) -> torch.Tensor:
        evaluator = self._evaluators[slot]
        if cells is None:
            return evaluator.cell_dofs("minus")
        return evaluator._rows("dofs_minus", self._positions(cells))

    def _pair_connectivity(self, beta: int, alpha: int, sides=None) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        cells = self._evaluators[0].cells("minus").detach().cpu()
        Vb = self._layout.space(self._fields[beta].trial)
        Va = self._layout.space(self._fields[alpha].trial)
        return {"minus": (Vb.cell_dofs[cells], Va.cell_dofs[cells])}

    # ------------------------------------------------------------------ #
    # like=
    # ------------------------------------------------------------------ #
    def _check_like(self, like) -> None:
        """Type, shape, device and kind of the index tensors of ``like`` (before its signature is read)."""
        if not isinstance(like, SparseMatrix):
            raise TypeError(f"like must be a tensormesh.sparse.SparseMatrix, got {type(like).__name__}")
        n = self._layout.n_dofs
        if tuple(like.shape) != (n, n):
            raise ValueError(f"like has the shape {list(like.shape)}, but the matrix of this assembler is "
                             f"[N, N] = [{n}, {n}]")
        rows, cols = like.row_indices, like.col_indices
        if rows.device != self.device:               # the device of the row tensor is that of like
            raise ValueError(f"like is on {rows.device}, the assembler on {self.device}; move one of them")
        if cols.device != rows.device:
            raise ValueError(f"the row and column tensors of like are on different devices ({rows.device}, "
                             f"{cols.device})")
        if rows.is_inference() or cols.is_inference():
            raise ValueError("the row or column tensor of like was created inside torch.inference_mode(): its "
                             "layout cannot be tracked (layout_signature reads its version counter) and autograd "
                             "cannot use it; assemble like outside inference mode")

    def _like_positions(self, passes, like: SparseMatrix) -> torch.Tensor:
        """The position in ``like`` of every entry of the pattern of ``passes`` (cached, see :meth:`__call__`)."""
        rows, cols = like.row_indices, like.col_indices
        key = (tuple(passes), like.layout_signature)
        entry = self._like_maps.get(key)
        if entry is not None:
            row_ref, col_ref, positions = entry
            if row_ref() is rows and col_ref() is cols:
                self._like_maps.move_to_end(key)
                return positions
            del self._like_maps[key]                 # a freed pattern whose address was reused
        own_rows, own_cols = self._pattern(passes)
        with torch.inference_mode(False):            # an ordinary tensor, usable by autograd later
            positions = coo_positions(own_rows, own_cols, rows, cols, self._layout.n_dofs)
        self._like_maps[key] = (weakref.ref(rows), weakref.ref(cols), positions)
        while len(self._like_maps) > LIKE_CACHE_SIZE:
            self._like_maps.popitem(last=False)
        return positions

    def _fold_like(self, passes, values: torch.Tensor, like) -> SparseMatrix:
        positions = self._like_positions(passes, like)
        out = torch.zeros(like.row_indices.shape[0], dtype=values.dtype, device=values.device)
        out.index_add_(0, positions, values)
        n = self._layout.n_dofs
        return SparseMatrix(out, like.row_indices, like.col_indices, shape=(n, n))
