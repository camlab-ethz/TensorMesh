r"""Matrices and vectors of forms over function spaces (experimental).

:class:`SpaceAssembler` assembles volume integrals of bilinear forms into a
:class:`~tensormesh.sparse.SparseMatrix` and of linear forms into a dense
vector, over any combination of :class:`~tensormesh.space.FunctionSpace`\ s
on one mesh: H(curl) fields (``"N1curl"``), H(div) fields (``"RT"``),
discontinuous (``"DG"``) and continuous (``"Lagrange"``) fields, scalar
Lagrange fields copied ``components`` times into vector fields, real or
complex. The fields are declared with :class:`SpaceField`; ``forward`` is
one scalar integrand at one quadrature point for one basis pair, whose
arguments are dispatched by name, and each block of the matrix is extracted
by one-hot evaluation of that integrand, as in
:class:`~tensormesh.MixedElementAssembler`. :class:`SpaceLayout` numbers the
global DOFs (fields in declaration order, one contiguous block each) and
lifts masks and values of single fields, for essential conditions through
:class:`~tensormesh.Condenser`.

.. code-block:: python

    from tensormesh import Condenser
    from tensormesh.space import FunctionSpace, SpaceAssembler, SpaceField

    class Maxwell(SpaceAssembler):
        fields = [SpaceField(trial="E", test="F")]       # trial -> columns, test -> rows

        def forward(self, curlE, curlF, E, F, k2):        # one quadrature point, one basis pair
            return curlE @ curlF - k2 * (E @ F)           # 3-D; in 2-D the curl is a scalar

        def forward_vector(self, F, J):
            return (J * F).sum()                          # `*` promotes real F with complex J

    V = FunctionSpace(mesh, "N1curl", 1)
    asm = Maxwell.from_spaces({"E": V})
    K = asm(scalar_data={"k2": 4.0})
    b = asm.assemble_vector(quadrature_data={"J": J_q})  # J_q: [E, Q, 3] at asm.x
    cond = Condenser(asm.layout.boundary_mask("E"), asm.layout.cat(E=V.interpolate(g)))
    K_, b_ = cond(K, b)

Conventions
-----------
* **Trial arguments index columns, test arguments index rows**, as in
  :class:`~tensormesh.MixedElementAssembler`; :class:`~tensormesh.ElementAssembler`,
  whose ``u`` is the row (test) function, has the opposite letter convention.
* A field ``SpaceField(trial="u", test="v")`` on a space ``V`` passes ``u``
  and ``v`` with shape ``V.value_shape`` and ``V.derivative + "u"`` (e.g.
  ``gradu``, ``curlE``, ``divq``) with shape ``V.derivative_shape``; with
  ``components = c > 1`` the value is ``[c]`` and the gradient ``[c, D]``
  (component, then direction), and the DOFs are node-major,
  ``dof = offset + scalar_dof * c + component``.
* The integrand must be bilinear (linear in the trial and in the test
  arguments). A (test, trial) pair of fields is *executed*, and its block
  stored, whenever the integrand takes an argument of both; nothing is pruned
  by value. Bilinearity is probed at three points, and the verdict is kept
  per integrand (see :meth:`SpaceAssembler.__call__`).
* Basis values reach the integrand real (``complex_basis = True`` makes them
  complex). PyTorch promotes real and complex operands in elementwise
  operations but not in ``@`` or :func:`torch.einsum`, so with complex data
  write contractions elementwise (``(J * F).sum()``) or set
  ``complex_basis``.

The machinery that does not depend on what is integrated over (the
declaration, the data channels, the plan of arguments, the ``vmap`` passes,
the probe, the index tensors and the state rules) lives in a private base
class shared with :class:`~tensormesh.space.SpaceFacetAssembler`, the
boundary-facet counterpart.

**Experimental:** the interface may still change.
"""
import inspect
import keyword
import math
import numbers
from collections.abc import Mapping
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from ..assemble.topology import build_edges
from ..sparse import SparseMatrix
from ..vmap import vmap
from .space import FunctionSpace
from .tables import positive_order

__all__ = ["SpaceField", "SpaceLayout", "SpaceAssembler"]

#: prefixes of derivative arguments: ``"grad" + name``, ``"curl" + name``, ``"div" + name``
DERIVATIVE_PREFIXES = ("grad", "curl", "div")

#: the two coefficients, the seed and the relative tolerances of the bilinearity probe
PROBE_A, PROBE_B = 0.7, -1.3
#: the coefficients with ``complex_basis``: complex, so that a conjugate, a real or an imaginary part of
#: a basis value (additive, but not linear over the complex numbers) fails the probe
PROBE_A_COMPLEX, PROBE_B_COMPLEX = 0.7 + 0.4j, -1.3 + 0.9j
PROBE_SEED = 20261130
PROBE_RTOL_DOUBLE, PROBE_RTOL_SINGLE, PROBE_RTOL_HALF = 1e-6, 1e-3, 1e-1
#: verdicts of the probe kept per assembler; the cache is emptied when it is full
PROBE_CACHE_SIZE = 64

# vmap axes of one pass, outermost first: cell, quadrature point, test basis
# function, trial basis function, test component, trial component
_E, _Q, _I, _J, _B, _A = range(6)
_AXES = (_E, _Q, _I, _J, _B, _A)

_HALF = (torch.float16, torch.bfloat16, torch.complex32)
_SINGLE = (torch.float32, torch.complex64)


def _complex_of(dtype: torch.dtype) -> torch.dtype:
    return torch.promote_types(dtype, torch.complex64)


def _probe_rtol(dtypes) -> float:
    """Relative tolerance of the probe for the lowest precision among ``dtypes``."""
    dtypes = set(dtypes)
    if dtypes & set(_HALF):
        return PROBE_RTOL_HALF
    if dtypes & set(_SINGLE):
        return PROBE_RTOL_SINGLE
    return PROBE_RTOL_DOUBLE


def _to_host(values: List[torch.Tensor]) -> List[complex]:
    """The 0-d results of a probe as Python complex numbers, in one transfer from the device."""
    return torch.stack([v.detach().to(torch.complex128) for v in values]).cpu().tolist()


def _is_int(value) -> bool:
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _python_number(value):
    """``value`` as a Python ``bool``, ``int``, ``float`` or ``complex`` (NumPy scalars too), else ``None``."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        return float(value)
    if isinstance(value, numbers.Complex):
        return complex(value)
    return None


class _Same:
    """An object in the key of a probe verdict, compared by identity; the key keeps it alive, so its id is not reused."""

    __slots__ = ("obj",)

    def __init__(self, obj):
        self.obj = obj

    def __hash__(self):
        return id(self.obj)

    def __eq__(self, other):
        return isinstance(other, _Same) and other.obj is self.obj


_EMPTY_CELL = object()


def _captured(value):
    """A value captured by a closure, in the key of a probe verdict: by value if plain, else by identity.

    Numbers (Python and NumPy), strings, bytes, ``None`` and tuples of them
    compare by value; any other object (a tensor, an array, a list, a
    function, a module) by identity, so that its ``==`` is never called.
    """
    if value is None or isinstance(value, (str, bytes)):
        return value
    number = _python_number(value)
    if number is not None:
        return number
    if type(value) is tuple:
        return tuple(_captured(v) for v in value)
    return _Same(value)


def _integrand_key(fn):
    r"""What decides an integrand besides its arguments, as far as the key of a probe verdict can tell.

    A Python function (also a bound method): its code object, the values its
    closure captures (:func:`_captured`) and, for a bound method, the object
    it is bound to (by identity). Two closures of one factory with different
    captured values get different keys, two with equal values the same key.
    Any other callable (an object with ``__call__``, a
    :func:`functools.partial`): the callable itself.
    """
    func = getattr(fn, "__func__", fn)
    code = getattr(func, "__code__", None)
    if code is None:
        return fn
    captured = []
    for cell in getattr(func, "__closure__", None) or ():
        try:
            captured.append(_captured(cell.cell_contents))
        except ValueError:                           # a cell whose variable is not assigned yet
            captured.append(_Same(_EMPTY_CELL))
    bound = getattr(fn, "__self__", None) if func is not fn else None
    return code, tuple(captured), None if bound is None else _Same(bound)


# ---------------------------------------------------------------------------
# declarations
# ---------------------------------------------------------------------------
class SpaceField:
    r"""Declaration of one field of a :class:`SpaceAssembler` (experimental).

    Parameters
    ----------
    trial : str
        Name of the trial function in ``forward``; its derivative is
        ``V.derivative + trial`` (``gradu``, ``curlE``, ``divq``) for the
        field's space ``V``. Trial arguments index matrix **columns**.
    test : str
        Name of the test function, with its derivative named the same way.
        Test arguments index matrix **rows**.
    components : int, optional
        Number of copies ``c`` of a scalar space with the identity mapping
        (``"Lagrange"``, ``"DG"``) that form a vector field: the value is then
        ``[c]``, the gradient ``[c, D]``, and the DOFs are node-major. Other
        spaces need ``components == 1``. Default 1.

    Raises
    ------
    ValueError
        If a name is not a valid identifier, is ``"x"``, starts with
        ``"grad"``, ``"curl"`` or ``"div"``, or the two names are equal; if
        ``components`` is not a positive integer (a ``bool`` is not).

    Examples
    --------
    .. code-block:: python

        SpaceField(trial="u", test="v", components=2)     # P2 velocity of Taylor–Hood
        SpaceField(trial="p", test="q")                   # P1 pressure
    """

    def __init__(self, trial: str, test: str, components: int = 1):
        for role, name in (("trial", trial), ("test", test)):
            if not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name):
                raise ValueError(f"SpaceField {role} name {name!r} is not a valid identifier")
            if name == "x":
                raise ValueError(f"SpaceField {role} name 'x' collides with the coordinate argument")
            for prefix in DERIVATIVE_PREFIXES:
                if name.startswith(prefix):
                    raise ValueError(
                        f"SpaceField {role} name {name!r} must not start with {prefix!r}: derivative "
                        f"arguments are named 'grad', 'curl' or 'div' + the field name"
                    )
        if trial == test:
            raise ValueError(f"SpaceField trial and test names must differ, both are {trial!r}")
        if not _is_int(components) or components < 1:
            raise ValueError(f"SpaceField components must be a positive integer, got {components!r}")
        self.trial = trial
        self.test = test
        self.components = int(components)

    def __repr__(self) -> str:
        return f"SpaceField(trial={self.trial!r}, test={self.test!r}, components={self.components})"


def _check_fields(fields, owner: str = "fields") -> Tuple[SpaceField, ...]:
    """The validated declaration: a non-empty list of :class:`SpaceField` with distinct names."""
    if not isinstance(fields, (list, tuple)) or not fields or not all(isinstance(f, SpaceField) for f in fields):
        raise ValueError(f"{owner} must be a non-empty list of SpaceField declarations, got {fields!r}")
    names = [name for f in fields for name in (f.trial, f.test)]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"{owner}: the trial and test names of all fields must differ, {duplicates} repeat")
    return tuple(fields)


def _check_spaces(fields: Tuple[SpaceField, ...], spaces) -> Dict[str, FunctionSpace]:
    """``{trial name: space}`` in field order, checked against the declaration."""
    if not isinstance(spaces, Mapping):
        raise ValueError(f"spaces must map each field's trial name to its FunctionSpace, got {type(spaces).__name__}")
    trial = [f.trial for f in fields]
    unknown = [key for key in spaces if key not in trial]
    missing = [name for name in trial if name not in spaces]
    if unknown or missing:
        raise ValueError(f"spaces must have exactly the keys {trial} (the trial names of the fields); "
                         f"unknown: {unknown}, missing: {missing}")
    out = {}
    for f in fields:
        V = spaces[f.trial]
        if not isinstance(V, FunctionSpace):
            raise ValueError(f"spaces[{f.trial!r}] must be a FunctionSpace, got {type(V).__name__}")
        if f.components > 1 and (V.mapping != "identity" or tuple(V.value_shape) != ()):
            raise ValueError(
                f"field {f.trial!r}: components={f.components} needs a scalar space with the identity "
                f"mapping (Lagrange, DG); {V!r} has the {V.mapping} mapping and value shape {V.value_shape}"
            )
        out[f.trial] = V
    mesh = out[trial[0]].mesh
    others = [name for name in trial if out[name].mesh is not mesh]
    if others:
        raise ValueError(f"all spaces must be on the same mesh object; the spaces of {others} are not on the "
                         f"mesh of {trial[0]!r}")
    return out


# ---------------------------------------------------------------------------
# layout
# ---------------------------------------------------------------------------
class SpaceLayout:
    r"""Global DOF numbering of the fields of a :class:`SpaceAssembler` (experimental).

    The fields are laid out in declaration order, each as one contiguous
    block of ``V.n_dofs * components`` DOFs; within a field with components
    the DOFs are node-major, ``dof = offset + scalar_dof * c + component``.
    An assembler exposes its layout as ``asm.layout``; it can also be built
    on its own, so that other assemblers share the numbering.

    Parameters
    ----------
    fields : list of SpaceField
        The declaration, as the class attribute ``fields`` of an assembler.
    spaces : Mapping[str, FunctionSpace]
        The space of every field, keyed by its trial name, all on one mesh.

    Raises
    ------
    ValueError
        For an invalid declaration, unknown or missing keys, spaces on
        different meshes, and ``components > 1`` on a space that is not
        scalar with the identity mapping.

    Notes
    -----
    Modelled on :class:`~tensormesh.BlockLayout`, but not a drop-in
    replacement: ``mask``, ``selector`` and ``component`` are keyword-only,
    :meth:`dof_index` takes a DOF index of the field's space (not a mesh
    point id), and there is no ``n_nodes``. Every tensor a method returns is on
    the layout's device (except the views of :meth:`split`): the assembler's,
    or for a layout built on its own that of the first space's mesh points,
    whose precision is also the layout's. Unknown field names raise
    :class:`KeyError`, indices out of range :class:`IndexError`.

    Examples
    --------
    .. code-block:: python

        layout = asm.layout
        mask = layout.boundary_mask("u") | layout.dof_mask("p", mask=pin)
        g = layout.cat({"u": U.interpolate(u_exact)})          # p = 0
        u, p = layout.split(x).values()
    """

    def __init__(self, fields, spaces):
        fields = _check_fields(fields)
        self._fields = fields
        self._spaces = _check_spaces(fields, spaces)
        self._by_name = {f.trial: f for f in fields}
        self._offsets: Dict[str, int] = {}
        offset = 0
        for f in fields:
            self._offsets[f.trial] = offset
            offset += self._spaces[f.trial].n_dofs * f.components
        self._n_dofs = offset
        self._owner = None

    def _bind(self, owner) -> None:
        """Take device and precision from ``owner`` (an assembler) from now on."""
        self._owner = owner

    @property
    def _device(self) -> torch.device:
        if self._owner is not None:
            return self._owner.device
        return self._spaces[self._fields[0].trial].mesh.points.device

    @property
    def _precision(self) -> torch.dtype:
        if self._owner is not None:
            return self._owner.dtype
        return self._spaces[self._fields[0].trial].mesh.points.dtype

    # ------------------------------------------------------------------ #
    # queries
    # ------------------------------------------------------------------ #
    @property
    def names(self) -> List[str]:
        """Trial names of the fields, in declaration (block) order."""
        return [f.trial for f in self._fields]

    @property
    def n_dofs(self) -> int:
        """Total number of DOFs ``N``."""
        return self._n_dofs

    @property
    def offsets(self) -> Dict[str, int]:
        """First global DOF of every field, keyed by trial name (a new dict)."""
        return dict(self._offsets)

    def field(self, name: str) -> SpaceField:
        """The :class:`SpaceField` of trial name ``name`` (:class:`KeyError` if unknown)."""
        try:
            return self._by_name[name]
        except (KeyError, TypeError):
            raise KeyError(f"no field with trial name {name!r}; the fields are {self.names}") from None

    def space(self, name: str) -> FunctionSpace:
        """The :class:`FunctionSpace` of field ``name``."""
        return self._spaces[self.field(name).trial]

    def n_field_dofs(self, name: str) -> int:
        """Number of DOFs of field ``name``: ``V.n_dofs * components``."""
        f = self.field(name)
        return self._spaces[name].n_dofs * f.components

    # ------------------------------------------------------------------ #
    # vectors
    # ------------------------------------------------------------------ #
    def split(self, x) -> Dict[str, torch.Tensor]:
        r"""Split ``[N, ...]`` into per-field views.

        Returns
        -------
        dict
            ``{name: [V.n_dofs, ...]}`` for scalar fields and ``{name:
            [V.n_dofs, c, ...]}`` for fields with components, views on the
            device of ``x``.

        Raises
        ------
        ValueError
            If ``x`` is not ``[N, ...]``.
        """
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(np.asarray(x))
        if x.dim() == 0 or x.shape[0] != self._n_dofs:
            raise ValueError(f"x must have the shape [N, ...] = [{self._n_dofs}, ...], got {list(x.shape)}")
        out = {}
        for f in self._fields:
            n, c, offset = self._spaces[f.trial].n_dofs, f.components, self._offsets[f.trial]
            segment = x[offset:offset + n * c]
            out[f.trial] = segment.unflatten(0, (n, c)) if c > 1 else segment
        return out

    def cat(self, fields: Optional[Mapping] = None, **kwargs) -> torch.Tensor:
        r"""Concatenate per-field values into one DOF vector ``[N]`` (inverse of :meth:`split`).

        Parameters
        ----------
        fields : Mapping[str, torch.Tensor or numbers.Number], optional
            Values keyed by trial name: ``[V.n_dofs]`` for scalar fields,
            ``[V.n_dofs, c]`` for fields with components, or a number (a
            Python or NumPy scalar, or a 0-d tensor) that fills the field.
            Missing fields (and ``None``) are zero.
        **kwargs
            The same, as keyword arguments (they override ``fields``).

        Returns
        -------
        torch.Tensor
            ``[N]`` on the layout's device. Its dtype is the promotion of all
            tensor entries, numbers being weak operands whatever their NumPy
            precision (a complex number makes real entries complex in their
            precision); without tensors it is the layout's precision (complex
            if a number is). The graph of the entries is kept.

        Raises
        ------
        KeyError
            For an unknown field name.
        ValueError
            For entries of the wrong shape.
        """
        given = {}
        if fields is not None:
            if not isinstance(fields, Mapping):
                raise ValueError(f"cat() takes a mapping from field names to values, got {type(fields).__name__}")
            given.update(fields)
        given.update(kwargs)
        entries = {}
        for name, value in given.items():
            self.field(name)
            if value is None:
                continue
            number = None if isinstance(value, torch.Tensor) else _python_number(value)
            if number is not None:                   # Python and NumPy numbers alike
                entries[name] = number
            elif isinstance(value, torch.Tensor):
                entries[name] = value
            else:
                try:
                    entries[name] = torch.as_tensor(np.asarray(value))
                except Exception:
                    raise ValueError(f"cat(): the value of {name!r} must be a tensor or a number, "
                                     f"got {type(value).__name__}") from None
        tensors = [v for v in entries.values() if isinstance(v, torch.Tensor)]
        scalars = [v for v in entries.values() if not isinstance(v, torch.Tensor)]
        has_complex = any(isinstance(s, numbers.Complex) and not isinstance(s, numbers.Real) for s in scalars)
        has_float = any(isinstance(s, numbers.Real) and not isinstance(s, numbers.Integral) for s in scalars)
        precision = self._precision
        if tensors:                                  # numbers are weak operands of the tensors
            dtype = tensors[0].dtype
            for t in tensors[1:]:
                dtype = torch.promote_types(dtype, t.dtype)
            if has_complex and not dtype.is_complex:
                dtype = _complex_of(dtype if dtype.is_floating_point else precision)
            elif has_float and not (dtype.is_floating_point or dtype.is_complex):
                dtype = precision
        else:
            dtype = _complex_of(precision) if has_complex else precision
        device = self._device
        parts = []
        for f in self._fields:
            n, c = self._spaces[f.trial].n_dofs, f.components
            value = entries.get(f.trial)
            if value is None:
                parts.append(torch.zeros(n * c, dtype=dtype, device=device))
            elif not isinstance(value, torch.Tensor):
                parts.append(torch.full((n * c,), value, dtype=dtype, device=device))
            elif value.dim() == 0:
                parts.append(value.to(device=device, dtype=dtype).expand(n * c))
            else:
                expected = (n,) if c == 1 else (n, c)
                if tuple(value.shape) != expected:
                    raise ValueError(f"cat(): field {f.trial!r} takes values of shape {list(expected)}, "
                                     f"got {list(value.shape)}")
                parts.append(value.to(device=device, dtype=dtype).reshape(-1))
        return torch.cat(parts)

    # ------------------------------------------------------------------ #
    # DOF addressing
    # ------------------------------------------------------------------ #
    def _component(self, name: str, component) -> Optional[int]:
        c = self.field(name).components
        if component is None:
            return None
        if not _is_int(component):
            raise TypeError(f"component must be an integer or None, got {component!r}")
        if not 0 <= component < c:
            raise IndexError(f"component {component} out of range [0, {c}) for field {name!r}")
        return int(component)

    def _lift(self, name: str, selected: torch.Tensor, component) -> torch.Tensor:
        """Bool ``[N]`` with the DOFs of field ``name`` marked where ``selected`` ``[V.n_dofs]`` is true."""
        f = self.field(name)
        comp = self._component(name, component)
        n, c, offset = self._spaces[name].n_dofs, f.components, self._offsets[name]
        device = self._device
        selected = selected.to(device)
        block = torch.zeros(n, c, dtype=torch.bool, device=device)
        if comp is None:
            block[:] = selected[:, None]
        else:
            block[:, comp] = selected
        out = torch.zeros(self._n_dofs, dtype=torch.bool, device=device)
        out[offset:offset + n * c] = block.reshape(-1)
        return out

    def dof_mask(self, name: str, *, mask=None, component: Optional[int] = None) -> torch.Tensor:
        r"""Bool ``[N]`` selecting DOFs of one field.

        Parameters
        ----------
        name : str
            Trial name of the field.
        mask : torch.Tensor, optional
            Bool ``[V.n_dofs]`` over the DOFs of the field's space; ``None``
            selects all of them.
        component : int, optional
            Only this component of a field with components; ``None`` (default)
            all of them.

        Raises
        ------
        KeyError
            Unknown field.
        TypeError
            ``mask`` that is not boolean, ``component`` that is not an integer.
        ValueError
            ``mask`` of the wrong shape.
        IndexError
            ``component`` out of range.
        """
        n = self.space(name).n_dofs
        if mask is None:
            selected = torch.ones(n, dtype=torch.bool)
        else:
            selected = mask if isinstance(mask, torch.Tensor) else torch.as_tensor(np.asarray(mask))
            if selected.dtype != torch.bool:
                raise TypeError(f"mask must be a boolean tensor, got {selected.dtype}")
            if tuple(selected.shape) != (n,):
                raise ValueError(f"mask must have the shape [V.n_dofs] = [{n}], got {list(selected.shape)}")
        return self._lift(name, selected, component)

    def boundary_mask(self, name: str, *, selector=None, component: Optional[int] = None) -> torch.Tensor:
        r"""Bool ``[N]``: the DOFs ``V.boundary_dofs(selector)`` of field ``name``, lifted.

        Parameters
        ----------
        name : str
            Trial name of the field.
        selector : None, str or torch.Tensor, optional
            As in :meth:`FunctionSpace.boundary_dofs`: ``None`` (all boundary
            facets), a side-set name, a boolean facet mask or facet ids. The
            DOFs of the closure of the selected facets are marked, for every
            family (the tangential trace of ``"N1curl"``, the normal trace of
            ``"RT"``, none for ``"DG"``).
        component : int, optional
            Only this component of a field with components.

        Raises
        ------
        KeyError, ValueError, IndexError, TypeError
            As :meth:`FunctionSpace.boundary_dofs` and :meth:`dof_mask`.
        """
        return self._lift(name, self.space(name).boundary_dofs(selector), component)

    def dof_index(self, name: str, dof, component: int = 0):
        r"""Global index of DOF ``dof`` of the field's space (and ``component``).

        Parameters
        ----------
        name : str
            Trial name of the field.
        dof : int or torch.Tensor
            DOF index (indices) in ``[0, V.n_dofs)`` of the field's space.
        component : int, optional
            Component of a field with components. Default 0.

        Returns
        -------
        int or torch.Tensor
            ``offset + dof * c + component``: an ``int`` for an ``int``, a long
            tensor on the layout's device for an integer tensor.

        Raises
        ------
        KeyError
            Unknown field.
        IndexError
            ``dof`` or ``component`` out of range, negative values included.
        TypeError
            ``dof`` or ``component`` that is not integer.
        """
        f = self.field(name)
        if component is None:
            raise TypeError("component must be an integer")
        comp = self._component(name, component)
        n, c, offset = self._spaces[name].n_dofs, f.components, self._offsets[name]
        if _is_int(dof):
            if not 0 <= dof < n:
                raise IndexError(f"DOF {dof} out of range [0, {n}) for field {name!r}")
            return int(offset + int(dof) * c + comp)
        if isinstance(dof, bool):
            raise TypeError(f"dof must be an integer or an integer tensor, got {dof!r}")
        index = dof if isinstance(dof, torch.Tensor) else torch.as_tensor(np.asarray(dof))
        if index.dtype == torch.bool or index.is_floating_point() or index.is_complex():
            raise TypeError(f"dof must be an integer or an integer tensor, got {index.dtype}")
        if index.numel() and (int(index.min()) < 0 or int(index.max()) >= n):
            raise IndexError(f"DOF index out of range [0, {n}) for field {name!r}")
        return offset + index.to(device=self._device, dtype=torch.long) * c + comp

    def __repr__(self) -> str:
        rows = ", ".join(f"{f.trial}: [{self._offsets[f.trial]}, {self._offsets[f.trial] + self.n_field_dofs(f.trial)})"
                         for f in self._fields)
        return f"SpaceLayout(n_dofs={self._n_dofs}, {rows})"


# ---------------------------------------------------------------------------
# internal records of one call
# ---------------------------------------------------------------------------
class _Arg:
    """One parameter of the integrand and what it is bound to."""

    __slots__ = ("name", "kind", "keyword", "side", "index", "what", "key")

    def __init__(self, name, kind, keyword, side=None, index=None, what=None, key=None):
        self.name = name
        self.kind = kind            # field | x | normal | scalar | element | quadrature | point | gradpoint
        self.keyword = keyword      # keyword-only parameter                                  | fielddata
        self.side = side            # trial | test (field arguments)
        self.index = index          # field index (field arguments)
        self.what = what            # value | deriv (field and field_data arguments)
        self.key = key              # data key


class _FieldInput:
    """A ``field_data`` entry: the space, its evaluator slot, components and the DOF values."""

    __slots__ = ("space", "slot", "components", "values")

    def __init__(self, space, slot, components, values):
        self.space = space
        self.slot = slot
        self.components = components
        self.values = values


class _Data:
    __slots__ = ("scalar", "element", "quadrature", "point", "field")

    def __init__(self):
        self.scalar: Dict[str, torch.Tensor] = {}
        self.element: Dict[str, torch.Tensor] = {}            # one entry per item: element_data, facet_data
        self.quadrature: Dict[str, torch.Tensor] = {}
        self.point: Dict[str, torch.Tensor] = {}
        self.field: Dict[str, _FieldInput] = {}


class _Plan:
    """What one call evaluates: the integrand, its arguments and the executed passes."""

    __slots__ = ("fn", "args", "passes", "linear", "field_tables", "field_data")

    def __init__(self, fn, args, passes, linear, field_tables, field_data):
        self.fn = fn
        self.args: List[_Arg] = args
        self.passes: List[Tuple[int, Optional[int]]] = passes   # (test field, trial field or None)
        self.linear = linear
        self.field_tables = field_tables                          # {(field, what)}
        self.field_data = field_data                              # {key: {what}}


# state-dict hooks: evaluators added for field_data spaces after construction are not part of the
# state, so that calling the assembler never changes its state_dict and states load into an assembler
# whatever field_data it has seen; after a load, every evaluator is at the loaded points
def _drop_lazy_evaluators(module, state_dict, prefix, local_metadata):
    for i in range(module._n_declared, len(module._evaluators)):
        head = f"{prefix}_evaluators.{i}."
        for key in [key for key in state_dict if key.startswith(head)]:
            del state_dict[key]


def _own_loaded_points(module, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                       error_msgs):
    # Without assign=True a load copies into the points buffer in place. That buffer may be mesh.points,
    # a tensor given to update_points, or the tensor shared with another assembler after from_assembler,
    # none of which the load may write: the copy lands in a tensor of the assembler's own instead.
    if not local_metadata.get("assign_to_params_buffers", False):
        module._own_points()


def _keep_lazy_evaluators(module, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                          error_msgs):
    # the lazy evaluators load their own buffers (no missing keys); _share_loaded_points then gives
    # them the loaded points
    for i in range(module._n_declared, len(module._evaluators)):
        evaluator = module._evaluators[i]
        head = f"{prefix}_evaluators.{i}."
        for name, buf in evaluator._buffers.items():
            if buf is not None and name not in evaluator._non_persistent_buffers_set:
                state_dict.setdefault(head + name, buf)


def _share_loaded_points(module, incompatible_keys):
    # one geometry, whether the points were copied in place or assigned (assign=True), and also
    # when casts, moves, deepcopy or pickling had given every evaluator a buffer of its own
    module._share_points()


def _placeholder(method):
    """Mark the default integrand of an assembler class: a class that does not override it has none."""
    method._space_form_placeholder = True
    return method


# ---------------------------------------------------------------------------
# what the assemblers over function spaces share
# ---------------------------------------------------------------------------
class _SpaceFormAssembler(nn.Module):
    r"""Machinery shared by the assemblers over function spaces (private).

    :class:`SpaceAssembler` integrates over the cells of a mesh,
    :class:`~tensormesh.space.SpaceFacetAssembler` over a set of its boundary
    facets. Both declare their fields with :class:`SpaceField`, number them
    with :class:`SpaceLayout`, dispatch the arguments of one scalar integrand
    by name, extract every block by one-hot evaluation under nested
    :func:`torch.vmap`, probe bilinearity, cache their index tensors per set
    of executed pairs and follow the same state rules; all of that is here.

    The *items* integrated over (cells, facets) are addressed by position:
    ``None`` (all of them), a slice (a chunk) or a long tensor (the probed
    items). A subclass sets the class attributes below, builds its state in
    its constructor with :meth:`_declare` and :meth:`_init_forms` (one
    evaluator per distinct space, in ``_evaluators``) and sets ``_n_items``,
    and provides the hooks

    * :meth:`_make_evaluator`: the evaluator of a space on the items;
    * :meth:`_geometry_inputs`: the integration weights, the geometric
      arguments (``x``, the normal) and the ``point_data`` arguments of a set
      of items;
    * :meth:`_tables`: the mapped basis tables of the spaces on a set of
      items;
    * :meth:`_local_dofs`: the global DOFs of a space on a set of items;
    * :meth:`_pair_connectivity`: the connectivities whose basis pairs make
      the pattern of a block.

    A pass is one executed (test field, trial field) pair, or one test field
    of a linear form; every field is seen from the item itself (the cell, or
    the cell behind a boundary facet). The pattern of a pair may be built
    from several connectivities with an optional ``sides`` key, which an
    interior-facet assembler needs for the couplings across a facet.
    """

    fields: List[SpaceField] = []
    complex_basis: bool = False
    always_probe: bool = False

    #: the items in messages, as in "first quadrature point of cell 3"
    _ITEM = "cell"
    #: the data channel with one entry per item, and the symbols of the item and point axes
    _ITEM_CHANNEL = "element_data"
    _ITEM_AXES = ("E", "Q")
    #: geometric arguments of the integrand, name -> kind of the argument
    _GEOMETRY_ARGUMENTS: Dict[str, str] = {"x": "x"}
    #: names an integrand cannot take, with the reason
    _UNAVAILABLE: Dict[str, str] = {"gradx": "'gradx' is not available; 'x' is the physical point"}
    #: data keys reserved besides the field names and their derivative names
    _RESERVED: Dict[str, str] = {"x": "the coordinate argument 'x'",
                                 "gradx": "'gradx', the gradient of the coordinates"}
    #: arguments that select the side in the value and derivative methods of the evaluators
    _SIDE: Tuple[str, ...] = ()

    # ------------------------------------------------------------------ #
    # construction, called by the constructors of the subclasses
    # ------------------------------------------------------------------ #
    def _declare(self, spaces, quadrature_order) -> Tuple[Tuple[SpaceField, ...], SpaceLayout, int]:
        r"""The checked declaration of the class, its layout on ``spaces`` and the quadrature order.

        ``quadrature_order`` defaults to ``P(max(1, 2 * max degree))`` over
        the spaces, ``P(q)`` the lowest order ``>= q`` whose rule on
        :meth:`_rule_cell` has only positive weights
        (:func:`~tensormesh.space.tables.positive_order`).

        Raises
        ------
        ValueError
            For an invalid declaration (also from :meth:`_check_declaration`),
            unknown or missing keys in ``spaces``, spaces on different meshes,
            ``components > 1`` on a space that is not scalar with the identity
            mapping, or an invalid ``quadrature_order``.
        """
        fields = _check_fields(type(self).fields, f"{type(self).__name__}.fields")
        self._check_declaration(fields)
        layout = SpaceLayout(fields, spaces)
        if quadrature_order is None:
            degree = max(layout.space(f.trial).degree for f in fields)
            quadrature_order = positive_order(self._rule_cell(layout.space(fields[0].trial).cell),
                                              max(1, 2 * degree))
        if not _is_int(quadrature_order) or quadrature_order < 1:
            raise ValueError(f"quadrature_order must be an integer >= 1, got {quadrature_order!r}")
        return fields, layout, int(quadrature_order)

    @staticmethod
    def _rule_cell(cell):
        """The reference cell of the quadrature rule for spaces on ``cell``: the cell itself."""
        return cell

    def _check_declaration(self, fields: Tuple[SpaceField, ...]) -> None:
        """Checks of the declaration that a subclass adds (none here)."""

    def _init_forms(self, fields: Tuple[SpaceField, ...], layout: SpaceLayout, quadrature_order: int,
                    make_evaluator: Optional[Callable] = None) -> None:
        r"""The evaluators, the layout, the lazy caches and the state hooks.

        One evaluator per distinct space object, ``make_evaluator(V)``
        (default :meth:`_make_evaluator`), in an :class:`~torch.nn.ModuleList`;
        fields on the same space share it.
        """
        self.quadrature_order = quadrature_order
        if make_evaluator is None:
            make_evaluator = self._make_evaluator
        refs, evaluators, slots = [], [], []
        for f in fields:
            V = layout.space(f.trial)
            slot = next((i for i, W in enumerate(refs) if W is V), None)
            if slot is None:
                slot = len(refs)
                refs.append(V)
                evaluators.append(make_evaluator(V))
            slots.append(slot)
        self._evaluators = nn.ModuleList(evaluators)
        self._n_declared = len(evaluators)
        self._space_refs: List[FunctionSpace] = refs
        self._fields = fields
        self._field_slots = tuple(slots)
        self._layout = layout
        layout._bind(self)
        # lazily built index tensors (non-persistent buffers): per (test, trial) pair the edge id of
        # every (item, i, j) slot and the global rows / columns, per pattern the concatenation
        self._pairs: Dict[tuple, Tuple[int, str, str, str]] = {}
        self._patterns: Dict[tuple, Tuple[str, str]] = {}
        # integrands that passed the probe (see _probe_key); not pickled, code objects do not pickle
        self._probed: set = set()
        self._register_state_dict_hook(_drop_lazy_evaluators)
        self._register_load_state_dict_pre_hook(_own_loaded_points, with_module=True)
        self._register_load_state_dict_pre_hook(_keep_lazy_evaluators, with_module=True)
        self.register_load_state_dict_post_hook(_share_loaded_points)

    def _make_evaluator(self, space: FunctionSpace):
        """The evaluator of ``space`` on the items, on the device of the mesh points."""
        raise NotImplementedError(f"{type(self).__name__}._make_evaluator")

    # ------------------------------------------------------------------ #
    # state
    # ------------------------------------------------------------------ #
    @property
    def layout(self) -> SpaceLayout:
        """The global DOF numbering (:class:`SpaceLayout`)."""
        return self._layout

    @property
    def mesh(self):
        """The mesh of the spaces (held through them, never as a submodule)."""
        return self._space_refs[0].mesh

    @property
    def n_dofs(self) -> int:
        """``N``, the size of the matrix."""
        return self._layout.n_dofs

    @property
    def n_quadrature(self) -> int:
        """Number of quadrature points per cell (per facet for an assembler over facets)."""
        return self._evaluators[0].n_quadrature

    @property
    def dtype(self) -> torch.dtype:
        """The precision of the assembler: the dtype of its points."""
        return self._evaluators[0].points.dtype

    @property
    def device(self) -> torch.device:
        """The device of the points and of every index tensor."""
        return self._evaluators[0].points.device

    @property
    def _complex_dtype(self) -> torch.dtype:
        return _complex_of(self.dtype)

    @property
    def _basis_dtype(self) -> torch.dtype:
        return self._complex_dtype if self.complex_basis else self.dtype

    def update_points(self, points: torch.Tensor) -> None:
        r"""New geometry for later calls, same topology; the geometric attributes (``x``, the weights) follow.

        Every evaluator the assembler holds (those of the declared fields and
        of ``field_data`` spaces) gets the same points, moved to the
        assembler's device; their dtype becomes the assembler's precision.
        Points that require grad are used as they are: pass them again with
        every call (``asm(points=p)``) rather than relying on stored points
        whose graph a ``backward`` may have freed.

        Raises
        ------
        TypeError
            If ``points`` is not a real floating-point tensor.
        ValueError
            If its shape is not ``[n_points, D]``.
        """
        first = self._evaluators[0]
        first.update_points(points)
        shared = first.points
        for evaluator in list(self._evaluators)[1:]:
            evaluator.update_points(shared)

    def _own_points(self) -> None:
        """Every evaluator at one points tensor of the assembler's own, cached geometry dropped (before a load).

        A detached clone of the current points, made outside inference mode,
        so that a ``load_state_dict`` that copies in place writes neither
        ``mesh.points`` nor a tensor given to :meth:`update_points` nor the
        points shared with another assembler, and also works for points that
        require grad or are inference tensors.
        """
        points = self._evaluators[0].points
        with torch.inference_mode(False):
            own = points.detach().clone()
        self.update_points(own)

    def _share_points(self) -> None:
        """Every evaluator at the points of the first one, cached geometry dropped (after a load).

        ``load_state_dict`` copies into the assembler's own points tensor (see
        :meth:`_own_points`), or assigns the loaded tensor (``assign=True``);
        casts, moves, ``deepcopy`` and pickling may have given every evaluator
        a buffer of its own, and the evaluators created for ``field_data``
        spaces are not in the state. The cache of an assigned buffer is
        dropped explicitly: its version counter could repeat that of the
        tensor it replaces.
        """
        evaluators = list(self._evaluators)
        for evaluator in evaluators:
            evaluator._drop_geometry()
        first = evaluators[0]
        first.update_points(first.points)            # also records the version of the loaded points
        for evaluator in evaluators[1:]:
            evaluator.update_points(first.points)

    def __getstate__(self):
        state = super().__getstate__()
        state["_probed"] = set()                     # keyed by code objects, which do not pickle
        return state

    def type(self, dst_type):
        r"""Cast floating-point state to ``dst_type`` (index tensors are kept); geometry stays real."""
        if not isinstance(dst_type, torch.dtype) or not (dst_type.is_floating_point or dst_type.is_complex):
            raise ValueError(f"the dtype {dst_type} is not supported (a floating-point or complex torch.dtype)")
        return self.to(dst_type)

    def _apply(self, fn, recurse: bool = True):
        # A converted or moved tensor keeps the kind of its source: index tensors built
        # outside inference mode stay ordinary also when the assembler is moved inside it.
        def keep_kind(t):
            with torch.inference_mode(t.is_inference()):
                return fn(t)
        return super()._apply(keep_kind, recurse=recurse)

    def _slot(self, space: FunctionSpace) -> int:
        """The evaluator of ``space``, created on the assembler's device and points if it is new."""
        for i, W in enumerate(self._space_refs):
            if W is space:
                return i
        evaluator = self._make_evaluator(space)
        evaluator.to(self.device)
        evaluator.update_points(self._evaluators[0].points)
        self._evaluators.append(evaluator)
        self._space_refs.append(space)
        return len(self._space_refs) - 1

    def extra_repr(self) -> str:
        fields = ", ".join(f"{f.trial}/{f.test}{f'[{f.components}]' if f.components > 1 else ''}: "
                           f"{self._layout.space(f.trial)!r}" for f in self._fields)
        return f"fields=[{fields}], n_dofs={self.n_dofs}, quadrature_order={self.quadrature_order}"

    # ------------------------------------------------------------------ #
    # one call
    # ------------------------------------------------------------------ #
    def _assemble(self, linear, points, func, scalar_data, element_data, quadrature_data, point_data,
                  field_data, batch_size, like=None):
        if batch_size is None or isinstance(batch_size, bool) or not _is_int(batch_size) \
                or (batch_size != -1 and batch_size < 1):
            raise ValueError(f"batch_size must be -1 or a positive integer, got {batch_size!r}")
        batch = None if batch_size == -1 else int(batch_size)
        fn = self._integrand(func, linear)
        if points is not None:
            self.update_points(points)
        data = self._normalize(scalar_data, element_data, quadrature_data, point_data, field_data)
        plan = self._plan(fn, data, linear)
        if self._n_items == 0:
            return self._empty(plan, data, like)
        key = self._probe_key(fn, linear)
        if key is None or key not in self._probed:
            kept = self._probe(plan, data)           # raises for a form that is not (bi)linear
            if key is not None and kept:
                if len(self._probed) >= PROBE_CACHE_SIZE:
                    self._probed.clear()
                self._probed.add(key)
        E = self._n_items
        if batch is None:
            chunks = [None]
            hoisted = self._hoist(plan, data)
        else:
            chunks = [slice(start, min(start + batch, E)) for start in range(0, E, batch)]
            hoisted = None
        dtype, device = self._basis_dtype, self.device
        zeros = {(a.index, a.what): torch.zeros(self._arg_shape(a.index, a.what), dtype=dtype, device=device)
                 for a in plan.args if a.kind == "field"}
        eyes = {k: torch.eye(self._fields[k].components, dtype=dtype, device=device)
                for k in {a.index for a in plan.args if a.kind == "field"} if self._fields[k].components > 1}
        if linear:
            return self._assemble_vector(plan, data, chunks, hoisted, zeros, eyes)
        return self._assemble_matrix(plan, data, chunks, hoisted, zeros, eyes, like)

    def _probe_key(self, fn, linear: bool):
        """Key of the probe's verdict: the integrand (:func:`_integrand_key`), the form, dtype, basis.

        ``None`` (always probe) with ``always_probe`` and for a callable
        without code object that is not hashable.
        """
        if self.always_probe:
            return None
        key = (_integrand_key(fn), bool(linear), self.dtype, bool(self.complex_basis))
        try:
            hash(key)
        except TypeError:
            return None
        return key

    def _integrand(self, func, linear) -> Callable:
        if func is None:
            name = "forward_vector" if linear else "forward"
            if getattr(getattr(type(self), name), "_space_form_placeholder", False):
                raise NotImplementedError(f"{type(self).__name__}.{name} is not implemented; override it or "
                                          f"pass func=")
            return getattr(self, name)
        if not callable(func):
            raise ValueError(f"func must be callable, got {type(func).__name__}")
        return func

    def _arg_shape(self, index: int, what: str) -> Tuple[int, ...]:
        f = self._fields[index]
        V = self._layout.space(f.trial)
        if what == "value":
            return tuple(V.value_shape) if f.components == 1 else (f.components,)
        return tuple(V.derivative_shape) if f.components == 1 else (f.components, V.dim)

    # ------------------------------------------------------------------ #
    # data
    # ------------------------------------------------------------------ #
    def _convert(self, t: torch.Tensor, numeric: bool = False) -> torch.Tensor:
        """``t`` on the assembler's device in its precision, real or complex as ``t`` (bool kept unless numeric)."""
        if t.dtype == torch.bool and not numeric:
            target = torch.bool
        elif t.is_complex():
            target = self._complex_dtype
        else:
            target = self.dtype
        if t.dtype != target or t.device != self.device:
            t = t.to(device=self.device, dtype=target)
        return t

    def _tensor(self, value, what: str, numeric: bool = False) -> torch.Tensor:
        if not isinstance(value, torch.Tensor):
            try:
                value = torch.as_tensor(np.asarray(value))
            except Exception:
                raise ValueError(f"{what} must be a tensor, got {type(value).__name__}") from None
        return self._convert(value, numeric)

    def _scalar(self, value, key: str) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            return self._convert(value)
        number = _python_number(value)                # Python and NumPy numbers alike
        if isinstance(number, bool):
            return torch.tensor(number, device=self.device)
        if isinstance(number, (int, float)):
            return torch.tensor(float(number), dtype=self.dtype, device=self.device)
        if isinstance(number, complex):
            return torch.tensor(number, dtype=self._complex_dtype, device=self.device)
        return self._tensor(value, f"scalar_data[{key!r}]")

    def _normalize(self, scalar_data, element_data, quadrature_data, point_data, field_data) -> _Data:
        """The data of one call, checked and converted; ``element_data`` is the channel of the items."""
        item_channel = self._ITEM_CHANNEL
        channels = {}
        for name, value in (("scalar_data", scalar_data), (item_channel, element_data),
                            ("quadrature_data", quadrature_data), ("point_data", point_data),
                            ("field_data", field_data)):
            if value is None:
                value = {}
            elif not isinstance(value, Mapping):
                raise ValueError(f"{name} must be a mapping from names to values, got {type(value).__name__}")
            channels[name] = dict(value)
        self._check_keys(channels)
        E, Q, n_points = self._n_items, self.n_quadrature, self.mesh.n_points
        e, q = self._ITEM_AXES
        data = _Data()
        for key, value in channels["scalar_data"].items():
            data.scalar[key] = self._scalar(value, key)
        for key, value in channels[item_channel].items():
            t = self._tensor(value, f"{item_channel}[{key!r}]")
            if t.dim() < 1 or t.shape[0] != E:
                raise ValueError(f"{item_channel}[{key!r}] must have the shape [{e}, ...] = [{E}, ...], "
                                 f"got {list(t.shape)}")
            data.element[key] = t
        for key, value in channels["quadrature_data"].items():
            t = self._tensor(value, f"quadrature_data[{key!r}]")
            if t.dim() < 2 or tuple(t.shape[:2]) != (E, Q):
                raise ValueError(f"quadrature_data[{key!r}] must have the shape [{e}, {q}, ...] = [{E}, {Q}, ...], "
                                 f"got {list(t.shape)}")
            data.quadrature[key] = t
        for key, value in channels["point_data"].items():
            t = self._tensor(value, f"point_data[{key!r}]", numeric=True)
            if t.dim() < 1 or t.shape[0] != n_points:
                raise ValueError(f"point_data[{key!r}] must have the shape [n_points, ...] = [{n_points}, ...], "
                                 f"got {list(t.shape)}")
            data.point[key] = t
        for key, spec in channels["field_data"].items():
            data.field[key] = self._field_input(key, spec)
        return data

    def _check_keys(self, channels: Dict[str, dict]) -> None:
        reserved = {}
        for f in self._fields:
            for name in (f.trial, f.test):
                reserved[name] = f"the field argument {name!r}"
                for prefix in DERIVATIVE_PREFIXES:
                    reserved[prefix + name] = f"the derivative name {prefix + name!r} of field argument {name!r}"
        reserved.update(self._RESERVED)
        seen = {}
        for channel, mapping in channels.items():
            for key in mapping:
                if not isinstance(key, str):
                    raise ValueError(f"{channel} keys must be strings, got {key!r}")
                if key in reserved:
                    raise ValueError(f"{channel} key {key!r} collides with {reserved[key]}")
                if key in seen:
                    raise ValueError(f"key {key!r} is given in both {seen[key]} and {channel}")
                seen[key] = channel
        derived = {}
        for key in channels["point_data"]:
            derived["grad" + key] = ("point_data", key)
        for key in channels["field_data"]:
            for prefix in DERIVATIVE_PREFIXES:
                derived.setdefault(prefix + key, ("field_data", key))
        for key, channel in seen.items():
            if key in derived:
                source, base = derived[key]
                raise ValueError(f"{channel} key {key!r} collides with the derivative name {key!r} of "
                                 f"{source} key {base!r}")

    def _field_input(self, key: str, spec) -> _FieldInput:
        if not isinstance(spec, (tuple, list)) or len(spec) != 2:
            raise ValueError(f"field_data[{key!r}] must be a pair (space or field name, DOF values), got {spec!r}")
        target, values = spec
        if isinstance(target, str):
            f = self._layout.field(target)                        # KeyError for an unknown field
            index = self._fields.index(f)
            space, components, slot = self._layout.space(target), f.components, self._field_slots[index]
        elif isinstance(target, FunctionSpace):
            if target.mesh is not self.mesh:
                raise ValueError(f"field_data[{key!r}]: the space {target!r} is not on the assembler's mesh")
            space, components, slot = target, 1, None              # evaluator resolved when used
        else:
            raise ValueError(f"field_data[{key!r}] must name a declared field (its trial name) or give a "
                             f"FunctionSpace, got {type(target).__name__}")
        t = self._tensor(values, f"field_data[{key!r}] values", numeric=True)
        expected = (space.n_dofs,) if components == 1 else (space.n_dofs, components)
        if tuple(t.shape) != expected:
            raise ValueError(f"field_data[{key!r}] values must have the shape {list(expected)}, got {list(t.shape)}")
        return _FieldInput(space, slot, components, t)

    # ------------------------------------------------------------------ #
    # signature
    # ------------------------------------------------------------------ #
    def _plan(self, fn, data: _Data, linear: bool) -> _Plan:
        roles, wrong = {}, {}
        for k, f in enumerate(self._fields):
            d = self._layout.space(f.trial).derivative
            for side, name in (("trial", f.trial), ("test", f.test)):
                roles[name] = (side, k, "value")
                roles[d + name] = (side, k, "deriv")
                for prefix in DERIVATIVE_PREFIXES:
                    if prefix != d:
                        wrong[prefix + name] = (prefix, name, d, f"the space of field {f.trial!r}")
        field_derivatives = {}
        for key, spec in data.field.items():
            d = spec.space.derivative
            field_derivatives[d + key] = key
            for prefix in DERIVATIVE_PREFIXES:
                if prefix != d:
                    wrong[prefix + key] = (prefix, key, d, f"the space of field_data {key!r}")
        try:
            parameters = inspect.signature(fn).parameters.values()
        except (TypeError, ValueError):
            raise ValueError(f"cannot read the signature of the integrand {fn!r}") from None
        args: List[_Arg] = []
        for p in parameters:
            if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                raise ValueError(f"the integrand cannot take *{p.name} or **{p.name}: its arguments are "
                                 f"dispatched by name")
            name, kw = p.name, p.kind == inspect.Parameter.KEYWORD_ONLY
            if name in roles:
                side, k, what = roles[name]
                args.append(_Arg(name, "field", kw, side=side, index=k, what=what))
            elif name in wrong:
                prefix, base, d, owner = wrong[name]
                raise ValueError(f"{name!r} is not available: {owner} has no {prefix!r}; its derivative is "
                                 f"{d!r} ({d + base!r})")
            elif name in self._GEOMETRY_ARGUMENTS:
                args.append(_Arg(name, self._GEOMETRY_ARGUMENTS[name], kw))
            elif name in self._UNAVAILABLE:
                raise ValueError(self._UNAVAILABLE[name])
            elif name in data.scalar:
                args.append(_Arg(name, "scalar", kw, key=name))
            elif name in data.element:
                args.append(_Arg(name, "element", kw, key=name))
            elif name in data.quadrature:
                args.append(_Arg(name, "quadrature", kw, key=name))
            elif name in data.point:
                args.append(_Arg(name, "point", kw, key=name))
            elif name.startswith("grad") and name[4:] in data.point:
                args.append(_Arg(name, "gradpoint", kw, key=name[4:]))
            elif name in data.field:
                args.append(_Arg(name, "fielddata", kw, what="value", key=name))
            elif name in field_derivatives:
                args.append(_Arg(name, "fielddata", kw, what="deriv", key=field_derivatives[name]))
            else:
                geometric = list(self._GEOMETRY_ARGUMENTS)
                valid = sorted(roles) + geometric + sorted(data.scalar) + sorted(data.element) \
                    + sorted(data.quadrature) + sorted(data.point) + ["grad" + key for key in sorted(data.point)] \
                    + sorted(data.field) + sorted(field_derivatives)
                raise ValueError(f"{name!r} is not a valid argument of the integrand; valid names are {valid} "
                                 f"(field arguments, {', '.join(repr(g) for g in geometric)}, and the keys of the "
                                 f"data passed)")
        trial = sorted({a.index for a in args if a.kind == "field" and a.side == "trial"})
        test = sorted({a.index for a in args if a.kind == "field" and a.side == "test"})
        if linear:
            if trial:
                names = [a.name for a in args if a.kind == "field" and a.side == "trial"]
                raise ValueError(f"the linear form takes test arguments only; trial argument(s) {names} are not "
                                 f"allowed (bilinear forms go through __call__)")
            if not test:
                raise ValueError("the linear form takes no test argument: nothing to assemble")
            passes = [(b, None) for b in test]
        else:
            if not trial:
                raise ValueError("the bilinear form takes no trial argument; give the integrand the trial "
                                 f"arguments of at least one field ({[f.trial for f in self._fields]})")
            if not test:
                raise ValueError("the bilinear form takes no test argument; give the integrand the test "
                                 f"arguments of at least one field ({[f.test for f in self._fields]})")
            passes = [(b, a) for b in test for a in trial]
        field_tables = {(a.index, a.what) for a in args if a.kind == "field"}
        field_data: Dict[str, set] = {}
        for a in args:
            if a.kind == "fielddata":
                field_data.setdefault(a.key, set()).add(a.what)
                spec = data.field[a.key]
                if spec.slot is None:
                    spec.slot = self._slot(spec.space)
        return _Plan(fn, args, passes, linear, field_tables, field_data)

    # ------------------------------------------------------------------ #
    # inputs of a set of items
    # ------------------------------------------------------------------ #
    def _geometry_inputs(self, cells, plan: _Plan, data: _Data):
        r"""``(weights, frame, point_args)`` of the items ``cells``.

        ``weights`` ``[E', Q]`` are the integration weights, ``frame`` maps
        the kinds of the geometric arguments the integrand takes (``"x"``,
        ``"normal"``) to ``[E', Q, ...]`` tensors, and ``point_args`` maps the
        name of every ``point_data`` argument (value or gradient) to
        ``(tensor, axes)``.
        """
        raise NotImplementedError(f"{type(self).__name__}._geometry_inputs")

    def _tables(self, cells, needs: Dict[int, List[bool]]) -> Dict[int, Dict[str, Tuple[torch.Tensor, bool]]]:
        """Mapped basis tables per evaluator slot: ``{"value": (t, has_cells), "deriv": (t, True)}``."""
        raise NotImplementedError(f"{type(self).__name__}._tables")

    def _local_dofs(self, slot: int, cells) -> torch.Tensor:
        """``[E', nb]``: the global DOFs of the space of evaluator ``slot`` on the items ``cells``."""
        raise NotImplementedError(f"{type(self).__name__}._local_dofs")

    @staticmethod
    def _contract(table: torch.Tensor, has_cells: bool, coef: torch.Tensor) -> torch.Tensor:
        """``[E', Q, *C, *T]``: basis table ``[E', Q, nb, *T]`` (or ``[Q, nb, *T]``) times ``coef [E', nb, *C]``."""
        n_t = table.dim() - (3 if has_cells else 2)
        t_axes, c_axes = "ij"[:n_t], "c" * (coef.dim() - 2)
        equation = f"{'e' if has_cells else ''}qb{t_axes},eb{c_axes}->eq{c_axes}{t_axes}"
        dtype = torch.promote_types(table.dtype, coef.dtype)
        return torch.einsum(equation, table.to(dtype), coef.to(dtype))

    def _inputs(self, cells, plan: _Plan, data: _Data, hoisted, with_fields: bool = True):
        """Integration weights, data arguments and basis tables of ``cells``.

        ``cells`` is ``None`` (all items), a slice (a chunk) or an index
        tensor (the probed items). ``field_data`` comes from ``hoisted`` when
        given (all items), else from the basis tables of these items.
        """
        weights, frame, point_args = self._geometry_inputs(cells, plan, data)
        needs: Dict[int, List[bool]] = {}
        if with_fields:
            for k, what in plan.field_tables:
                entry = needs.setdefault(self._field_slots[k], [False, False])
                entry[0 if what == "value" else 1] = True
        if hoisted is None:
            for key, whats in plan.field_data.items():
                entry = needs.setdefault(data.field[key].slot, [False, False])
                for what in whats:
                    entry[0 if what == "value" else 1] = True
        tables = self._tables(cells, needs)
        args: Dict[str, Tuple[torch.Tensor, Tuple[int, ...]]] = {}
        for a in plan.args:
            if a.kind in frame:
                args[a.name] = (frame[a.kind], (_E, _Q))
            elif a.kind == "element":
                t = data.element[a.key]
                args[a.name] = (t if cells is None else t[cells], (_E,))
            elif a.kind == "quadrature":
                t = data.quadrature[a.key]
                args[a.name] = (t if cells is None else t[cells], (_E, _Q))
            elif a.kind in ("point", "gradpoint"):
                args[a.name] = point_args[a.name]
            elif a.kind == "fielddata":
                if hoisted is not None:
                    t = hoisted[(a.key, a.what)]
                    args[a.name] = (t if cells is None else t[cells], (_E, _Q))
                else:
                    spec = data.field[a.key]
                    dofs = self._local_dofs(spec.slot, cells)
                    table, has_cells = tables[spec.slot][a.what]
                    args[a.name] = (self._contract(table, has_cells, spec.values[dofs]), (_E, _Q))
        field_tables = {}
        if with_fields:
            for k, what in plan.field_tables:
                field_tables[(k, what)] = tables[self._field_slots[k]][what]
        return weights, args, field_tables

    def _hoist(self, plan: _Plan, data: _Data) -> Dict[Tuple[str, str], torch.Tensor]:
        """``field_data`` values and derivatives ``[E, Q, ...]`` through the evaluators, contract-first."""
        out = {}
        for key, whats in plan.field_data.items():
            spec = data.field[key]
            evaluator, c = self._evaluators[spec.slot], spec.components
            w = spec.values if c == 1 else spec.values.transpose(0, 1)          # [c, n]: leading batch axis
            if "value" in whats:
                value = evaluator.value(w, *self._SIDE)
                out[(key, "value")] = value if c == 1 else value.movedim(0, -1)  # [E, Q, c]
            if "deriv" in whats:
                deriv = getattr(evaluator, spec.space.derivative)(w, *self._SIDE)
                out[(key, "deriv")] = deriv if c == 1 else deriv.movedim(0, 2)   # [E, Q, c, D]
        return out

    # ------------------------------------------------------------------ #
    # one pass: one (test, trial) block, or one test field of a linear form
    # ------------------------------------------------------------------ #
    def _call(self, plan: _Plan, values: Dict[str, torch.Tensor]):
        positional = [values[a.name] for a in plan.args if not a.keyword]
        keywords = {a.name: values[a.name] for a in plan.args if a.keyword}
        return plan.fn(*positional, **keywords)

    def _run_pass(self, plan: _Plan, data: _Data, beta: int, alpha: Optional[int], args, tables, zeros, eyes):
        r"""``[E'?, Q, nb_beta, nb_alpha?, c_beta?, c_alpha?]``: the integrand under nested ``vmap``.

        Every raw input carries some of the axes (cell, point, test basis,
        trial basis, test component, trial component), always leading and in
        that order, so each ``vmap`` layer takes dimension 0 of the inputs
        that carry its axis. The arguments of the trial field ``alpha`` and of
        the test field ``beta`` come from their basis tables (times a row of
        the identity for fields with components), those of every other field
        are zero: the one-hot extraction of the block. ``alpha`` is ``None``
        for a linear form.
        """
        raw: List[torch.Tensor] = []
        carried: List[Tuple[int, ...]] = []
        builders: List[Tuple[str, Callable]] = []

        def add(t, axes) -> int:
            raw.append(t)
            carried.append(axes)
            return len(raw) - 1

        eye_slot: Dict[str, int] = {}
        basis_dtype = self._basis_dtype
        for a in plan.args:
            if a.kind == "field":
                active = a.index == (alpha if a.side == "trial" else beta)
                if not active:
                    builders.append((a.name, lambda r, z=zeros[(a.index, a.what)]: z))
                    continue
                basis_axis, component_axis = (_J, _A) if a.side == "trial" else (_I, _B)
                table, has_cells = tables[(a.index, a.what)]
                if table.dtype != basis_dtype:
                    table = table.to(basis_dtype)
                k = add(table, ((_E,) if has_cells else ()) + (_Q, basis_axis))
                if self._fields[a.index].components > 1:
                    if a.side not in eye_slot:
                        eye_slot[a.side] = add(eyes[a.index], (component_axis,))
                    m = eye_slot[a.side]
                    if a.what == "deriv":
                        builders.append((a.name, lambda r, k=k, m=m: r[m][:, None] * r[k][None, :]))
                    else:
                        builders.append((a.name, lambda r, k=k, m=m: r[m] * r[k]))
                else:
                    builders.append((a.name, lambda r, k=k: r[k]))
            elif a.kind == "scalar":
                builders.append((a.name, lambda r, t=data.scalar[a.key]: t))
            else:
                t, axes = args[a.name]
                k = add(t, axes)
                builders.append((a.name, lambda r, k=k: r[k]))

        def inner(*r):
            return self._call(plan, {name: build(r) for name, build in builders})

        layers = [axis for axis in _AXES if any(axis in axes for axes in carried)]
        parallel = inner
        for axis in reversed(layers):                       # innermost first
            parallel = vmap(parallel, in_dims=tuple(0 if axis in axes else None for axes in carried))
        out = parallel(*raw)
        if not isinstance(out, torch.Tensor) or out.dim() != len(layers):
            raise ValueError("the integrand must return a 0-d tensor, got "
                             f"{out.dim() - len(layers) if isinstance(out, torch.Tensor) else type(out).__name__} "
                             "extra dimension(s)")
        return out, _E in layers

    @staticmethod
    def _integrate(out: torch.Tensor, jxw: torch.Tensor, has_cells: bool) -> torch.Tensor:
        """Sum over the quadrature axis with the weights: ``[E', ...]``."""
        if not (out.is_floating_point() or out.is_complex()):
            out = out.to(jxw.dtype)
        if jxw.dtype != out.dtype:
            jxw = jxw.to(out.dtype)
        return torch.einsum("eq...,eq->e..." if has_cells else "q...,eq->e...", out, jxw)

    # ------------------------------------------------------------------ #
    # matrix and vector
    # ------------------------------------------------------------------ #
    def _assemble_matrix(self, plan, data, chunks, hoisted, zeros, eyes, like=None) -> SparseMatrix:
        infos = {pair: self._pair(*pair) for pair in plan.passes}
        buffers: Dict[Tuple[int, int], torch.Tensor] = {}
        for cells in chunks:
            jxw, args, tables = self._inputs(cells, plan, data, hoisted)
            n_cell = jxw.shape[0]
            for beta, alpha in plan.passes:
                out, has_cells = self._run_pass(plan, data, beta, alpha, args, tables, zeros, eyes)
                c_b, c_a = self._fields[beta].components, self._fields[alpha].components
                block = self._integrate(out, jxw, has_cells).reshape(-1, c_b, c_a)   # [E' nb_b nb_a, c_b, c_a]
                del out
                n_edges, eids, _, _ = infos[(beta, alpha)]
                ids = self._buffers[eids]
                if cells is not None:                     # the slots of this chunk's items
                    size = block.shape[0] // n_cell
                    ids = ids[cells.start * size:cells.stop * size]
                buffer = buffers.get((beta, alpha))
                if buffer is None:                        # allocated once, in the dtype of the first chunk
                    buffer = buffers[(beta, alpha)] = torch.zeros((n_edges, c_b, c_a), dtype=block.dtype,
                                                                  device=block.device)
                elif buffer.dtype != block.dtype:
                    buffer = buffers[(beta, alpha)] = buffer.to(torch.promote_types(buffer.dtype, block.dtype))
                buffer.index_add_(0, ids, block.to(buffer.dtype))
            del args, tables
        values = [buffers[pair].reshape(-1) for pair in plan.passes]
        return self._matrix(plan, values, like)

    def _matrix(self, plan, values: List[torch.Tensor], like=None) -> SparseMatrix:
        """The matrix of the executed pairs on their pattern, or folded onto the pattern of ``like``."""
        dtype = values[0].dtype
        for v in values[1:]:
            dtype = torch.promote_types(dtype, v.dtype)
        values = [v if v.dtype == dtype else v.to(dtype) for v in values]
        flat = values[0] if len(values) == 1 else torch.cat(values)
        if like is not None:
            return self._fold_like(plan.passes, flat, like)
        rows, cols = self._pattern(plan.passes)
        n = self._layout.n_dofs
        return SparseMatrix(flat, rows, cols, shape=(n, n))

    def _fold_like(self, passes, values: torch.Tensor, like) -> SparseMatrix:
        """``values`` on the pattern of ``passes`` placed on the pattern of the matrix ``like``."""
        raise NotImplementedError(f"{type(self).__name__} does not assemble onto the pattern of another matrix")

    def _assemble_vector(self, plan, data, chunks, hoisted, zeros, eyes) -> torch.Tensor:
        vector = None
        for cells in chunks:
            jxw, args, tables = self._inputs(cells, plan, data, hoisted)
            for beta, _ in plan.passes:
                out, has_cells = self._run_pass(plan, data, beta, None, args, tables, zeros, eyes)
                values = self._integrate(out, jxw, has_cells).reshape(-1)              # [E' nb c]
                del out
                rows = self._vector_rows(beta, cells)
                if vector is None:                        # allocated once, in the dtype of the first chunk
                    vector = torch.zeros(self._layout.n_dofs, dtype=values.dtype, device=values.device)
                elif vector.dtype != values.dtype:
                    vector = vector.to(torch.promote_types(vector.dtype, values.dtype))
                vector.index_add_(0, rows, values.to(vector.dtype))
            del args, tables
        return vector

    def _vector_rows(self, beta: int, cells) -> torch.Tensor:
        f = self._fields[beta]
        dofs = self._local_dofs(self._field_slots[beta], cells)                          # [E', nb]
        c = f.components
        rows = self._layout._offsets[f.trial] + dofs[:, :, None] * c \
            + torch.arange(c, device=dofs.device, dtype=dofs.dtype)
        return rows.reshape(-1)

    def _empty(self, plan: _Plan, data: _Data, like=None):
        """The result without items (a mesh without cells, an empty facet selection): no entries or zeros."""
        dtype = self._basis_dtype
        for a in plan.args:
            t = None
            if a.kind == "scalar":
                t = data.scalar[a.key]
            elif a.kind == "element":
                t = data.element[a.key]
            elif a.kind == "quadrature":
                t = data.quadrature[a.key]
            elif a.kind in ("point", "gradpoint"):
                t = data.point[a.key]
            elif a.kind == "fielddata":
                t = data.field[a.key].values
            if t is not None:
                dtype = torch.promote_types(dtype, t.dtype)
        if plan.linear:
            return torch.zeros(self._layout.n_dofs, dtype=dtype, device=self.device)
        values = []
        for beta, alpha in plan.passes:
            n_edges = self._pair(beta, alpha)[0]
            c = self._fields[beta].components * self._fields[alpha].components
            values.append(torch.zeros(n_edges * c, dtype=dtype, device=self.device))
        return self._matrix(plan, values, like)

    # ------------------------------------------------------------------ #
    # index tensors
    # ------------------------------------------------------------------ #
    def _pair_connectivity(self, beta: int, alpha: int, sides=None) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        r"""``{key: (rows [n, nb_beta], cols [n, nb_alpha])}``: the DOFs whose basis pairs make a block.

        One entry per connectivity (``build_edges`` takes several); the edge
        ids of the ``(item, i, j)`` slots are concatenated in the order of the
        keys. ``sides`` selects the sides of the two fields for an assembler
        whose items have two (interior facets).
        """
        raise NotImplementedError(f"{type(self).__name__}._pair_connectivity")

    def _pair(self, beta: int, alpha: int, sides=None) -> Tuple[int, str, str, str]:
        """``(n_edges, eids, rows, cols)`` of the block (test field ``beta``, trial field ``alpha``).

        Built on first use, outside inference mode, as non-persistent buffers
        on the assembler's device: the edge id of every ``(cell, i, j)`` slot
        and the global rows and columns of the block, components expanded.
        ``sides`` (default ``None``: the item itself) is part of the key.
        """
        key = (beta, alpha) if sides is None else (beta, alpha, tuple(sides))
        info = self._pairs.get(key)
        if info is not None:
            return info
        fb, fa = self._fields[beta], self._fields[alpha]
        Vb, Va = self._layout.space(fb.trial), self._layout.space(fa.trial)
        c_b, c_a = fb.components, fa.components
        with torch.inference_mode(False):
            if self._n_items:
                connectivity = self._pair_connectivity(beta, alpha, sides)
                edges, eids = build_edges(connectivity, shape=(Vb.n_dofs, Va.n_dofs))
                eids = torch.cat([eids[name] for name in connectivity]) if len(connectivity) > 1 \
                    else eids[next(iter(connectivity))]
            else:
                edges, eids = torch.zeros(2, 0, dtype=torch.long), torch.zeros(0, dtype=torch.long)
            n_edges = int(edges.shape[1])
            offsets = self._layout._offsets
            rows = offsets[fb.trial] + edges[0][:, None, None] * c_b + torch.arange(c_b)[None, :, None]
            cols = offsets[fa.trial] + edges[1][:, None, None] * c_a + torch.arange(c_a)[None, None, :]
            tag = f"{beta}_{alpha}" if sides is None else f"{beta}_{alpha}_{'_'.join(str(s) for s in sides)}"
            names = (f"_pair_{tag}_eids", f"_pair_{tag}_rows", f"_pair_{tag}_cols")
            device = self.device
            for name, t in zip(names, (eids, rows.expand(n_edges, c_b, c_a).reshape(-1),
                                       cols.expand(n_edges, c_b, c_a).reshape(-1))):
                self.register_buffer(name, t.to(device=device, dtype=torch.long).contiguous(), persistent=False)
        info = (n_edges,) + names
        self._pairs[key] = info
        return info

    def _pattern(self, pairs) -> Tuple[torch.Tensor, torch.Tensor]:
        """The global rows and columns of a set of executed pairs, in their order (cached)."""
        key = tuple(pairs)
        names = self._patterns.get(key)
        if names is None:
            infos = [self._pair(*pair) for pair in key]
            if len(infos) == 1:
                names = infos[0][2:]
            else:
                with torch.inference_mode(False):
                    rows = torch.cat([self._buffers[info[2]] for info in infos])
                    cols = torch.cat([self._buffers[info[3]] for info in infos])
                    n = len(self._patterns)
                    names = (f"_pattern_{n}_rows", f"_pattern_{n}_cols")
                    self.register_buffer(names[0], rows, persistent=False)
                    self.register_buffer(names[1], cols, persistent=False)
            self._patterns[key] = names
        return self._buffers[names[0]], self._buffers[names[1]]

    # ------------------------------------------------------------------ #
    # the bilinearity probe
    # ------------------------------------------------------------------ #
    def _probe(self, plan: _Plan, data: _Data) -> bool:
        r"""Check that the integrand is bilinear (linear for a vector form) at three points.

        At the first quadrature point of the first, a middle and the last
        item, with the data of that point:

        * every executed pair is additive in its trial and in its test
          arguments: ``f(a t1 + b t2, s1) = a f(t1, s1) + b f(t2, s1)`` and
          ``f(t1, a s1 + b s2) = a f(t1, s1) + b f(t1, s2)``, the arguments of
          every other field zero;
        * with every trial and test field drawn at once, the integrand equals
          the sum of the one-pair values ``f(t1, s1)`` of the executed pairs,
          so that a product of two trial or two test fields (``u * p * v``),
          which the one-hot extraction would drop, is caught.

        The draws are made on the CPU with a private generator, ``t2`` of the
        opposite sign of ``t1`` entry by entry, and reach the device in one
        transfer; the results come back in one transfer (:func:`_to_host`).
        With ``complex_basis`` the draws are complex (real and imaginary parts
        drawn alike, the real parts those of a real basis) and so are ``a``
        and ``b`` (:data:`PROBE_A_COMPLEX`, :data:`PROBE_B_COMPLEX`).

        Returns whether the verdict may be kept: ``False`` if an argument
        that is not a field (data, ``x``, ``n``) is zero at a probed point,
        since a zero coefficient hides a term it multiplies (``c * u * u *
        v`` passes at ``c = 0``). That test travels in the same transfer.
        """
        E = self._n_items
        cells = sorted({0, E // 2, E - 1})
        dtype, device = self._basis_dtype, self.device
        field_args = [a for a in plan.args if a.kind == "field"]
        shapes = [self._arg_shape(a.index, a.what) for a in field_args]
        sizes = [math.prod(shape) for shape in shapes]
        generator = torch.Generator(device="cpu").manual_seed(PROBE_SEED)

        def draw():
            first = torch.randn(len(cells), sum(sizes), generator=generator, dtype=torch.float64)
            second = -torch.sign(first) * torch.randn(len(cells), sum(sizes), generator=generator,
                                                      dtype=torch.float64).abs()
            return first, second

        first, second = draw()
        coefficients = (PROBE_A, PROBE_B)
        if self.complex_basis:
            first_imag, second_imag = draw()
            first, second = torch.complex(first, first_imag), torch.complex(second, second_imag)
            coefficients = (PROBE_A_COMPLEX, PROBE_B_COMPLEX)
        a_, b_ = coefficients
        trial_fields = {alpha for _, alpha in plan.passes if alpha is not None}
        test_fields = {beta for beta, _ in plan.passes}
        checks: List[Tuple[str, Optional[int], Optional[int], int, int]] = []    # kind, beta, alpha, cell, size
        values: List[torch.Tensor] = []
        zero = []                                    # per probed point and argument that is not a field
        with torch.no_grad():
            draws = torch.stack([first, second], 1).to(dtype=dtype, device=device)      # [cells, 2, sum(sizes)]
            zeros = {a.name: torch.zeros(shape, dtype=dtype, device=device) for a, shape in zip(field_args, shapes)}
            index = torch.tensor(cells, dtype=torch.long, device=device)
            _, args, _ = self._inputs(index, plan, data, None, with_fields=False)
            for position, cell in enumerate(cells):
                point = {}
                for a in plan.args:
                    if a.kind == "scalar":
                        point[a.name] = data.scalar[a.key]
                    elif a.kind != "field":
                        t, axes = args[a.name]
                        point[a.name] = t[position, 0] if _Q in axes else t[position]
                zero += [(t == 0).all() for t in point.values()]
                drawn = []
                for k in (0, 1):
                    row, offset, values_k = draws[position, k], 0, {}
                    for a, shape, size in zip(field_args, shapes, sizes):
                        values_k[a.name] = row[offset:offset + size].reshape(shape)
                        offset += size
                    drawn.append(values_k)
                d1, d2 = drawn
                mixed = {name: a_ * d1[name] + b_ * d2[name] for name in d1}

                def f(trial, test, trial_values, test_values, where):
                    arguments = dict(point)
                    for a in field_args:
                        if a.side == "trial" and a.index in trial:
                            arguments[a.name] = trial_values[a.name]
                        elif a.side == "test" and a.index in test:
                            arguments[a.name] = test_values[a.name]
                        else:
                            arguments[a.name] = zeros[a.name]
                    return self._scalar_result(self._call(plan, arguments), where)

                blocks = []
                for beta, alpha in plan.passes:
                    trial, test = (() if alpha is None else (alpha,)), (beta,)
                    where = self._where(plan, beta, alpha, cell)
                    f11 = f(trial, test, d1, d1, where)
                    blocks.append(f11)
                    if alpha is not None:
                        values += [f(trial, test, mixed, d1, where), f11, f(trial, test, d2, d1, where)]
                        checks.append(("trial", beta, alpha, cell, 3))
                    values += [f(trial, test, d1, mixed, where), f11, f(trial, test, d1, d2, where)]
                    checks.append(("test", beta, alpha, cell, 3))
                if len(plan.passes) > 1:
                    where = self._where(plan, None, None, cell)
                    values.append(f(trial_fields, test_fields, d1, d1, where))
                    values += blocks
                    checks.append(("cross", None, None, cell, 1 + len(blocks)))
            rest = [torch.stack(zero).any()] if zero else []
        rest = self._verdicts(plan, checks, values, coefficients, rest)
        return not (rest and rest[0] != 0)

    def _verdicts(self, plan: _Plan, checks, values: List[torch.Tensor], coefficients=(PROBE_A, PROBE_B),
                  rest: Optional[List[torch.Tensor]] = None) -> List[complex]:
        """Raise ``ValueError`` for the first failed check of :meth:`_probe` (one transfer of all values).

        ``coefficients`` are the probe's ``a`` and ``b``. ``rest`` (0-d
        tensors) travels in the same transfer and is returned on the host.
        """
        rest = [] if rest is None else list(rest)
        rtol = _probe_rtol({v.dtype for v in values} | {self.dtype})
        host = _to_host(values + rest)
        a_, b_ = coefficients
        position = 0
        for kind, beta, alpha, cell, size in checks:
            numbers_ = host[position:position + size]
            position += size
            where = self._where(plan, beta, alpha, cell)
            if kind == "cross":
                full, blocks = numbers_[0], numbers_[1:]
                total = sum(blocks)
                residual, scale = abs(full - total), abs(full) + sum(abs(b) for b in blocks)
                if not residual <= rtol * scale:
                    pairs = "two test fields (such as v * q)" if plan.linear else \
                        "two trial fields or of two test fields (such as u * p * v)"
                    raise ValueError(
                        f"the integrand is not {'linear' if plan.linear else 'bilinear'} across fields ({where}): "
                        f"with every field non-zero it gives {full:.6g}, but the sum of its executed blocks is "
                        f"{total:.6g}. A product of {pairs} is not "
                        f"{'linear' if plan.linear else 'bilinear'}, and the extraction of the blocks would drop it"
                    )
                continue
            combined, f1, f2 = numbers_
            expected = a_ * f1 + b_ * f2
            residual = abs(combined - expected)
            scale = abs(a_ * f1) + abs(b_ * f2) + abs(combined)
            if not residual <= rtol * scale:
                field = alpha if kind == "trial" else beta
                names = [a.name for a in plan.args if a.kind == "field" and a.side == kind and a.index == field]
                complex_note = ""
                if isinstance(a_, complex):
                    complex_note = ("; with complex_basis the values and a, b are complex, so a conjugate, a real or "
                                    "an imaginary part of a basis value (v.conj(), v.real, v.imag) is not linear "
                                    "either: the assembled forms are bilinear, never conjugated (the basis "
                                    "functions are real)")
                raise ValueError(
                    f"the integrand is not linear in the {kind} arguments {names} ({where}): with random values "
                    f"t1, t2 and a = {a_}, b = {b_}, f(a t1 + b t2) = {combined:.6g} but "
                    f"a f(t1) + b f(t2) = {expected:.6g}. The form must be linear in the trial and in the test "
                    f"arguments (terms such as u * u * v, abs(u) * v or u * v + v are not){complex_note}"
                )
        return host[position:]

    def _where(self, plan: _Plan, beta: Optional[int], alpha: Optional[int], cell: int) -> str:
        if beta is None:
            block = "all fields at once"
        elif alpha is None:
            block = f"the test field {self._fields[beta].trial!r}"
        else:
            block = f"the block (test {self._fields[beta].test!r}, trial {self._fields[alpha].trial!r})"
        form = "linear form" if plan.linear else "bilinear form"
        return f"{form}, {block}, first quadrature point of {self._ITEM} {cell}"

    @staticmethod
    def _scalar_result(value, where: str):
        if not isinstance(value, torch.Tensor) or value.dim() != 0:
            got = f"shape {list(value.shape)}" if isinstance(value, torch.Tensor) else type(value).__name__
            raise ValueError(f"the integrand must return a 0-d tensor, got {got} ({where})")
        return value


# ---------------------------------------------------------------------------
# the assembler over cells
# ---------------------------------------------------------------------------
class SpaceAssembler(_SpaceFormAssembler):
    r"""Assemble bilinear and linear forms over function spaces (experimental).

    Declare the fields in the class attribute ``fields`` (a non-empty list of
    :class:`SpaceField`), write the scalar integrand of the bilinear form in
    :meth:`forward` and that of the linear form in :meth:`forward_vector`
    (or pass ``func=``), and build with :meth:`from_spaces`. ``forward``
    describes one quadrature point and one pair of basis functions; it is
    evaluated under nested :func:`torch.vmap` over cells, points, test and
    trial basis functions and components, so it must be pure tensor code (no
    NumPy, no Python branching on tensor values, no ``.item()``).

    Arguments of ``forward``, dispatched by name, for a field with names
    ``u`` / ``v`` on a space ``V`` (``d = V.derivative``):

    * ``u``, ``v``: ``V.value_shape``, or ``[c]`` with ``components = c``;
    * ``d + "u"``, ``d + "v"`` (``gradu``, ``curlE``, ``divq``):
      ``V.derivative_shape``, or ``[c, D]`` (component, then direction);
    * ``x``: the physical point ``[D]``;
    * a ``scalar_data`` key: the value itself (a number or a tensor of any
      shape);
    * an ``element_data`` key: ``t[e]`` of ``t [E, ...]``;
    * a ``quadrature_data`` key: ``t[e, q]`` of ``t [E, Q, ...]``, given at
      the points :attr:`x`;
    * a ``point_data`` key ``k``: the values ``[n_points, *S]`` at the mesh
      nodes interpolated with the geometry basis, ``[*S]``; ``"grad" + k``
      its gradient ``[*S, D]`` (``gradx`` is not available);
    * a ``field_data`` key ``w``: ``(W, w)`` gives ``W.value_shape`` and
      ``W.derivative + "w"``; ``(name, values)`` of a declared field gives the
      shapes of that field.

    Any other name raises :class:`ValueError`.

    Attributes
    ----------
    fields : list of SpaceField
        Class attribute, the declaration.
    complex_basis : bool
        Class attribute. ``False`` (default): basis values and derivatives,
        the zeros of inactive fields and the identity rows of fields with
        components reach the integrand real, in the assembler's precision.
        ``True``: in its complex dtype, so that ``F @ (eps @ E)`` works with a
        complex ``eps``; the bilinearity probe then draws complex values, so
        an integrand that conjugates a basis value is rejected.
    always_probe : bool
        Class attribute, also settable on an assembler. ``False`` (default):
        the verdict of the bilinearity probe is kept (see :meth:`__call__`).
        ``True``: every call probes, for debugging an integrand whose
        linearity depends on state the verdict cannot see.
    quadrature_order : int
        Exactness degree of the cell rule.
    n_quadrature : int
        Points per cell ``Q``.
    x : torch.Tensor
        ``[E, Q, D]`` physical quadrature points.
    JxW : torch.Tensor
        ``[E, Q]`` quadrature weights times ``|det J|``.
    dtype, device
        Those of the points; ``dtype`` is the assembler's precision.
    layout : SpaceLayout
        The global DOF numbering.
    mesh : tensormesh.Mesh
        The mesh of the spaces (not a submodule: moving or casting the
        assembler leaves it untouched).

    Notes
    -----
    *Matrix.* ``N = asm.layout.n_dofs``. The pair (test field, trial field)
    is executed when the integrand takes an argument of both; its block is
    computed with one-hot basis functions of these two fields and zeros for
    every other field, and stored even where its values are zero. Executed
    pairs are ordered by test, then trial field in the order of ``fields``,
    and the row and column tensors of every set of executed pairs are built
    once (lazily, outside inference mode) and reused, so repeated calls with
    the same executed pairs return matrices with the same
    ``layout_signature``, also across chunk sizes, dtypes of the data and
    ``func=``, and a :class:`~tensormesh.Condenser` built on the first one
    accepts the others. A move to another device moves them (and changes the
    signature); casts keep them.

    *Dtypes.* Data tensors are converted to the assembler's precision,
    keeping whether they are real or complex (boolean element, quadrature and
    scalar data stay boolean); Python numbers become tensors of that
    precision. The result has the dtype the integrand returns.

    *Memory.* Every chunk materialises the mapped basis tables ``[E', Q, nb,
    ...]`` of the fields it uses and the integrand values ``[E', Q, nb_test,
    nb_trial, ...]`` of each executed pair; the default ``batch_size=-1``
    (all cells at once) suits small meshes only. With ``batch_size`` set,
    nothing of the size of the whole mesh times ``[Q, D, D]`` is formed.

    *State.* The assembler has one geometry: :meth:`update_points` gives it to
    every evaluator, and after ``load_state_dict`` every evaluator is at the
    loaded points. A load writes the loaded points into a tensor of the
    assembler's own (or adopts the loaded tensor with ``assign=True``), never
    into ``mesh.points``, a tensor given to :meth:`update_points` or points
    shared with another assembler. ``state_dict()`` holds the evaluators of
    the declared fields only, and the index tensors are not part of it.

    *Known limits.* The assembler keeps one evaluator per distinct
    ``field_data`` space object for its lifetime, so reuse the space object
    in a loop rather than building a new one per call. With points that
    require grad nothing geometric is cached, and each space rebuilds the
    Jacobians of the cells it evaluates.

    Examples
    --------
    .. code-block:: python

        class Darcy(SpaceAssembler):              # mixed Poisson, RT x DG0
            fields = [SpaceField(trial="u", test="v"), SpaceField(trial="p", test="q")]

            def forward(self, u, v, divu, divv, p, q):
                return u @ v - p * divv - q * divu

            def forward_vector(self, q, f):
                return -f * q

        asm = Darcy.from_spaces({"u": FunctionSpace(mesh, "RT", 1), "p": FunctionSpace(mesh, "DG", 0)})
        K = asm()
        b = asm.assemble_vector(quadrature_data={"f": f(asm.x)})
        u, p = asm.layout.split(K.solve(b)).values()
    """

    fields: List[SpaceField] = []
    complex_basis: bool = False
    always_probe: bool = False

    __autodoc__ = ["__call__", "assemble_vector", "forward", "forward_vector", "__post_init__", "from_spaces",
                   "update_points", "layout"]

    def __init__(self, spaces, quadrature_order: Optional[int] = None, *args, **kwargs):
        super().__init__()
        fields, layout, quadrature_order = self._declare(spaces, quadrature_order)
        self._init_forms(fields, layout, quadrature_order)
        self._n_cells = self._n_items = int(self._space_refs[0].cell_dofs.shape[0])
        self.__post_init__(*args, **kwargs)

    @classmethod
    def from_spaces(cls, spaces, quadrature_order: Optional[int] = None, *args, **kwargs):
        r"""Build the assembler on function spaces.

        Parameters
        ----------
        spaces : Mapping[str, FunctionSpace]
            The space of every field, keyed by the field's **trial** name;
            all on the same mesh object.
        quadrature_order : int, optional
            Exactness degree of the cell rule (``Element.get_quadrature``).
            Default: the lowest order ``>= max(1, 2 * max degree)`` over the
            spaces whose rule has only positive weights, enough for
            constant-coefficient mass and stiffness products on straight
            cells; coefficients, nonlinear data and curved cells may need
            more. The rules of orders 3 and 4 on tetrahedra and of orders 3
            and 7 on triangles have a negative weight, with which the mass
            matrix of a positive but varying coefficient can be indefinite;
            the default skips them (degree 2 on tetrahedra: order 5 with 15
            points, not 4 with 11). A given order is used as given.
        *args, **kwargs
            Passed to :meth:`__post_init__`.

        Raises
        ------
        ValueError
            For an invalid declaration, unknown or missing keys in
            ``spaces``, spaces on different meshes, ``components > 1`` on a
            space that is not scalar with the identity mapping, or an
            invalid ``quadrature_order``.
        """
        return cls(spaces, quadrature_order, *args, **kwargs)

    def __post_init__(self):
        r"""Override to store parameters; receives the extra arguments of :meth:`from_spaces`."""

    @_placeholder
    def forward(self, *args, **kwargs):
        r"""Scalar integrand of the bilinear form at one quadrature point, for one basis pair.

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
    def x(self) -> torch.Tensor:
        """``[E, Q, D]`` physical quadrature points (``quadrature_data`` is given there)."""
        return self._evaluators[0].x

    @property
    def JxW(self) -> torch.Tensor:
        """``[E, Q]`` quadrature weights times ``|det J|``."""
        return self._evaluators[0].JxW

    def _make_evaluator(self, space: FunctionSpace):
        return space.evaluator(self.quadrature_order)

    # ------------------------------------------------------------------ #
    # public calls
    # ------------------------------------------------------------------ #
    def __call__(self, points: Optional[torch.Tensor] = None, func: Optional[Callable] = None, *,
                 scalar_data: Optional[Mapping] = None, element_data: Optional[Mapping] = None,
                 quadrature_data: Optional[Mapping] = None, point_data: Optional[Mapping] = None,
                 field_data: Optional[Mapping] = None, batch_size: int = -1) -> SparseMatrix:
        r"""Assemble the bilinear form into the global sparse matrix ``[N, N]``.

        Parameters
        ----------
        points : torch.Tensor, optional
            New mesh points ``[n_points, D]``, same topology:
            ``asm(points=p)`` is ``asm.update_points(p)`` followed by the
            assembly, so the new geometry stays. The result is differentiable
            with respect to them.
        func : Callable, optional
            Another integrand with the same fields, in place of
            :meth:`forward`.
        scalar_data : Mapping[str, numbers.Number or torch.Tensor], optional
            Values passed unchanged to every point.
        element_data : Mapping[str, torch.Tensor], optional
            ``[E, ...]`` per cell.
        quadrature_data : Mapping[str, torch.Tensor], optional
            ``[E, Q, ...]`` at the points :attr:`x`.
        point_data : Mapping[str, torch.Tensor], optional
            ``[n_points, ...]`` at the mesh nodes, interpolated with the
            geometry basis; ``"grad" + key`` is the gradient.
        field_data : Mapping[str, tuple], optional
            ``{key: (W, w)}``, a :class:`FunctionSpace` ``W`` on the same mesh
            and a DOF vector ``w`` ``[W.n_dofs]``, or ``{key: (name, values)}``
            with the trial name of a declared field (values ``[V.n_dofs]``, or
            ``[V.n_dofs, c]`` with components). ``key`` and ``d + key`` (``d``
            the space's derivative) become arguments.
        batch_size : int, optional
            Cells per chunk; ``-1`` (default) all cells at once.

        Returns
        -------
        SparseMatrix
            ``[N, N]`` with ``N = asm.layout.n_dofs``, in the dtype the
            integrand returns; empty on a mesh without cells.

        Raises
        ------
        ValueError
            For an unknown argument name, a derivative the space does not
            have, colliding data keys, data of the wrong shape, an integrand
            without a trial or without a test argument, an integrand that
            does not return a 0-d tensor or is not bilinear, an invalid
            ``batch_size``.
        KeyError
            For an unknown field name in ``field_data``.

        Notes
        -----
        Bilinearity is probed without autograd and with a random generator of
        its own, at the first quadrature point of the first, a middle and the
        last cell. For every executed pair, random values ``t1, t2`` of the
        trial arguments and ``s1, s2`` of the test arguments (in the dtype the
        integrand receives, ``t2`` of the opposite sign of ``t1`` entry by
        entry) must give ``f(a t1 + b t2, s1) = a f(t1, s1) + b f(t2, s1)``
        and the same in the test arguments, with ``a = 0.7``, ``b = -1.3``;
        and with all fields non-zero at once the integrand must equal the sum
        of its executed blocks. With ``complex_basis`` the values are complex
        (real and imaginary parts drawn alike) and so are ``a = 0.7 + 0.4i``
        and ``b = -1.3 + 0.9i``, so that ``u * v.conj()``, ``u.real * v`` or
        ``abs(u) * v`` fail: the forms are bilinear, never conjugated. The
        tolerance is ``1e-6`` of the terms (``1e-3`` in single, ``1e-1`` in
        half precision), a residual of exactly zero always passing. The probe
        catches ``u * u * v``, ``abs(u) * v``, ``u * v + v`` or a product of
        two trial fields ``u * p * v``; it does not prove bilinearity
        everywhere, and it sees the data at the probed points only.

        The verdict is kept, so that later calls skip the probe and its
        device synchronisation: an integrand that passed is not probed again
        for the same kind of form, ``asm.dtype`` and ``complex_basis``. The
        integrand is identified by its code object, the values its closure
        captures (numbers, strings and tuples of them by value, any other
        object by identity) and, for a bound method, the object it is bound
        to; a callable without code object by itself. Two closures of one
        factory with different captured values are therefore probed each. A
        verdict is not kept when an argument that is not a field (data,
        ``x``) is zero at a probed point, since a zero coefficient hides the
        term it multiplies (``u * v + c * u * u * v`` passes at ``c = 0``):
        later calls probe again until one passes with non-zero values. An
        integrand that failed fails again on every call. The verdict does not
        see a non-zero value at which a form happens to be bilinear (an
        exponent of 1, a blend weight of 1), attributes of the bound object,
        globals, nor objects captured by identity and changed in place: set
        ``always_probe = True`` to probe on every call while debugging such an
        integrand. At most :data:`PROBE_CACHE_SIZE` (64) verdicts are kept;
        the cache is emptied when it is full.
        """
        return self._assemble(False, points, func, scalar_data, element_data, quadrature_data, point_data,
                              field_data, batch_size)

    def assemble_vector(self, points: Optional[torch.Tensor] = None, func: Optional[Callable] = None, *,
                        scalar_data: Optional[Mapping] = None, element_data: Optional[Mapping] = None,
                        quadrature_data: Optional[Mapping] = None, point_data: Optional[Mapping] = None,
                        field_data: Optional[Mapping] = None, batch_size: int = -1) -> torch.Tensor:
        r"""Assemble the linear form into the global vector ``[N]``.

        The integrand (:meth:`forward_vector` or ``func=``) takes test
        arguments and data only; it is evaluated with one-hot test functions
        of every field whose test arguments it takes, and zeros for the
        others, and probed for linearity like the bilinear form. Fields it
        does not use get a zero segment. Arguments as in :meth:`__call__`.

        Returns
        -------
        torch.Tensor
            ``[N]``, in the dtype the integrand returns; zero on a mesh
            without cells.

        Raises
        ------
        ValueError
            As :meth:`__call__`, and for a trial argument or no test argument.
        KeyError
            For an unknown field name in ``field_data``.
        """
        return self._assemble(True, points, func, scalar_data, element_data, quadrature_data, point_data,
                              field_data, batch_size)

    # ------------------------------------------------------------------ #
    # inputs of a set of cells
    # ------------------------------------------------------------------ #
    def _geometry(self, cells, need_x: bool, need_K: bool):
        """``(JxW, x, geometry)`` of ``cells`` (``None``: all, through the evaluator's cache)."""
        first = self._evaluators[0]
        if cells is None:
            return first.JxW, (first.x if need_x else None), (first._geometry() if need_K else None)
        geo = first._geometry(cells)                        # cells only: the cache is read, never written
        work = first._working()
        jxw = work["w"] * geo.det.abs()
        x = None
        if need_x:
            x = torch.einsum("qb,ebd->eqd", work["N"], first.points[first.elements[cells]])
        return jxw, x, geo

    def _geometry_inputs(self, cells, plan: _Plan, data: _Data):
        need_x = any(a.kind == "x" for a in plan.args)
        need_K = any(a.kind == "gradpoint" for a in plan.args)
        jxw, x, geo = self._geometry(cells, need_x, need_K)
        frame = {"x": x} if need_x else {}
        args: Dict[str, Tuple[torch.Tensor, Tuple[int, ...]]] = {}
        if not any(a.kind in ("point", "gradpoint") for a in plan.args):
            return jxw, frame, args
        first = self._evaluators[0]
        work = first._working()
        n_q = self.n_quadrature
        elements = first.elements if cells is None else first.elements[cells]
        points_coef: Dict[str, torch.Tensor] = {}
        gradient_table = None
        for a in plan.args:
            if a.kind not in ("point", "gradpoint"):
                continue
            coef = points_coef.get(a.key)
            if coef is None:
                coef = points_coef[a.key] = data.point[a.key][elements]      # [E', n_geom, *S]
            if a.kind == "point":
                N = work["N"].to(coef.dtype)
                args[a.name] = (torch.einsum("qb,eb...->eq...", N, coef), (_E, _Q))
            else:
                if gradient_table is None:                                   # [E', Q', n_geom, D]
                    gradient_table = torch.einsum("eqij,qjb->eqbi", geo.K, work["dN"])
                grad = torch.einsum("eqbd,eb...->eq...d", gradient_table.to(coef.dtype), coef)
                if grad.shape[1] != n_q:                                     # affine: one point per cell
                    grad = grad.expand((grad.shape[0], n_q) + tuple(grad.shape[2:]))
                args[a.name] = (grad, (_E, _Q))
        return jxw, frame, args

    def _tables(self, cells, needs: Dict[int, List[bool]]) -> Dict[int, Dict[str, Tuple[torch.Tensor, bool]]]:
        """Mapped basis tables per evaluator slot: ``{"value": (t, has_cells), "deriv": (t, True)}``."""
        out = {}
        for slot, (need_value, need_deriv) in needs.items():
            evaluator, V = self._evaluators[slot], self._space_refs[slot]
            entry = {}
            shared = V.frame == "mesh" and V.mapping == "identity"     # the same value table in every cell
            if need_value and shared:
                entry["value"] = (evaluator._working()["value"][0], False)
            if need_deriv or (need_value and not shared):
                tables = evaluator.basis(cells, derivative=need_deriv)
                if need_value and not shared:
                    entry["value"] = (tables["value"], True)
                if need_deriv:
                    entry["deriv"] = (tables[V.derivative], True)
            out[slot] = entry
        return out

    def _local_dofs(self, slot: int, cells) -> torch.Tensor:
        evaluator = self._evaluators[slot]
        return evaluator.cell_dofs if cells is None else evaluator.cell_dofs[cells]

    def _pair_connectivity(self, beta: int, alpha: int, sides=None) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        Vb = self._layout.space(self._fields[beta].trial)
        Va = self._layout.space(self._fields[alpha].trial)
        return {Vb.element_type: (Vb.cell_dofs, Va.cell_dofs)}
