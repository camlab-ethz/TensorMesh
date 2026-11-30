r"""Wave ports of H(curl) problems (experimental).

A wave port is a cross-section of a waveguide, a set of boundary facets,
through which one mode enters and leaves the computational domain. With the
time convention ``e^{+iωt}``, a port ``p`` with the real transverse mode
profile ``e_p``, the coefficient ``γ_p`` of that mode and the incident
amplitude ``a_p`` adds the term ``γ_p ∮ (n × E) · (n × F)`` to the matrix of
the time-harmonic Maxwell problem and ``2 γ_p a_p ∮ (n × e_p) · (n × F)`` to
its right-hand side (see :mod:`tensormesh.space.forms` for the whole weak
form). The field it leaves on the port has the modal amplitude
``∮ (n × E) · (n × e_p) / ∮ |n × e_p|²``: the incident plus the reflected
amplitude on the driven port, the transmitted amplitude on the others.

:class:`WavePort` holds these integrals for one port, on the spaces and the
numbering of a volume assembler, and :func:`rectangular_te` gives the
``TE_mn`` profiles of a rectangular cross-section:

.. code-block:: python

    import math
    from tensormesh import Condenser
    from tensormesh.space import (CurlCurl, FunctionSpace, TimeHarmonicMaxwell, VectorMass, WavePort,
                                  rectangular_te)

    V = FunctionSpace(mesh, "N1curl", 1)
    vol = TimeHarmonicMaxwell.from_spaces({"E": V})
    S = vol(func=CurlCurl.forward, scalar_data={"nu": 1.0})
    M = vol(func=VectorMass.forward, element_data={"c": eps_r})
    mode, kc = rectangular_te(1, 0, corner=(0, 0, 0), u=(a, 0, 0), v=(0, b, 0))
    p1, p2 = WavePort(vol, "port1", mode), WavePort(vol, "port2", mode)
    T = p1.operator(like=S) + p2.operator(like=S)
    cond = Condenser(vol.layout.boundary_mask("E", selector="pec"))
    for k0 in sweep:
        gamma = 1j * math.sqrt(k0 ** 2 - kc ** 2)          # TE mode in vacuum at the ports
        A_, b_ = cond(S - k0 ** 2 * M + gamma * T, p1.source(gamma))
        E = cond.recover(A_.solve(b_, method="lu"))
        S11, S21 = p1.amplitude(E) - 1, p2.amplitude(E)

**Experimental:** not part of the API reference yet; the interface may still
change.
"""
import inspect
import math
import numbers
from typing import Callable, Optional, Tuple

import numpy as np
import torch

from ..sparse import SparseMatrix
from .assembler import SpaceAssembler, SpaceField, _complex_of, _python_number
from .facet_assembler import SpaceFacetAssembler
from .forms import tangential

__all__ = ["WavePort", "rectangular_te"]

#: bases of the names the private forms of a port use; extended with ``_`` while they collide
_TEST_NAME, _PROFILE_NAME = "_port_test", "_port_profile"

#: relative tolerance of the orthogonality of the edge vectors in :func:`rectangular_te`
ORTHOGONALITY_RTOL = 1e-6


def _fresh(base: str, taken) -> str:
    """``base`` with ``_`` appended until it is not in ``taken``."""
    name = base
    while name in taken:
        name += "_"
    return name


def _keyword_signature(*names: str) -> inspect.Signature:
    return inspect.Signature([inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY) for name in names])


def _operator_integrand(trial: str, test: str) -> Callable:
    r"""``(n × E) · (n × F)`` with ``E`` and ``F`` named ``trial`` and ``test`` (dispatch by name).

    The integrand receives its arguments as keywords, named by its
    ``__signature__``. Every integrand made here shares one code object,
    which keys the verdict of the bilinearity probe; they differ only in the
    names, so the verdict holds for all of them.
    """
    def integrand(**arguments):
        n = arguments["n"]
        return (tangential(n, arguments[trial]) * tangential(n, arguments[test])).sum()
    integrand.__signature__ = _keyword_signature(trial, test, "n")
    return integrand


def _vector_integrand(test: str, profile: str) -> Callable:
    r"""``(n × e) · (n × F)`` with ``F`` named ``test`` and the profile ``e`` the data key ``profile``."""
    def integrand(**arguments):
        n = arguments["n"]
        return (tangential(n, arguments[profile]) * tangential(n, arguments[test])).sum()
    integrand.__signature__ = _keyword_signature(test, "n", profile)
    return integrand


class WavePort:
    r"""A single-mode wave port on a set of boundary facets (experimental).

    The port holds, on the spaces and the global numbering of ``asm``, the
    integrals of one port of a time-harmonic H(curl) problem with the real
    transverse mode profile ``e`` (``n`` the unit outward normal, ``F`` the
    test function of the port's field, ``E`` a field):

    * the operator ``T = ∮ (n × E) · (n × F)``, a real
      :class:`~tensormesh.sparse.SparseMatrix` ``[N, N]`` (:meth:`operator`),
      and ``γ T`` (:meth:`matrix`), the absorbing term of the mode;
    * the vector ``c = ∮ (n × e) · (n × F)`` ``[N]`` (:attr:`vector`) and the
      norm ``m = ∮ |n × e|²`` (:attr:`norm`), real;
    * the source ``2 γ a c`` of the incident amplitude ``a`` (:meth:`source`)
      and the modal amplitude ``(E @ c) / m`` of a solution (:meth:`amplitude`).

    Only the tangential part of the profile enters: ``e`` and ``e + s n``
    give the same vector, norm, source and amplitude.

    Time convention ``e^{+iωt}``: the incident mode enters the domain as
    ``e^{-iβζ}``, ``ζ`` the distance from the port, and a passive lossy
    material has ``Im εr < 0``. The port term ``γ T`` absorbs power when
    ``Im γ > 0``, as for a propagating mode (``γ = iβ / μr`` with ``β > 0``
    for ``TE``); an evanescent mode has a real ``γ`` and carries none.

    Parameters
    ----------
    asm : SpaceAssembler or SpaceFacetAssembler
        The assembler whose spaces, numbering, device, precision and current
        points the port takes, with any number of fields.
    facets : None, str, torch.Tensor or sequence
        The port's facets, a selector as in
        :meth:`SpaceFacetAssembler.from_spaces`: the name of a side set, a
        boolean mask, facet ids, or ``None`` (every boundary facet).
        Boundary facets only.
    mode : callable or torch.Tensor
        The real transverse profile ``e``: a callable ``x [..., D] → e [...,
        D]``, evaluated at :attr:`x` (``[F, Qf, D]``, in the port's dtype and
        on its device) and returning a real floating tensor of the same shape
        (converted to the port's device and precision), or a real floating
        tensor ``[F, Qf, D]`` at the points :attr:`x` (converted likewise).
    field : str, optional
        The trial name of the field the port acts on, an H(curl) field
        (value shape ``[D]``, derivative ``curl``, ``components = 1``). May be
        omitted when ``asm`` has exactly one field.
    quadrature_order : int, optional
        Exactness degree of the facet rule. Default: that of
        :meth:`SpaceFacetAssembler.from_assembler` on the spaces of ``asm``,
        ``max(1, 2 * max degree)`` over its fields; not the order of ``asm``.

    Attributes
    ----------
    vector : torch.Tensor
        ``[N]``, ``∮ (n × e) · (n × F)``, zero outside the port's field.
    norm : torch.Tensor
        0-d, ``∮ |n × e|²``.
    field : str
        Trial name of the port's field.
    n_dofs : int
        ``N = asm.layout.n_dofs``, all fields: the size of :attr:`vector`
        and of the matrices, and the trailing size of ``E`` in
        :meth:`amplitude`.
    facets, x, normal, FxW, quadrature_order
        Of the port's facets, as in :class:`SpaceFacetAssembler`: ``[F]``
        facet ids, ``[F, Qf, D]`` points, ``[F, Qf, D]`` unit outward
        normals, ``[F, Qf]`` weights.
    dtype, device
        The port's precision (the real dtype of its points) and device.

    Raises
    ------
    TypeError
        If ``asm`` is not a :class:`SpaceAssembler` or
        :class:`SpaceFacetAssembler`; for a complex or otherwise not real
        floating profile.
    ValueError
        If ``field`` is omitted and ``asm`` has several fields; for a field
        that is not H(curl) (value shape, derivative, components); for a
        field of ``asm`` with the trial name ``n``, which the facet assembler
        reserves for the normal (test names are free); for a profile of the
        wrong shape or whose tangential part vanishes (``norm`` zero to
        round-off); and as :meth:`SpaceFacetAssembler.from_assembler` (an
        interior facet, an invalid ``quadrature_order``).
    KeyError
        For an unknown ``field``, or an unknown side set.

    Notes
    -----
    *Construction.* The port builds a private
    :class:`SpaceFacetAssembler` through :meth:`~SpaceFacetAssembler.from_assembler`:
    it declares the trial names and components of every field of ``asm``,
    so that it numbers like ``asm``, with test names and a data key of its
    own, so that any valid names of ``asm`` work (``e``, ``f``, ``g``,
    ``gamma``, a test name ``n``). It takes the device, the precision and the
    current points of ``asm`` at construction and does not follow later
    casts, moves or :meth:`update_points` of ``asm``: build a new port, or
    call :meth:`update_points`. The port itself is a plain object, not a
    :class:`torch.nn.Module`, and it cannot be pickled (its private
    assembler is an instance of a class made for the port, and its
    integrands are closures): rebuild it from its arguments instead. The
    profiles of :func:`rectangular_te` pickle.

    *Limits.* The condition is exact for the one mode whose ``γ`` is used.
    Another mode ``k`` arriving at the port is reflected with ``R_k = (γ_k -
    γ) / (γ_k + γ)``, of modulus 1 for an evanescent mode, so a
    discontinuity that converts modes must sit far enough from the port for
    its evanescent fields to decay (``e^{-2 α_k d}`` over the round trip).
    A dielectric section can also trap a higher mode that is below cut-off
    outside it. On a discrete mesh the condition absorbs the continuous
    mode; the part of the discrete trace orthogonal to it is absorbed as
    well, so ``|S11|² + |S21|² <= 1`` without loss and tends to 1.

    *S-parameters.* With incident amplitude ``a_p`` at port ``p`` only,
    ``S_pp = p.amplitude(E) / a_p - 1``, and ``S_qp = q.amplitude(E) / a_p``
    when the two ports carry the same mode with the same normalisation,
    orientation and ``γ`` (two cross-sections of one guide with the same
    ``mode`` function). For lossless propagating ports (``Re γ = 0``,
    ``Im γ > 0``) in general, ``S_qp = sqrt(Im(γ_q) m_q / (Im(γ_p) m_p))
    q.amplitude(E) / a_p``, with the sign following the relative
    orientation of the two profiles. The port returns amplitudes, not
    S-parameters.

    *Gradients.* :attr:`vector` and :attr:`norm` are computed at
    construction and by :meth:`update_points`; with points that require grad
    they come from one evaluation and may share a graph, so call
    ``update_points(points)`` again (or keep the graph) before a second
    backward. :meth:`operator` is assembled at every call, differentiable
    in the points; :meth:`matrix`, :meth:`source` and :meth:`amplitude`
    carry the gradients of their arguments.

    Examples
    --------
    .. code-block:: python

        mode, kc = rectangular_te(1, 0, corner=(0, 0, 0), u=(a, 0, 0), v=(0, b, 0))
        port = WavePort(vol, "port1", mode)
        T = port.operator(like=S)                       # real, on the row and column tensors of S
        gamma = 1j * math.sqrt(k0 ** 2 - kc ** 2)
        A = S - k0 ** 2 * M + gamma * T                 # or + port.matrix(gamma, like=S)
        b = port.source(gamma)                          # incident amplitude 1
        ...
        S11 = port.amplitude(E) - 1
    """

    def __init__(self, asm, facets, mode, *, field: Optional[str] = None,
                 quadrature_order: Optional[int] = None):
        if not isinstance(asm, (SpaceAssembler, SpaceFacetAssembler)):
            raise TypeError(f"WavePort needs a SpaceAssembler or a SpaceFacetAssembler, got {type(asm).__name__}")
        layout = asm.layout
        names = layout.names
        if field is None:
            if len(names) != 1:
                raise ValueError(f"the assembler has the fields {names}; name the port's field with field=")
            field = names[0]
        declared = layout.field(field)                       # KeyError for an unknown field
        V = layout.space(field)
        if declared.components != 1 or tuple(V.value_shape) != (V.dim,) or V.derivative != "curl":
            raise ValueError(f"the port's field {field!r} must be an H(curl) field (value shape [D], derivative "
                             f"'curl', components = 1), got {V!r} with components = {declared.components}")
        if "n" in names:
            raise ValueError("a field of the assembler has the trial name 'n', which the facet assembler of the "
                             "port reserves for the unit outward normal; rename the field (test names are free)")
        # the private forms: the trial names and components of asm (from_assembler matches them), test
        # names and a data key that collide with none of its names
        taken = set(names)
        tests = []
        for k in range(len(names)):
            tests.append(_fresh(f"{_TEST_NAME}{k}", taken))
            taken.add(tests[-1])
        profile = _fresh(_PROFILE_NAME, taken)
        fields = [SpaceField(trial=name, test=test, components=layout.field(name).components)
                  for name, test in zip(names, tests)]
        forms = type("WavePortForms", (SpaceFacetAssembler,), {"fields": fields, "__module__": __name__})
        self._asm = forms.from_assembler(asm, facets, quadrature_order)
        # [F, Qf, D] of port.x from static quantities: reading x for its shape would evaluate the
        # geometry again when the points require grad (nothing is cached then)
        self._shape = (int(self._asm.facets.shape[0]), int(self._asm.n_quadrature), int(V.dim))
        self._field = field
        self._profile = profile
        test = tests[names.index(field)]
        self._operator_form = _operator_integrand(field, test)
        self._vector_form = _vector_integrand(test, profile)
        if callable(mode):
            self._mode_fn, self._mode_tensor = mode, None
        else:
            self._mode_fn, self._mode_tensor = None, self._check_profile(mode, "mode")
        self._vector: Optional[torch.Tensor] = None
        self._norm: Optional[torch.Tensor] = None
        self._evaluate()

    # ------------------------------------------------------------------ #
    # the profile, the vector and the norm
    # ------------------------------------------------------------------ #
    def _check_profile(self, value, what: str) -> torch.Tensor:
        """``value`` as a real floating tensor ``[F, Qf, D]`` (not yet converted)."""
        if not isinstance(value, torch.Tensor):
            try:
                value = torch.as_tensor(np.asarray(value))
            except Exception:
                raise TypeError(f"{what} must be a callable or a real floating tensor [F, Qf, D], got "
                                f"{type(value).__name__}") from None
        if not value.is_floating_point():
            raise TypeError(f"{what} must be a real floating tensor (the transverse profile of the mode is real), "
                            f"got {value.dtype}")
        if tuple(value.shape) != self._shape:
            raise ValueError(f"{what} must have the shape [F, Qf, D] = {list(self._shape)} of port.x, got "
                             f"{list(value.shape)}")
        return value

    def _evaluate(self) -> None:
        """The profile at the current points, then :attr:`vector` and :attr:`norm` (stored only if valid).

        The points, the weights and the normals are each evaluated once (with
        points that require grad nothing geometric is cached, and every read
        of ``x``, ``FxW`` or ``normal`` would compute it again).
        """
        asm = self._asm
        if self._shape[0] == 0:
            raise ValueError("the port selects no facets: its profile has no tangential part to drive it with")
        if self._mode_fn is not None:
            profile = self._check_profile(self._mode_fn(asm.x), "the profile returned by mode")
        else:
            profile = self._mode_tensor
        profile = profile.to(device=asm.device, dtype=asm.dtype)
        weights, normal, _ = asm._evaluators[0]._frame()                 # FxW and the normals together
        tangent = tangential(normal, profile)
        square = tangent * tangent if tangent.dim() == weights.dim() else (tangent * tangent).sum(-1)
        norm = (weights * square).sum()
        # the tangential part must not vanish: zero to round-off relative to the whole profile
        scale = (weights.abs() * (profile * profile).sum(-1)).sum()
        if not bool(norm.detach().abs() > torch.finfo(norm.dtype).eps * scale.detach()):
            raise ValueError(f"the tangential part of the mode profile vanishes on the port's facets "
                             f"(norm = {float(norm):.3e}); a profile normal to the port, or zero, cannot drive it")
        vector = asm.assemble_vector(func=self._vector_form, quadrature_data={self._profile: profile})
        self._vector, self._norm = vector, norm

    # ------------------------------------------------------------------ #
    # state
    # ------------------------------------------------------------------ #
    @property
    def vector(self) -> torch.Tensor:
        """``[N]``: ``∮ (n × e) · (n × F)``, real, in the port's precision and on its device."""
        return self._vector

    @property
    def norm(self) -> torch.Tensor:
        """0-d: ``∮ |n × e|²``, real, in the port's precision and on its device."""
        return self._norm

    @property
    def field(self) -> str:
        """Trial name of the port's field."""
        return self._field

    @property
    def n_dofs(self) -> int:
        """``N``: the number of DOFs of all fields of the assembler the port was built on."""
        return self._asm.n_dofs

    @property
    def facets(self) -> torch.Tensor:
        """``[F]`` long: the port's facet ids, on its device."""
        return self._asm.facets

    @property
    def x(self) -> torch.Tensor:
        """``[F, Qf, D]`` physical quadrature points (where a callable ``mode`` is evaluated)."""
        return self._asm.x

    @property
    def normal(self) -> torch.Tensor:
        """``[F, Qf, D]`` unit outward normals at the quadrature points (real)."""
        return self._asm.normal

    @property
    def FxW(self) -> torch.Tensor:
        """``[F, Qf]`` facet quadrature weights times the area element."""
        return self._asm.FxW

    @property
    def quadrature_order(self) -> int:
        """Exactness degree of the facet rule."""
        return self._asm.quadrature_order

    @property
    def dtype(self) -> torch.dtype:
        """The port's precision: the real dtype of its points."""
        return self._asm.dtype

    @property
    def device(self) -> torch.device:
        """The device of the port's points, vector and norm."""
        return self._asm.device

    def update_points(self, points: Optional[torch.Tensor] = None) -> None:
        r"""Move the port to ``points`` and recompute :attr:`vector` and :attr:`norm`.

        A callable ``mode`` is evaluated again at the new :attr:`x`; a tensor
        ``mode`` is kept and converted to the port's (possibly new)
        precision. If the new profile fails its checks, the port keeps its
        previous points, vector and norm.

        Parameters
        ----------
        points : torch.Tensor, optional
            ``[n_points, D]`` real coordinates of all mesh nodes, moved to
            the port's device; their dtype becomes the port's precision, and
            they may require grad. ``None`` (default): the points the port
            holds, e.g. after an in-place change of ``mesh.points``, which
            the port aliases when ``asm`` did at construction.

        Raises
        ------
        TypeError
            If ``points`` is not a real floating-point tensor, or a callable
            ``mode`` returns a complex profile.
        ValueError
            If ``points`` has the wrong shape, or the profile has the wrong
            shape or no tangential part.
        """
        asm = self._asm
        held = asm._evaluators[0].points
        asm.update_points(held if points is None else points)
        try:
            self._evaluate()
        except BaseException:
            asm.update_points(held)
            raise

    # ------------------------------------------------------------------ #
    # matrices, vectors and amplitudes
    # ------------------------------------------------------------------ #
    def operator(self, like: Optional[SparseMatrix] = None) -> SparseMatrix:
        r"""The port operator ``T = ∮ (n × E) · (n × F)`` on the port's field.

        Assembled at every call (keep the result in a loop); only the map
        onto the pattern of ``like`` is cached, by the facet assembler.

        Parameters
        ----------
        like : SparseMatrix, optional
            A matrix ``[N, N]`` on the port's device whose pattern holds the
            port's entries, typically the volume matrix: the result is on its
            row and column tensors, so that ``K + T`` keeps the
            ``layout_signature`` of ``K``. Without it, the port's own
            pattern.

        Returns
        -------
        SparseMatrix
            ``[N, N]``, real, in the port's precision.

        Raises
        ------
        TypeError, ValueError
            For an invalid ``like``, as :meth:`SpaceFacetAssembler.__call__`.
        """
        return self._asm(func=self._operator_form, like=like)

    def matrix(self, gamma, like: Optional[SparseMatrix] = None) -> SparseMatrix:
        r"""``gamma * port.operator(like=like)``, the port's term of the system matrix.

        Parameters
        ----------
        gamma : number or torch.Tensor
            The coefficient of the mode (``i β / μr`` for a ``TE`` mode): a
            Python number or a 0-d tensor, real or complex, on any device
            (moved to the port's); it may require grad.
        like : SparseMatrix, optional
            As in :meth:`operator`; the result holds the row and column
            tensors of ``like``.

        Returns
        -------
        SparseMatrix
            ``[N, N]`` in ``torch.promote_types`` of the port's precision and
            the dtype of ``gamma`` (a Python ``float`` or ``int`` counts as
            the port's real dtype, a Python ``complex`` as its complex dtype,
            a 0-d tensor with its own dtype).

        Raises
        ------
        TypeError
            For a ``bool`` or non-numeric ``gamma``.
        ValueError
            For a tensor ``gamma`` that is not 0-d; as :meth:`operator`.
        """
        (g,), dtype = self._coefficients(("gamma", gamma))
        T = self.operator(like=like)
        return SparseMatrix(g * T.values.to(dtype), T.row_indices, T.col_indices, tuple(T.shape))

    def source(self, gamma, amplitude=1.0) -> torch.Tensor:
        r"""``(2 * gamma * amplitude) * port.vector``, the right-hand side of the incident mode.

        Parameters
        ----------
        gamma : number or torch.Tensor
            The coefficient of the mode, as in :meth:`matrix`.
        amplitude : number or torch.Tensor, optional
            The incident amplitude ``a``, a Python number or a 0-d tensor,
            real or complex; default 1.

        Returns
        -------
        torch.Tensor
            ``[N]`` on the port's device, in the promotion of the port's
            precision with the dtypes of ``gamma`` and ``amplitude`` (rules
            of :meth:`matrix`); it carries their gradients.

        Raises
        ------
        TypeError
            For a ``bool`` or non-numeric argument.
        ValueError
            For a tensor argument that is not 0-d.
        """
        (g, a), dtype = self._coefficients(("gamma", gamma), ("amplitude", amplitude))
        return (2 * g * a) * self._vector.to(dtype)

    def amplitude(self, E: torch.Tensor) -> torch.Tensor:
        r"""The modal amplitude ``(E @ c) / m`` of DOF vectors ``E``, without conjugation.

        Parameters
        ----------
        E : torch.Tensor
            ``[..., N]``, real or complex floating, on any device (moved to
            the port's).

        Returns
        -------
        torch.Tensor
            ``[...]`` in ``torch.promote_types(E.dtype, port.vector.dtype)``,
            on the port's device: ``a + r`` on the driven port of incident
            amplitude ``a``, the transmitted amplitude on another port with
            the same mode. Linear in ``E`` (no conjugate is taken), and
            differentiable in ``E`` and in the points.

        Raises
        ------
        TypeError
            If ``E`` is not a floating or complex tensor (``bool`` and
            integer tensors included).
        ValueError
            If ``E`` is 0-d or its trailing size is not :attr:`n_dofs`.
        """
        if not isinstance(E, torch.Tensor) or not (E.is_floating_point() or E.is_complex()):
            got = E.dtype if isinstance(E, torch.Tensor) else type(E).__name__
            raise TypeError(f"amplitude() takes a floating or complex tensor [..., N], got {got}")
        if E.dim() == 0 or E.shape[-1] != self.n_dofs:
            raise ValueError(f"amplitude() takes a tensor [..., N] = [..., {self.n_dofs}], got {list(E.shape)}")
        c, m = self._vector, self._norm
        dtype = torch.promote_types(E.dtype, c.dtype)
        E = E.to(device=c.device, dtype=dtype)
        return (E @ c.to(dtype)) / m.to(dtype)

    def _coefficients(self, *arguments) -> Tuple[list, torch.dtype]:
        """The scalar ``arguments`` as 0-d tensors of their common dtype on the port's device, and that dtype."""
        precision = self.dtype
        dtype = precision
        values = []
        for name, value in arguments:
            if isinstance(value, torch.Tensor):
                if value.dtype == torch.bool:
                    raise TypeError(f"{name} must be a number or a numeric 0-d tensor, got a {value.dtype} tensor")
                if value.dim() != 0:
                    raise ValueError(f"{name} must be a number or a 0-d tensor, got the shape {list(value.shape)}")
                dtype = torch.promote_types(dtype, value.dtype)
                values.append(value)
                continue
            number = _python_number(value)
            if number is None or isinstance(number, bool):
                raise TypeError(f"{name} must be a number or a numeric 0-d tensor, got {type(value).__name__}")
            if isinstance(number, complex):
                dtype = torch.promote_types(dtype, _complex_of(precision))
            values.append(number)
        device = self.device
        out = [v.to(device=device, dtype=dtype) if isinstance(v, torch.Tensor)
               else torch.tensor(v, dtype=dtype, device=device) for v in values]
        return out, dtype

    def __repr__(self) -> str:
        return (f"WavePort(field={self._field!r}, n_facet={int(self._asm.facets.shape[0])}, n_dofs={self.n_dofs}, "
                f"quadrature_order={self.quadrature_order}, dtype={self.dtype}, device={self.device})")


# ---------------------------------------------------------------------------
# analytic profiles
# ---------------------------------------------------------------------------
def _edge_vector(value, name: str) -> torch.Tensor:
    """``value`` as a float64 CPU tensor ``(3,)`` of finite entries (a new tensor).

    A tensor is cast from its own precision (a float32 tensor holds the
    caller's float32 values). Anything else goes through NumPy, so that
    Python floats reach float64 unrounded: ``torch.as_tensor`` would make
    them torch's default float32 first.
    """
    if isinstance(value, torch.Tensor):
        if value.dtype == torch.bool or value.is_complex():
            raise TypeError(f"{name} must hold real numbers, got {value.dtype}")
        t = value.detach().to(device="cpu", dtype=torch.float64).clone()
    else:
        try:
            array = np.asarray(value)
        except Exception:
            raise TypeError(f"{name} must be a sequence or tensor of 3 real numbers, got "
                            f"{type(value).__name__}") from None
        kind = array.dtype.kind
        if kind == "O":                                     # Python objects: real numbers only (None is not)
            if not all(isinstance(item, numbers.Real) and not isinstance(item, bool) for item in array.reshape(-1)):
                raise TypeError(f"{name} must be a sequence or tensor of 3 real numbers, got "
                                f"{type(value).__name__}")
            array = array.astype(np.float64)
        elif kind not in "iuf":                            # bool, complex, strings, ...
            raise TypeError(f"{name} must hold real numbers, got {array.dtype}")
        t = torch.as_tensor(array, dtype=torch.float64).clone()
    if tuple(t.shape) != (3,):
        raise ValueError(f"{name} must have the shape (3,), got {tuple(t.shape)}")
    if not bool(torch.isfinite(t).all()):
        raise ValueError(f"{name} must have finite entries, got {t.tolist()}")
    return t


def rectangular_te(m: int, n: int, corner, u, v) -> Tuple[Callable[[torch.Tensor], torch.Tensor], float]:
    r"""The transverse profile of the ``TE_mn`` mode of a rectangular cross-section, and its cut-off.

    The cross-section is the rectangle with one corner at ``corner`` and edge
    vectors ``u`` and ``v``, of lengths ``a = |u|`` and ``b = |v|``. With
    ``û = u / a``, ``v̂ = v / b``, ``s = (x - corner) · û`` and ``t = (x -
    corner) · v̂``, the profile is

    .. code-block:: text

        e = (n/b) cos(mπ s/a) sin(nπ t/b) û − (m/a) sin(mπ s/a) cos(nπ t/b) v̂

    (``TE_10``: ``−(1/a) sin(π s/a) v̂``): tangential to the plane of the
    rectangle, divergence-free in it, with ``−Δ_t e = kc² e`` and the
    component along each wall vanishing on that wall.

    Parameters
    ----------
    m, n : int
        Non-negative mode indices along ``u`` and ``v``, not both zero.
    corner, u, v : sequence or torch.Tensor
        Three real numbers each, converted to float64 on the CPU; ``u`` and
        ``v`` non-zero and orthogonal within ``|u · v| <= 1e-6 a b``.

    Returns
    -------
    mode : callable
        ``mode(x)``: ``x [..., 3]`` real floating → ``e [..., 3]`` in the
        dtype and on the device of ``x`` (differentiable in ``x``), for
        :class:`WavePort`.
    kc : float
        The cut-off wavenumber ``sqrt((mπ/a)² + (nπ/b)²)``; the ``TE``
        coefficient of a port in a guide filled with ``εr``, ``μr`` is
        ``γ = i sqrt(k0² εr μr - kc²) / μr``.

    Raises
    ------
    TypeError
        For ``m`` or ``n`` that are not integers (``bool`` included), for
        ``corner``, ``u``, ``v`` with complex or boolean data or that are not
        numeric; ``mode(x)`` for an ``x`` that is not a real floating tensor.
    ValueError
        For negative ``m`` or ``n``, or both zero; for ``corner``, ``u``,
        ``v`` of a shape other than ``(3,)`` or with non-finite entries, a
        zero edge vector, or edge vectors that are not orthogonal;
        ``mode(x)`` for an ``x`` whose trailing size is not 3.

    Notes
    -----
    No ``TM`` and no 2-D helper is provided: the ``TEM`` profile of a
    parallel-plate guide is the constant unit vector normal to the plates,
    passed as ``lambda x: e0.to(x).expand_as(x)``.

    Examples
    --------
    .. code-block:: python

        mode, kc = rectangular_te(1, 0, corner=(0, 0, 0), u=(a, 0, 0), v=(0, b, 0))   # WR-90: a = 22.86 mm
        port = WavePort(vol, "port1", mode)
        gamma = 1j * math.sqrt(k0 ** 2 - kc ** 2)
    """
    for name, k in (("m", m), ("n", n)):
        if isinstance(k, bool) or not isinstance(k, numbers.Integral):
            raise TypeError(f"{name} must be an integer, got {k!r}")
        if k < 0:
            raise ValueError(f"{name} must be non-negative, got {k}")
    m, n = int(m), int(n)
    if m == 0 and n == 0:
        raise ValueError("m and n must not both be zero: TE_00 is not a mode")
    corner = _edge_vector(corner, "corner")
    u = _edge_vector(u, "u")
    v = _edge_vector(v, "v")
    a = float(torch.linalg.vector_norm(u))
    b = float(torch.linalg.vector_norm(v))
    if not (a > 0 and b > 0):
        raise ValueError(f"the edge vectors u and v must be non-zero, got the lengths {a} and {b}")
    if abs(float(u @ v)) > ORTHOGONALITY_RTOL * a * b:
        raise ValueError(f"the edge vectors u and v must be orthogonal (|u · v| <= {ORTHOGONALITY_RTOL} |u| |v|), "
                         f"got u · v = {float(u @ v):.3e} with |u| = {a:.6g}, |v| = {b:.6g}")
    mode = _RectangularTE(m, n, corner, u / a, v / b, a, b)
    return mode, mode.kc


class _RectangularTE:
    r"""The profile of the ``TE_mn`` mode that :func:`rectangular_te` returns (private).

    A callable object rather than a closure, so that it pickles and
    deep-copies. It keeps ``m``, ``n``, ``kc``, the edge lengths ``a``, ``b``
    and float64 CPU copies of the corner and the unit edge vectors.
    """

    def __init__(self, m: int, n: int, corner: torch.Tensor, u_hat: torch.Tensor, v_hat: torch.Tensor, a: float,
                 b: float):
        self.m, self.n, self.a, self.b = m, n, a, b
        self.kc = math.sqrt((m * math.pi / a) ** 2 + (n * math.pi / b) ** 2)
        self.corner, self.u_hat, self.v_hat = corner, u_hat, v_hat

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        r"""``e(x)`` of ``TE_mn``: ``x [..., 3]`` real floating → ``[..., 3]`` in its dtype and on its device."""
        m, n = self.m, self.n
        if not isinstance(x, torch.Tensor) or not x.is_floating_point():
            got = x.dtype if isinstance(x, torch.Tensor) else type(x).__name__
            raise TypeError(f"the TE_{m}{n} profile takes a real floating tensor [..., 3], got {got}")
        if x.dim() == 0 or x.shape[-1] != 3:
            raise ValueError(f"the TE_{m}{n} profile takes points [..., 3], got the shape {list(x.shape)}")
        ka, kb = m * math.pi / self.a, n * math.pi / self.b
        origin = self.corner.to(device=x.device, dtype=x.dtype)
        du = self.u_hat.to(device=x.device, dtype=x.dtype)
        dv = self.v_hat.to(device=x.device, dtype=x.dtype)
        r = x - origin
        s = (r * du).sum(-1, keepdim=True)
        t = (r * dv).sum(-1, keepdim=True)
        return ((n / self.b) * torch.cos(ka * s) * torch.sin(kb * t)) * du \
            + ((-m / self.a) * torch.sin(ka * s) * torch.cos(kb * t)) * dv

    def __repr__(self) -> str:
        return f"rectangular_te({self.m}, {self.n}) profile (a = {self.a:.6g}, b = {self.b:.6g}, kc = {self.kc:.6g})"
