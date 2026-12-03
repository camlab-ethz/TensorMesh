r"""Ready-made forms of time-harmonic electromagnetics over function spaces (experimental).

The volume and boundary forms of the time-harmonic Maxwell problem on
``"N1curl"`` spaces, as ordinary :class:`~tensormesh.space.SpaceAssembler`
and :class:`~tensormesh.space.SpaceFacetAssembler` subclasses with the field
``SpaceField(trial="E", test="F")`` and no parameters: nothing they do is
unavailable to a user who writes the same integrand. With the time
convention ``e^{+iωt}`` (a wave travelling in ``+x`` is ``e^{-ikx}``, a
passive lossy material has ``Im εr < 0``), ``F`` the test function and ``n``
the unit outward normal, the problem with PEC walls and wave ports ``p`` is

.. code-block:: text

    ∫ μr⁻¹ curl E · curl F − k0² ∫ εr E · F + Σ_p γ_p ∮_p (n × E) · (n × F)
        = Σ_p 2 γ_p a_p ∮_p e_p · F

for ``E`` with ``n × E = 0`` on the walls (a :class:`~tensormesh.Condenser`),
``e_p`` the real transverse mode profile of port ``p``, ``a_p`` its incident
amplitude and ``γ_p = i k0 Z0 / Z_mode`` (``i β / μr`` for a ``TE`` mode,
``i k0 sqrt(εr / μr)`` for ``TEM``, ``i k0² εr / β`` for ``TM``, with the
material of the guide at the port). :class:`~tensormesh.space.WavePort`
builds the port terms and reads out the modal amplitudes.

.. code-block:: python

    from tensormesh.space import CurlCurl, FunctionSpace, TimeHarmonicMaxwell, VectorMass

    V = FunctionSpace(mesh, "N1curl", 1)
    vol = TimeHarmonicMaxwell.from_spaces({"E": V})
    K = vol(scalar_data={"mu_inv": 1.0, "k0": k0}, element_data={"eps": eps_r})   # one matrix
    S = vol(func=CurlCurl.forward, scalar_data={"nu": 1.0})                         # or the parts,
    M = vol(func=VectorMass.forward, element_data={"c": eps_r})                    # on the tensors of S
    A = S - k0 ** 2 * M                                                            # layout_signature of S

Every integrand is a :func:`staticmethod` without ``self``, so that
``Form.forward`` can also be passed as ``func=`` to any assembler that
declares a field with the names ``E`` / ``F`` (a vector Lagrange field, a
``complex_basis`` class, an assembler of several fields). Data names have
no defaults: each must be given at the call, through any data channel,
real or complex; a missing one raises :class:`ValueError` as for any
integrand.

**Experimental:** the interface may still change.
"""
import torch

from .assembler import SpaceAssembler, SpaceField
from .facet_assembler import SpaceFacetAssembler

__all__ = ["tangential", "CurlCurl", "VectorMass", "TimeHarmonicMaxwell", "TangentialMass", "FacetLoad"]


def tangential(n: torch.Tensor, E: torch.Tensor) -> torch.Tensor:
    r"""The rotated tangential trace ``n × E``.

    Parameters
    ----------
    n, E : torch.Tensor
        ``[..., D]`` with ``D = 2`` or ``3``, of equal shape and equal dtype
        (real or complex): a normal and a vector field, at one point inside an
        integrand (``[D]`` under :func:`torch.vmap`) or batched (``[F, Qf,
        D]``).

    Returns
    -------
    torch.Tensor
        ``D = 3``: ``torch.linalg.cross(n, E)``, ``[..., 3]``. ``D = 2``: the
        scalar ``n[..., 0] * E[..., 1] - n[..., 1] * E[..., 0]``, ``[...]``.

    Raises
    ------
    TypeError
        If an argument is not a tensor, or the dtypes differ (also in 2-D,
        where ``*`` would promote a real operand with a complex one).
    ValueError
        If the shapes differ (also when they broadcast), an argument is 0-d,
        or the trailing size is not 2 or 3.

    Notes
    -----
    The checks read static properties only (types, shapes, dtypes), so the
    function is valid inside an integrand evaluated under :func:`torch.vmap`.
    In 3-D, ``(n × E) · (n × F)`` is the product of the tangential parts
    ``E - (E · n) n`` and ``F - (F · n) n`` for a unit ``n``; in 2-D it is
    the product of the tangential components.

    Examples
    --------
    .. code-block:: python

        class Absorbing(SpaceFacetAssembler):
            fields = [SpaceField(trial="E", test="F")]

            @staticmethod
            def forward(E, F, n, k):
                return 1j * k * (tangential(n, E) * tangential(n, F)).sum()
    """
    if not isinstance(n, torch.Tensor) or not isinstance(E, torch.Tensor):
        raise TypeError(f"tangential(n, E) takes two tensors, got {type(n).__name__} and {type(E).__name__}")
    if n.dim() == 0 or E.dim() == 0:
        raise ValueError(f"tangential(n, E) needs tensors [..., D], got the shapes {list(n.shape)} and "
                         f"{list(E.shape)}")
    if n.shape != E.shape:
        raise ValueError(f"tangential(n, E) needs tensors of equal shape, got {list(n.shape)} and {list(E.shape)}")
    if n.dtype != E.dtype:
        raise TypeError(f"tangential(n, E) needs tensors of equal dtype, got {n.dtype} and {E.dtype}; convert "
                        f"one of them (torch.linalg.cross does not promote, and in 2-D * would)")
    dim = n.shape[-1]
    if dim == 3:
        return torch.linalg.cross(n, E, dim=-1)
    if dim == 2:
        return n[..., 0] * E[..., 1] - n[..., 1] * E[..., 0]
    raise ValueError(f"tangential(n, E) needs a trailing size of 2 or 3, got {dim}")


# ---------------------------------------------------------------------------
# volume forms
# ---------------------------------------------------------------------------
class CurlCurl(SpaceAssembler):
    r"""Curl-curl form ``∫ nu curl E · curl F`` on an ``"N1curl"`` space (experimental).

    Declares ``fields = [SpaceField(trial="E", test="F")]``. The integrand,
    ``nu * (curlE * curlF).sum()``, covers the scalar curl of 2-D and the
    vector curl of 3-D; ``nu`` (``μr⁻¹`` of the Maxwell problem) is a data
    name to give at the call, real or complex, in any data channel
    (``scalar_data``, ``element_data``, ``quadrature_data``, ``point_data``,
    ``field_data``). The space of ``E`` must have the derivative ``curl``:
    on another space the argument ``curlE`` raises :class:`ValueError`.
    There is no linear form
    (:meth:`~tensormesh.space.SpaceAssembler.assemble_vector` raises
    :class:`NotImplementedError`).

    Examples
    --------
    .. code-block:: python

        S = CurlCurl.from_spaces({"E": V})(scalar_data={"nu": 1.0})
        S = vol(func=CurlCurl.forward, scalar_data={"nu": 1.0})    # on any assembler with E / F
    """

    fields = [SpaceField(trial="E", test="F")]

    @staticmethod
    def forward(curlE, curlF, nu):
        r"""``nu * (curlE * curlF).sum()``, at one quadrature point for one basis pair."""
        return nu * (curlE * curlF).sum()


class VectorMass(SpaceAssembler):
    r"""Vector mass form ``∫ c E · F`` (experimental).

    Declares ``fields = [SpaceField(trial="E", test="F")]``; the integrand is
    ``c * (E * F).sum()`` with the data name ``c`` (``εr`` of the Maxwell
    problem, per cell through ``element_data``, per point, constant, real
    or complex). It works on any space with ``value_shape = [D]``
    (``"N1curl"``, ``"RT"``); for a Lagrange field with ``components = D``
    use the integrand on an assembler that declares such a field with the
    names ``E`` / ``F``: ``asm(func=VectorMass.forward, ...)``. There is no
    linear form.

    Examples
    --------
    .. code-block:: python

        M = vol(func=VectorMass.forward, element_data={"c": eps_r})     # eps_r [E], complex for loss
    """

    fields = [SpaceField(trial="E", test="F")]

    @staticmethod
    def forward(E, F, c):
        r"""``c * (E * F).sum()``, at one quadrature point for one basis pair."""
        return c * (E * F).sum()


class TimeHarmonicMaxwell(SpaceAssembler):
    r"""Time-harmonic Maxwell form ``∫ μr⁻¹ curl E · curl F − k0² ∫ εr E · F`` (experimental).

    Declares ``fields = [SpaceField(trial="E", test="F")]``; the integrand
    is ``mu_inv * (curlE * curlF).sum() - k0 * k0 * eps * (E * F).sum()``
    with the data names ``mu_inv``, ``eps`` and ``k0``, each given at the
    call in any data channel, real or complex (``Im eps < 0`` for a passive
    lossy material under the convention ``e^{+iωt}``). The space of ``E``
    must have the derivative ``curl`` (``"N1curl"``). There is no linear
    form.

    The class is also the natural assembler for a frequency sweep: its
    integrand and those of :class:`CurlCurl` and :class:`VectorMass`
    execute the same (test, trial) pair, so matrices assembled by one object
    with ``func=`` share their row and column tensors, and the
    frequency-independent parts are assembled once.

    Examples
    --------
    .. code-block:: python

        vol = TimeHarmonicMaxwell.from_spaces({"E": FunctionSpace(mesh, "N1curl", 1)})
        K = vol(scalar_data={"mu_inv": 1.0, "k0": k0}, element_data={"eps": eps_r})
        S = vol(func=CurlCurl.forward, scalar_data={"nu": 1.0})          # the same row and column
        M = vol(func=VectorMass.forward, element_data={"c": eps_r})      # tensors as K
    """

    fields = [SpaceField(trial="E", test="F")]

    @staticmethod
    def forward(curlE, curlF, E, F, mu_inv, eps, k0):
        r"""``mu_inv * curlE · curlF - k0² eps E · F``, at one quadrature point for one basis pair."""
        return mu_inv * (curlE * curlF).sum() - k0 * k0 * eps * (E * F).sum()


# ---------------------------------------------------------------------------
# facet forms
# ---------------------------------------------------------------------------
class TangentialMass(SpaceFacetAssembler):
    r"""Tangential boundary mass ``∮ gamma (n × E) · (n × F)`` (experimental).

    Declares ``fields = [SpaceField(trial="E", test="F")]``; the integrand
    is ``gamma * (tangential(n, E) * tangential(n, F)).sum()`` with the data
    name ``gamma``, real or complex, in any data channel. It is the matrix
    of first-order absorbing conditions (``gamma = i k``), of impedance
    conditions (``gamma = i k0 / Zs``, ``Zs`` in units of the free-space
    impedance) and of single-mode ports (``gamma`` the coefficient of the
    mode, see :class:`~tensormesh.space.WavePort`). There is no linear form
    (:meth:`~tensormesh.space.SpaceFacetAssembler.assemble_vector` raises
    :class:`NotImplementedError`).

    Time convention ``e^{+iωt}``: a wave travelling in ``+x`` is ``e^{-ikx}``
    and a passive lossy material has ``Im εr < 0``. Added to ``S - k0² M``,
    the term absorbs power when ``Im gamma > 0`` (``gamma = i k`` with
    ``k > 0``, or ``i k0 / Zs`` with ``Re Zs > 0``), is lossless for a real
    ``gamma`` and adds power (a gain) for ``Im gamma < 0``.

    ``n`` and ``E`` have equal dtypes in every supported configuration: real
    basis values with the real normal, or with ``complex_basis = True`` a
    complex normal with complex basis values, so the integrand also serves a
    ``complex_basis`` class through ``func=TangentialMass.forward``.

    Examples
    --------
    .. code-block:: python

        bnd = TangentialMass.from_assembler(vol, facets="absorbing")
        A = S - k0 ** 2 * M + bnd(scalar_data={"gamma": 1j * k0}, like=S)
    """

    fields = [SpaceField(trial="E", test="F")]

    @staticmethod
    def forward(E, F, n, gamma):
        r"""``gamma * (n × E) · (n × F)``, at one facet quadrature point for one basis pair."""
        return gamma * (tangential(n, E) * tangential(n, F)).sum()


class FacetLoad(SpaceFacetAssembler):
    r"""Boundary load ``∮ g · F`` (experimental).

    Declares ``fields = [SpaceField(trial="E", test="F")]``; the linear
    integrand is ``(g * F).sum()`` with the data name ``g``, a vector ``[D]``
    per point (``quadrature_data`` ``[F, Qf, D]`` at
    :attr:`~tensormesh.space.SpaceFacetAssembler.x`,
    ``point_data`` ``[n_points, D]``, …), real or complex. The full trace of
    ``F`` enters; for the source of a port, whose profile is tangential,
    ``∮ e · F = ∮ (n × e) · (n × F)``. There is no bilinear form (calling
    the assembler raises :class:`NotImplementedError`).

    Examples
    --------
    .. code-block:: python

        load = FacetLoad.from_assembler(vol, facets="port1")
        b = load.assemble_vector(quadrature_data={"g": (2 * gamma) * mode(load.x)})
    """

    fields = [SpaceField(trial="E", test="F")]

    @staticmethod
    def forward_vector(F, g):
        r"""``g · F``, at one facet quadrature point for one test basis function."""
        return (g * F).sum()
