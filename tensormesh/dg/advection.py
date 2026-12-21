r"""Linear advection(–diffusion) ``∂_t u + ∇·(a u) = ∇·(ν ∇u)`` (experimental)."""
import torch

from .law import ConservationLaw, _reject_complex, _scalar_constant

__all__ = ["LinearAdvection"]


def _is_function(value) -> bool:
    return callable(value) and not isinstance(value, torch.Tensor)


def _shape_of(value, name: str) -> tuple:
    """The shape of a constant (tensor, number, sequence or array), ``ValueError`` if it has none."""
    if isinstance(value, torch.Tensor):
        return tuple(value.shape)
    try:
        return tuple(torch.as_tensor(value).shape)
    except (TypeError, ValueError, RuntimeError):
        raise ValueError(f"{name} must be a tensor, a number, a sequence or an array, or a callable; "
                         f"got {type(value).__name__}") from None


class LinearAdvection(ConservationLaw):
    r"""Linear advection of a scalar, ``∂_t u + ∇·(a u) = ∇·(ν ∇u)``, with optional diffusion (experimental).

    ``flux = a u``, ``max_speed = |a · n|``, ``cell_speed = |a|``, the
    default (Rusanov) numerical flux, which is the upwind flux here, and the
    exterior state ``inflow`` on every boundary group (it matters only where
    ``a · n < 0``). ``components = 1``. With a ``diffusion`` ``ν``: the
    viscous flux ``G = ν ∇u``, ``diffusivity = ν``, and the exterior state
    ``inflow`` is also the viscous boundary state (a Dirichlet condition on
    the whole boundary), discretised by BR2 (see
    :class:`~tensormesh.dg.ConservationLaw`).

    Build with ``LinearAdvection.from_space(V, velocity, inflow=None,
    diffusion=None, boundary=None, quadrature_order=None,
    facet_quadrature_order=None, viscous_penalty=None)``.

    Parameters
    ----------
    velocity : array_like, torch.Tensor, nn.Parameter or collections.abc.Callable
        A constant vector ``[D]``, or ``a(x, t) → [..., D]`` with ``x``
        ``[*points, D]`` and ``t`` a 0-d tensor (any result that broadcasts
        to ``[*points, D]``). It may be zero (the heat equation).
    inflow : number, torch.Tensor, nn.Parameter or collections.abc.Callable, optional
        The exterior state: a constant (a number or a tensor of shape ``()``
        or ``[1]``), or ``g(x, t) → [...]`` or ``[..., 1]``. Default ``None``:
        zero.
    diffusion : number, torch.Tensor or nn.Parameter, optional
        A constant ``ν >= 0`` (a finite number, or a 0-d tensor whose value is
        not checked). ``None`` (default) keeps the law inviscid, with the
        behaviour and the cost of a law without viscous terms (and ``p = 0``
        allowed); ``0.0`` is viscous, so that derivatives with respect to
        ``ν`` can be taken at ``ν = 0``.

    Attributes
    ----------
    velocity, inflow, diffusion
        The current values; assignable, with the same rule. Assigning
        ``None`` to ``diffusion`` makes the law inviscid again; assigning a
        value on a space of degree 0 raises :class:`NotImplementedError` and
        changes nothing.
    has_viscous : bool
        ``diffusion is not None``, or the law has shock capturing.

    Raises
    ------
    ValueError
        For a constant velocity of another shape than ``[D]``, a constant
        inflow of another shape than ``()`` or ``[1]``, a numeric diffusion
        that is negative, NaN or infinite, and a tensor diffusion that is
        not 0-d.
    TypeError
        For boolean or complex constants and a callable diffusion.
    NotImplementedError
        For a diffusion on a space of degree 0.

    Notes
    -----
    Constants follow one rule: a number, sequence or NumPy array becomes a
    buffer in the law's precision on its device (moved by casts, part of the
    ``state_dict``); an :class:`~torch.nn.Parameter` is registered as a
    parameter; any other tensor is kept as it is in a plain attribute (not a
    buffer, not in the ``state_dict``, untouched by casts and moves), so a
    tensor that requires grad, leaf or not, receives gradients; it must be
    in the law's precision on its device when it is set (``ValueError``
    otherwise), and after a move or cast of the law it is yours to move or
    cast.
    Boolean or complex constants, boolean results of ``inflow`` or
    ``velocity`` callables and complex results of ``inflow`` callables raise
    ``TypeError``. ``load_state_dict`` keeps the kind of
    every constant (a buffer stays a buffer, a parameter a parameter), also
    with ``assign=True`` and across precisions.

    *Shock capturing* (``shock_capturing=``
    :class:`~tensormesh.dg.ArtificialViscosity`, ``p >= 1``) senses the
    solution itself (component 0) by default and scales the artificial
    viscosity with ``sqrt(|a|² + τ²)`` (``τ = 1e-12`` in ``float64``,
    ``1e-6`` in ``float32``), smooth at ``a = 0`` where ``cell_speed = |a|``
    is not differentiable; it needs no diffusion and passes no flux through
    the boundary, so the integral of the solution changes only by the inflow
    and outflow fluxes. The sensor is relative, so a solution that sits at
    zero (a 0/1 square wave) switches the viscosity on in its round-off
    noise ahead of the wave: offset the indicator, as in the example below
    (see :class:`~tensormesh.dg.ArtificialViscosity`).

    Examples
    --------
    .. code-block:: python

        import torch
        from tensormesh.dg import LinearAdvection
        from tensormesh.ode import SSPRK3

        law = LinearAdvection.from_space(FunctionSpace(mesh, "DG", 2), velocity=[1.0, 0.5],
                                         inflow=lambda x, t: torch.sin(x[..., 0] - t))
        u = law.project(lambda x: torch.sin(x[..., 0]))
        stepper = SSPRK3(lambda t, u: law.rhs(u, t))
        u = stepper.step(0.0, u, law.time_step(u, 0.0, cfl=0.3))

    The heat equation ``∂_t u = ν Δu`` with ``u = 0`` on the boundary:

    .. code-block:: python

        heat = LinearAdvection.from_space(FunctionSpace(mesh, "DG", 2), velocity=[0.0, 0.0],
                                          inflow=0.0, diffusion=0.1)
        u = heat.project(lambda x: torch.sin(torch.pi * x[..., 0]) * torch.sin(torch.pi * x[..., 1]))
        stepper = SSPRK3(lambda t, u: heat.rhs(u, t))
        u = stepper.step(0.0, u, heat.time_step(u))

    A square wave advected with shock capturing, its indicator offset from
    zero:

    .. code-block:: python

        from tensormesh.dg import ArtificialViscosity

        law = LinearAdvection.from_space(FunctionSpace(mesh, "DG", 2), velocity=[1.0, 0.0],
                                         shock_capturing=ArtificialViscosity(sensor=lambda u: u[..., 0] + 1))
        u = law.project(lambda x: ((x[..., 0] > 0.25) & (x[..., 0] < 0.5)).double())
    """

    components = 1
    _CONSTANTS = ("velocity", "inflow", "diffusion")

    def __post_init__(self, velocity, inflow=None, diffusion=None):
        self.velocity = velocity
        self.inflow = inflow
        self.diffusion = diffusion

    def _has_physical_viscous(self) -> bool:
        r"""``diffusion is not None`` (:attr:`has_viscous` reads it)."""
        return getattr(self, "diffusion", None) is not None

    def _check_constant(self, name, value):
        if name == "velocity":
            if not _is_function(value):
                shape = _shape_of(value, "velocity")
                if shape != (self.space.dim,):
                    raise ValueError(f"a constant velocity must have the shape [D] = [{self.space.dim}], got "
                                     f"{list(shape)}")
        elif name == "inflow" and value is not None and not _is_function(value):
            shape = _shape_of(value, "inflow")
            if shape not in ((), (1,)):
                raise ValueError(f"a constant inflow must be a number or a tensor of shape () or [1], got "
                                 f"{list(shape)}")
        elif name == "diffusion" and value is not None:
            _scalar_constant(f"{type(self).__name__}.diffusion", value, 0.0, strict=False)
            if self.degree == 0:
                raise NotImplementedError(f"{type(self).__name__}: a diffusion needs a space of degree p >= 1 (BR2 "
                                          f"on piecewise constants is not a consistent diffusion scheme); the space "
                                          f"has degree 0")
        return value

    def _velocity(self, x, t):
        """The velocity ``[D]`` (constant) or ``[*points, D]``."""
        a = self.velocity
        if _is_function(a):
            return self._broadcast("velocity", a(x, t), x.shape)
        return a

    def flux(self, u, x, t):
        return u[..., None] * self._velocity(x, t)[..., None, :]

    def max_speed(self, u, n, x, t):
        return (self._velocity(x, t) * n).sum(-1).abs()

    def cell_speed(self, u, x, t):
        return torch.linalg.vector_norm(self._velocity(x, t), dim=-1)

    def _av_wave_speed(self, u, x, t):
        r"""``sqrt(|a|² + τ²)``: the wave speed of shock capturing, smooth at ``a = 0``.

        ``τ = 1e-12`` when the speed is computed in ``float64`` and ``1e-6``
        otherwise: the precision of the velocity decides (a ``float32``
        velocity parameter on a ``float64`` law is evaluated in ``float32``),
        not that of the law.
        """
        a = self._velocity(x, t)
        square = (a * a).sum(-1)
        tau = 1e-12 if square.dtype == torch.float64 else 1e-6
        return torch.sqrt(square + tau * tau)

    def boundary_state(self, name, u, n, x, t):
        g = self.inflow
        if g is None:
            return torch.zeros((), dtype=self.dtype, device=self.device)
        if _is_function(g):
            r = g(x, t)
            if not isinstance(r, torch.Tensor):
                if torch.as_tensor(r).dtype == torch.bool:
                    raise TypeError(f"{type(self).__name__}.inflow must return numeric values, got {r!r}")
                _reject_complex(f"the result of {type(self).__name__}.inflow", r)
                r = torch.as_tensor(r, dtype=self.dtype, device=self.device)
            points = tuple(x.shape[:-1])
            if not (r.dim() == len(points) + 1 and r.shape[-1] == 1):
                r = r[..., None]                                    # [...] -> [..., 1]
            return self._broadcast("inflow", r, points + (1,))
        return g

    def viscous_flux(self, u, grad_u, x, t):
        r"""``ν ∇u``."""
        return self.diffusion * grad_u

    def diffusivity(self, u, x, t):
        r"""``ν``."""
        return self.diffusion
