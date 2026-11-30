r"""Linear advection ``∂_t u + ∇·(a u) = 0`` (experimental)."""
import torch

from .law import ConservationLaw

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
    r"""Linear advection of a scalar, ``∂_t u + ∇·(a u) = 0`` (experimental).

    ``flux = a u``, ``max_speed = |a · n|``, ``cell_speed = |a|``, the
    default (Rusanov) numerical flux, which is the upwind flux here, and the
    exterior state ``inflow`` on every boundary group (it matters only where
    ``a · n < 0``). ``components = 1``.

    Build with ``LinearAdvection.from_space(V, velocity, inflow=None,
    boundary=None, quadrature_order=None, facet_quadrature_order=None)``.

    Parameters
    ----------
    velocity : array_like, torch.Tensor, nn.Parameter or callable
        A constant vector ``[D]``, or ``a(x, t) → [..., D]`` with ``x``
        ``[*points, D]`` and ``t`` a 0-d tensor (any result that broadcasts
        to ``[*points, D]``).
    inflow : number, torch.Tensor, nn.Parameter or callable, optional
        The exterior state: a constant (a number or a tensor of shape ``()``
        or ``[1]``), or ``g(x, t) → [...]`` or ``[..., 1]``. Default ``None``:
        zero.

    Attributes
    ----------
    velocity, inflow
        The current values; assignable, with the same rule.

    Notes
    -----
    Constants follow one rule: a number, sequence or NumPy array becomes a
    buffer in the law's precision on its device (moved by casts, part of the
    ``state_dict``); an :class:`~torch.nn.Parameter` is registered as a
    parameter; any other tensor is kept as it is in a plain attribute (not a
    buffer, not in the ``state_dict``, untouched by casts and moves), so a
    tensor that requires grad, leaf or not, receives gradients; it must be
    in the law's precision on its device (``ValueError`` otherwise).
    Boolean constants, and boolean results of ``inflow`` or ``velocity``
    callables, raise ``TypeError``. ``load_state_dict`` keeps the kind of
    every constant (a buffer stays a buffer, a parameter a parameter), also
    with ``assign=True`` and across precisions.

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
    """

    components = 1
    _CONSTANTS = ("velocity", "inflow")

    def __post_init__(self, velocity, inflow=None):
        self.velocity = velocity
        self.inflow = inflow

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

    def boundary_state(self, name, u, n, x, t):
        g = self.inflow
        if g is None:
            return torch.zeros((), dtype=self.dtype, device=self.device)
        if _is_function(g):
            r = g(x, t)
            if not isinstance(r, torch.Tensor):
                if torch.as_tensor(r).dtype == torch.bool:
                    raise TypeError(f"{type(self).__name__}.inflow must return numeric values, got {r!r}")
                r = torch.as_tensor(r, dtype=self.dtype, device=self.device)
            points = tuple(x.shape[:-1])
            if not (r.dim() == len(points) + 1 and r.shape[-1] == 1):
                r = r[..., None]                                    # [...] -> [..., 1]
            return self._broadcast("inflow", r, points + (1,))
        return g
