import torch
from .explicit_rungekutta import ExplicitRungeKutta
from .implicit_linear_rungekutta import ImplicitLinearRungeKutta

class ExplicitEuler(ExplicitRungeKutta):
    r"""
    .. math::

        \begin{array}{c|c}
        \textbf{c} & \mathfrak{A} \\
        \hline
        & \textbf{b}^\top
        \end{array}
        =
        \begin{array}{c|c}
        0 & 0 \\
        \hline 
        & 1
        \end{array}

    .. math::

        \Psi^{t,t+\tau}\textbf{u} \approx \textbf{u} + \tau \textbf{f}(t,\textbf{u})

    Examples
    --------

    .. math::

        \frac{\text{d}u}{\text{d}t} = u 

    .. code-block:: python

        import torch
        from tensormesh.ode import ExplicitEuler

        class MyExplicitEuler(ExplicitEuler):
            def forward(self, t, u):
                return u

        u0 = torch.rand(4)
        dt = 0.1
        ut_gt = u0 + dt * u0
        ut_my = MyExplicitEuler().step(0, u0, dt)
        assert torch.allclose(ut_gt, ut_my)

    Parameters
    ----------
    f : callable, optional
        The right-hand side ``f(t, u)``, as in :class:`SSPRK3`.
    stage_hook : callable or sequence of callables, optional
        Keyword-only: a stage hook (see
        :class:`~tensormesh.ode.ExplicitRungeKutta`), called with ``u`` and
        with the new state.

    Raises
    ------
    TypeError
        If ``f`` is neither callable nor ``None``, or ``stage_hook`` is not a
        stage hook.
    """
    def __init__(self, f=None, *, stage_hook=None):
        self.f = _check_rhs(f)
        a = torch.zeros(1, 1)
        b = torch.ones(1)
        super().__init__(a, b, alpha=torch.ones(1, 1, dtype=torch.float64), stage_hook=stage_hook)

    def forward(self, t, u):
        r"""``f(t, u)`` if ``f`` was given, else ``u`` (the base right-hand side)."""
        if self.__dict__.get("f") is None:
            return super().forward(t, u)
        return self.f(t, u)


def _check_rhs(f):
    if f is not None and not callable(f):
        raise TypeError(f"f must be a callable f(t, u) or None, got {type(f).__name__}")
    return f


class SSPRK3(ExplicitRungeKutta):
    r"""The three-stage, third-order strong-stability-preserving Runge–Kutta scheme of Shu and Osher.

    .. math::

        \begin{array}{c|c}
        \textbf{c} & \mathfrak{A} \\
        \hline
        & \textbf{b}^\top
        \end{array}
        =
        \begin{array}{c|ccc}
        0 & 0 & 0 & 0 \\
        1 & 1 & 0 & 0 \\
        \frac{1}{2} & \frac{1}{4} & \frac{1}{4} & 0 \\
        \hline
        & \frac{1}{6} & \frac{1}{6} & \frac{2}{3}
        \end{array}

    In Shu–Osher form, :math:`u^{(1)} = u + \tau f(t, u)`,
    :math:`u^{(2)} = \frac{3}{4} u + \frac{1}{4}\left(u^{(1)} + \tau
    f(t + \tau, u^{(1)})\right)`, :math:`\Psi^{t,t+\tau} u = \frac{1}{3} u +
    \frac{2}{3}\left(u^{(2)} + \tau f(t + \frac{\tau}{2},
    u^{(2)})\right)`: a convex combination of forward Euler steps, the usual
    integrator of explicit discontinuous Galerkin schemes. The tableau is
    stored in ``float64``, and so is the Shu–Osher form above (``alpha =
    [[1, 0, 0], [3/4, 1/4, 0], [1/3, 0, 2/3]]``), which a stage hook that
    replaces stage values follows: with a hook that maps the states of a
    convex set into it (a positivity limiter), every stage is a convex
    combination of forward Euler steps from states of the set, so a forward
    Euler step that stays in the set under a time-step restriction makes the
    whole step stay in it under the same restriction (Gottlieb, Shu and
    Tadmor, SIAM Rev. 43, 2001).

    Parameters
    ----------
    f : collections.abc.Callable, optional
        The right-hand side ``f(t, u)``; :meth:`forward` returns it. Without
        it, override :meth:`forward` in a subclass (a subclass that does
        ignores ``f``); with neither, :meth:`forward` returns ``u``.
    stage_hook : callable or sequence of callables, optional
        Keyword-only: a stage hook ``hook(t, u, stage)`` (see
        :class:`~tensormesh.ode.ExplicitRungeKutta`), called with ``u``, the
        two inner stage values and the new state.

    Raises
    ------
    TypeError
        If ``f`` is neither callable nor ``None``, or ``stage_hook`` is not a
        stage hook.

    Examples
    --------
    .. code-block:: python

        import torch
        from tensormesh.ode import SSPRK3

        stepper = SSPRK3(lambda t, u: -u)
        u = torch.ones(3, dtype=torch.float64)
        u = stepper.step(0.0, u, 0.1)          # ≈ exp(-0.1)
    """
    def __init__(self, f=None, *, stage_hook=None):
        self.f = _check_rhs(f)                    # stored before the base constructor (and __post_init__)
        a = torch.tensor([[0.0, 0.0, 0.0],
                          [1.0, 0.0, 0.0],
                          [0.25, 0.25, 0.0]], dtype=torch.float64)
        b = torch.tensor([1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0], dtype=torch.float64)
        alpha = torch.tensor([[1.0, 0.0, 0.0],
                              [0.75, 0.25, 0.0],
                              [1.0 / 3.0, 0.0, 2.0 / 3.0]], dtype=torch.float64)
        super().__init__(a, b, alpha=alpha, stage_hook=stage_hook)

    def forward(self, t, u):
        r"""``f(t, u)`` if ``f`` was given, else ``u`` (the base right-hand side)."""
        if self.f is None:
            return super().forward(t, u)
        return self.f(t, u)


class RK4(ExplicitRungeKutta):
    r"""The classical four-stage, fourth-order Runge–Kutta scheme.

    .. math::

        \begin{array}{c|c}
        \textbf{c} & \mathfrak{A} \\
        \hline
        & \textbf{b}^\top
        \end{array}
        =
        \begin{array}{c|cccc}
        0 & 0 & 0 & 0 & 0 \\
        \frac{1}{2} & \frac{1}{2} & 0 & 0 & 0 \\
        \frac{1}{2} & 0 & \frac{1}{2} & 0 & 0 \\
        1 & 0 & 0 & 1 & 0 \\
        \hline
        & \frac{1}{6} & \frac{1}{3} & \frac{1}{3} & \frac{1}{6}
        \end{array}

    The tableau is stored in ``float64``. The scheme is not
    strong-stability preserving (no Shu–Osher form with non-negative
    coefficients exists for it): a stage hook that replaces a stage value
    changes only the slope evaluated at it, and the new state is the Butcher
    combination of the slopes, passed to the hook once more.

    Parameters
    ----------
    f : collections.abc.Callable, optional
        The right-hand side ``f(t, u)``, as in :class:`SSPRK3`.
    stage_hook : callable or sequence of callables, optional
        Keyword-only: a stage hook (see
        :class:`~tensormesh.ode.ExplicitRungeKutta`).

    Raises
    ------
    TypeError
        If ``f`` is neither callable nor ``None``, or ``stage_hook`` is not a
        stage hook.

    Examples
    --------
    .. code-block:: python

        import torch
        from tensormesh.ode import RK4

        u = RK4(lambda t, u: torch.cos(t) * u).step(0.0, torch.ones(2, dtype=torch.float64), 0.1)
    """
    def __init__(self, f=None, *, stage_hook=None):
        self.f = _check_rhs(f)
        a = torch.tensor([[0.0, 0.0, 0.0, 0.0],
                          [0.5, 0.0, 0.0, 0.0],
                          [0.0, 0.5, 0.0, 0.0],
                          [0.0, 0.0, 1.0, 0.0]], dtype=torch.float64)
        b = torch.tensor([1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0], dtype=torch.float64)
        super().__init__(a, b, stage_hook=stage_hook)

    def forward(self, t, u):
        r"""``f(t, u)`` if ``f`` was given, else ``u`` (the base right-hand side)."""
        if self.f is None:
            return super().forward(t, u)
        return self.f(t, u)


class ImplicitLinearEuler(ImplicitLinearRungeKutta):
    r"""
    .. math::

        \begin{array}{c|c}
        \textbf{c} & \mathfrak{A} \\
        \hline
        & \textbf{b}^\top
        \end{array}
        =
        \begin{array}{c|c}
        1 & 1 \\ 
        \hline 
        & 1
        \end{array}

    .. math::

        \Psi^{t,t+\tau}\textbf{u} \approx \textbf{w}\quad \textbf{w}=\textbf{u}+\tau\textbf{f}(t+\tau,\textbf{w})

    Examples
    --------

    .. math::

        \frac{\text{d}u}{\text{d}t} = u 

    .. code-block:: python

        import torch
        from tensormesh.ode import ImplicitLinearEuler

        u0 = torch.rand(4).double()
        dt = 0.1
        ut_gt = (1/(1-dt)) * u0
        ut_my = ImplicitLinearEuler().step(0, u0, dt)
        assert torch.allclose(ut_gt, ut_my), f"expected {ut_gt}, got {ut_my}"

    """
    def __init__(self):
        a = torch.ones(1, 1)
        b = torch.ones(1)
        super().__init__(a, b)

class MidPointLinearEuler(ImplicitLinearRungeKutta):
    r"""
    .. math::

        \begin{array}{c|c}
        \textbf{c} & \mathfrak{A} \\
        \hline
        & \textbf{b}^\top
        \end{array}
        =
        \begin{array}{c|c}
        \frac{1}{2} & \frac{1}{2} \\ 
        \hline 
        & 1
        \end{array}

    .. math::

        \Psi^{t,t+\tau}\textbf{u} \approx \textbf{w}\quad \textbf{w} = \textbf{u} +\tau \textbf{f}\left(t+\frac{\tau}{2},\frac{\textbf{w}+\textbf{u}}{2}\right)

    Examples
    --------

    .. math::

        \frac{\text{d} u}{\text{d} t} = u 

    .. code-block:: python

        import torch
        from tensormesh.ode import MidPointLinearEuler

        u0 = torch.rand(4)
        dt = 0.1
        ut_gt = ((dt+2)/(2-dt)) * u0
        ut_my = MidPointLinearEuler().step(0, u0, dt)
        assert torch.allclose(ut_gt, ut_my), f"expected {ut_gt}, got {ut_my}"

    """
    def __init__(self):
        a = torch.ones(1, 1) / 2
        b = torch.ones(1)
        super().__init__(a, b)