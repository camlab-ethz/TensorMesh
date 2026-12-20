import torch
from tensormesh.sparse import SparseMatrix

from .stages import Stage, call_stage_hook, check_stage_hook


class ExplicitRungeKutta:
    r"""Base class for explicit Runge-Kutta schemes.

    Integrates the ODE

    .. math::

       \frac{\partial u}{\partial t} = f(t, u)

    with a user-supplied right-hand side :meth:`forward`. The scheme is
    encoded by its Butcher tableau ``(a, b)`` and a single :meth:`step`
    advances one time step.

    Parameters
    ----------
    a : torch.Tensor
        2D tensor of shape ``[s, s]``; should be lower triangular.

        .. math::

            a = \begin{bmatrix}
            0 & \cdots & 0 & 0 \\
            a_{21} & \cdots & 0 & 0 \\
            \vdots & \ddots & \vdots & \vdots \\
            a_{s1} & \cdots & a_{s,s-1} & 0
            \end{bmatrix}

    b : torch.Tensor
        1D tensor of shape ``[s]`` with :math:`\sum_i b_i = 1`.
    alpha : torch.Tensor, optional
        Keyword-only. The coefficients ``α`` of a Shu–Osher form of the
        scheme, ``[s, s]``, lower triangular with rows summing to one: row
        ``i - 1`` holds the weights ``α_ij`` of the stage values ``u^(j)``
        (``u^(0) = u0``) in ``u^(i) = Σ_j (α_ij u^(j) + τ β_ij k_j)``,
        ``u^(s)`` the new state; ``β`` follows from the tableau. It decides
        how a stage value replaced by a stage hook enters the later stages
        (see the notes); without it a replaced value enters only the slope
        evaluated at it.
    stage_hook : callable or sequence of callables, optional
        Keyword-only. ``hook(t, u, stage)``, called with every stage value
        and with the new state (see :meth:`stage` and
        :mod:`tensormesh.ode.stages`); a sequence is applied in order.
        Assignable as the attribute :attr:`stage_hook`.

    Attributes
    ----------
    a, b, c : torch.Tensor
        The tableau (``c`` the row sums of ``a``).
    s : int
        The number of stages.
    alpha : torch.Tensor or None
        ``α`` of the Shu–Osher form, as given (``float64``).
    stage_hook
        ``None``, a callable or a tuple of callables (validated on
        assignment).

    Notes
    -----
    *Stage hooks.* With a stage hook (or an override of :meth:`stage`),
    :meth:`step` calls ``stage(t_i, u^(i), Stage(i, s, t0, dt))`` with every
    stage value ``u^(i)``, ``i = 0, …, s - 1``, before the right-hand side
    is evaluated at it (``u^(0) = u0``, ``t_i = t0 + c_i dt``), and with the
    new state (``i = s``, ``t_s = t0 + dt``), whose result it returns. A hook
    that returns ``None`` or its argument changes nothing: the step is the
    same, bitwise, as without it. A hook that replaces ``u^(i)`` by ``ũ^(i)
    = u^(i) + δ_i`` (a limiter) changes the stage value that the slope
    ``k_i`` is evaluated at, and the later stages follow the Shu–Osher form
    with the replaced values, ``u^(i) = Σ_j (α_ij ũ^(j) + τ β_ij k_j)``: a
    replaced ``u0`` is the base of every stage, and ``δ_i`` (``i >= 1``)
    enters ``u^(m)``, ``m > i``, with the weight ``G_mi = α_mi + Σ_{i < j <
    m} α_mj G_ji``, which is how the convex combinations of a
    strong-stability-preserving scheme keep a property that every forward
    Euler stage and the hook keep (positivity, say). Without ``alpha``
    (``α_i0 = 1``, the Butcher form) ``G = 0``.

    Examples
    --------
    Solve :math:`\frac{\mathrm{d}u}{\mathrm{d}t} = u` with explicit Euler:

    .. code-block:: python

        import torch
        from tensormesh.ode import ExplicitRungeKutta

        class MyExplicitRungeKutta(ExplicitRungeKutta):
            def forward(self, t, u):
                return u

        a = torch.zeros(1, 1)
        b = torch.ones(1)
        u0 = torch.rand(4)
        dt = 0.1
        ut = MyExplicitRungeKutta(a, b).step(0, u0, dt)
    """
    def __init__(self, a, b, *, alpha=None, stage_hook=None):
        assert a.dim() == 2, f"expected a to be 2D tensor, got {a.dim()}"
        assert b.dim() == 1, f"expected b to be 1D tensor, got {b.dim()}"
        assert a.shape[0] == a.shape[1], f"expected a to be square, got {a.shape}"
        assert a.shape[0] == b.shape[0], f"expected a and b to have same shape, got {a.shape} and {b.shape}"
        assert torch.allclose(b.sum(), torch.tensor(1.0, dtype=b.dtype)), \
            f"expected b to sum to 1, got {b.sum()}"
        assert torch.allclose(a.tril(), a), f"expected a to be lower triangular, got {a}"
        
        self.a = a
        self.b = b
        self.c = a.sum(dim=1)
        self.s = b.shape[0]
        # the non-zero pattern of the tableau, read once: step skips the zero coefficients
        self._nonzero = ((a != 0).tolist(), (b != 0).tolist())
        self.alpha = _check_alpha(alpha, self.s)
        # G of the class notes, as nested lists of floats: _propagation[m][i] is the weight of the change of stage i
        # in the stage value m (m = s: the new state)
        self._propagation = _propagation(self.alpha, self.s)
        self.stage_hook = stage_hook                     # validated by __setattr__
        self.__post_init__()

    def __setattr__(self, name, value):
        if name == "stage_hook":
            value = check_stage_hook(value)
        super().__setattr__(name, value)

    def __post_init__(self):
        """Hook for subclasses to precompute values after ``__init__``.

        Default is a no-op. Subclasses that need to cache derived data
        from ``a`` / ``b`` may override.
        """
        pass


    def forward(self, t, u):
        r"""Right-hand side of the ODE.

        .. math::

           \frac{\partial u}{\partial t} = f(t, u)

        Default returns ``u`` (i.e. :math:`f(t, u) = u`); subclasses are
        expected to override.

        Parameters
        ----------
        t : float or torch.Tensor
            Current time; :meth:`step` passes a 0-d tensor.
        u : torch.Tensor
            State, of the shape of the ``u0`` given to :meth:`step` (any
            shape).

        Returns
        -------
        torch.Tensor
            :math:`f(t, u)`, same shape as ``u``.
        """
        return u

    def stage(self, t, u, stage):
        r"""The stage hook: the state to continue with at a stage of :meth:`step`.

        Default: :attr:`stage_hook` applied to ``u`` (``u`` itself without
        one); subclasses may override it. Called only when the integrator
        has a stage hook or overrides this method.

        Parameters
        ----------
        t : torch.Tensor
            The time of the stage value, a 0-d tensor in the dtype of the
            state on its device.
        u : torch.Tensor
            The stage value (the new state when ``stage.final``).
        stage : tensormesh.ode.stages.Stage
            Its index, the number of stages, the start and size of the step.

        Returns
        -------
        torch.Tensor
            ``u`` itself, or a tensor of its shape, dtype and device in its
            place.
        """
        return call_stage_hook(self.__dict__.get("stage_hook"), t, u, stage)

    def step(self, t0, u0, dt):
        r"""Advance one explicit Runge-Kutta step from ``t0`` to ``t0 + dt``.

        .. math::

            k_i &= f\!\left(t_0 + c_i\,\tau,\ u_0 + \tau \sum_{j=1}^{s} a_{ij}\,k_j\right) \\
            \Psi^{t_0,\,t_0 + \tau} u_0 &= u_0 + \tau \sum_{i=1}^{s} b_i\,k_i

        The stages are combined out of place, so a step is differentiable,
        also twice, with respect to ``u0``, ``dt`` and whatever
        :meth:`forward` depends on, and ``u0`` may have any shape (0-d
        included). Terms with a zero coefficient ``a_ij`` or ``b_i`` are
        skipped.

        Parameters
        ----------
        t0 : float or torch.Tensor
            Initial time.
        u0 : torch.Tensor
            Initial state, any shape; :meth:`forward` receives and returns
            that shape.
        dt : float or torch.Tensor
            Time step :math:`\tau`.

        Returns
        -------
        torch.Tensor
            State at time :math:`t_0 + \mathrm{d}t`, same shape as ``u0``.

        Notes
        -----
        The tableau is converted to the dtype and device of ``u0``; the stage
        times ``t0 + c_i * dt`` are 0-d tensors of that dtype on that device.
        With a stage hook, see the class notes: it sees every stage value and
        the new state, and may replace them.
        """
        a = self.a.type(u0.dtype).to(u0.device)
        b = self.b.type(u0.dtype).to(u0.device)
        c = self.c.type(u0.dtype).to(u0.device)
        pattern = self.__dict__.get("_nonzero")
        if pattern is None:              # a subclass that set a and b without the base constructor
            pattern = self._nonzero = ((self.a != 0).tolist(), (self.b != 0).tolist())
        a_nonzero, b_nonzero = pattern
        h = dt
        if self.__dict__.get("stage_hook") is None and type(self).stage is ExplicitRungeKutta.stage:
            k = []
            for i in range(self.s):
                terms = [a[i, j] * k[j] for j in range(i) if a_nonzero[i][j]]
                if terms:
                    u = u0 + h * _sum(terms)
                else:
                    u = u0
                k.append(self.forward(t0 + c[i] * h, u))
            terms = [b[i] * k[i] for i in range(self.s) if b_nonzero[i]]
            if not terms:
                return u0
            return u0 + h * _sum(terms)
        return self._hooked_step(t0, u0, dt, a, b, c, a_nonzero, b_nonzero)

    def _hooked_step(self, t0, u0, h, a, b, c, a_nonzero, b_nonzero):
        """:meth:`step` with the stage hook: the stage values in Butcher form plus the propagated changes of the hook."""
        s = self.s
        propagation = self.__dict__.get("_propagation")
        if propagation is None:                          # a subclass that set a and b without the base constructor
            propagation = _propagation(None, s)
        changes = []                                     # (i, δ_i) of the stage values i >= 1 the hook replaced

        def changed(m, u):
            for i, delta in changes:
                weight = propagation[m][i]
                if weight != 0.0:
                    u = u + weight * delta
            return u

        u0 = self.stage(t0 + c[0] * h, u0, Stage(0, s, t0, h))
        k = []
        for i in range(s):
            if i:
                terms = [a[i, j] * k[j] for j in range(i) if a_nonzero[i][j]]
                u = changed(i, u0 + h * _sum(terms) if terms else u0)
                new = self.stage(t0 + c[i] * h, u, Stage(i, s, t0, h))
                if new is not u:
                    changes.append((i, new - u))
                u = new
            else:
                u = u0
            k.append(self.forward(t0 + c[i] * h, u))
        terms = [b[i] * k[i] for i in range(s) if b_nonzero[i]]
        u = changed(s, u0 + h * _sum(terms) if terms else u0)
        return self.stage(t0 + torch.ones_like(c[0]) * h, u, Stage(s, s, t0, h))


def _sum(terms):
    """The sum of a non-empty list of tensors, out of place, in the order given."""
    total = terms[0]
    for term in terms[1:]:
        total = total + term
    return total


def _check_alpha(alpha, s: int):
    r"""``α`` of a Shu–Osher form as a ``float64`` CPU tensor ``[s, s]`` (``None`` stays ``None``).

    Raises
    ------
    TypeError
        If ``alpha`` is not a real tensor, array or nested sequence.
    ValueError
        If it is not ``[s, s]``, not finite, not lower triangular, or a row
        does not sum to one.
    """
    if alpha is None:
        return None
    if isinstance(alpha, torch.Tensor):
        if alpha.dtype == torch.bool or alpha.is_complex():
            raise TypeError(f"alpha must be real, got a {alpha.dtype} tensor")
        value = alpha.detach().to(device="cpu", dtype=torch.float64).clone()
    else:
        try:
            value = torch.as_tensor(alpha, dtype=torch.float64)
        except (TypeError, ValueError, RuntimeError):
            raise TypeError(f"alpha must be a real tensor, array or nested sequence [s, s], got "
                            f"{type(alpha).__name__}") from None
    if tuple(value.shape) != (s, s):
        raise ValueError(f"alpha must have the shape [s, s] = [{s}, {s}], got {list(value.shape)}")
    if not bool(torch.isfinite(value).all()):
        raise ValueError("alpha must be finite")
    if bool((value.triu(1) != 0).any()):
        raise ValueError(f"alpha must be lower triangular (row i - 1 weighs the stage values u^(0) ... u^(i - 1) "
                         f"of u^(i)), got {value.tolist()}")
    sums = value.sum(1)
    if not bool(((sums - 1).abs() <= 1e-12).all()):
        raise ValueError(f"every row of alpha must sum to one, got the row sums {sums.tolist()}")
    return value


def _propagation(alpha, s: int):
    r"""``G`` of the notes of :class:`ExplicitRungeKutta` as nested lists: ``G[m][i]``, ``1 <= i < m <= s``.

    ``G[m][i] = α_mi + Σ_{i < j < m} α_mj G[j][i]``, with ``α_mj`` the weight
    of ``u^(j)`` in ``u^(m)`` (row ``m - 1`` of ``alpha``); all zeros without
    ``alpha``.
    """
    G = [[0.0] * (s + 1) for _ in range(s + 1)]
    if alpha is None:
        return G
    A = alpha.tolist()
    for m in range(1, s + 1):
        for i in range(1, m):
            G[m][i] = A[m - 1][i] + sum(A[m - 1][j] * G[j][i] for j in range(i + 1, m))
    return G



