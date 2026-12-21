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
        ``u^(s)`` the new state; ``β`` follows from the tableau (see the
        notes). It decides how a stage value replaced by a stage hook enters
        the later stages; without it a replaced value enters only the slope
        evaluated at it.
    stage_hook : Callable or sequence of Callable, optional
        Keyword-only. ``hook(t, u, stage)``, called with every stage value
        and with the new state (see :meth:`stage` and
        :class:`~tensormesh.ode.Stage`); a sequence is applied in order.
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
    same, bitwise, as without it. A hook that replaces ``u^(i)`` by
    ``ũ^(i)`` (a limiter) changes the stage value that the slope ``k_i`` is
    evaluated at, and the later stages follow the Shu–Osher form with the
    replaced values, ``u^(m) = Σ_j (α_mj ũ^(j) + τ β_mj k_j)``, a replaced
    ``u0`` the base of every stage. For a strong-stability-preserving
    scheme (``α, β >= 0``) that is a convex combination of forward Euler
    steps ``ũ^(j) + τ (β_mj / α_mj) k_j``, which so keeps a property that
    every such step and the hook keep (positivity, say). ``β_mj = A_mj -
    Σ_{j < l < m} α_ml A_lj``, with ``A`` the rows of ``a`` and then ``b``,
    makes the form equal to the Butcher form; a ``β_mj`` at the level of
    the round-off of that sum is taken as zero. Until a hook replaces a
    stage value ``u^(i)``, ``i >= 1``, the stages are evaluated in the
    Butcher form (so that a hook that replaces nothing changes nothing,
    bitwise); from then on in the Shu–Osher form, each forward Euler step
    first, so that a slope with ``β_mj = 0`` does not enter ``u^(m)`` at
    all: added and subtracted, a slope much larger than a stage value near
    zero (a vacuum) would wipe out its digits. The steps are combined as
    ``v_b + Σ_{j ≠ b} α_mj (v_j - v_b)``, ``v_b`` the step of the largest
    weight, so that the weights sum to one exactly (``1/3 + 2/3`` does
    not in ``float64``) and a conservative right-hand side keeps the sums
    of the state to round-off, as in the Butcher form. Without ``alpha``
    (``α_i0 = 1``, the Butcher form) a replaced value enters only the slope
    evaluated at it.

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
        # the terms of the Shu-Osher form of every stage value (None without alpha), read once
        self._shu_osher = _shu_osher_form(a, b, self.alpha)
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
        stage : tensormesh.ode.Stage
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
        """:meth:`step` with the stage hook: the stage values in Butcher form until the hook replaces one (``i >= 1``),
        then in the Shu-Osher form with the replaced values (with ``alpha``; see the class notes)."""
        s = self.s
        # None without alpha, or for a subclass that set a and b without the base constructor: the Butcher form
        form = self.__dict__.get("_shu_osher")
        u0 = self.stage(t0 + c[0] * h, u0, Stage(0, s, t0, h))
        values, k = [u0], []                             # the stage values the slopes are evaluated at, the slopes
        replaced = False                                 # a stage value i >= 1 replaced: the Shu-Osher form from now on
        for i in range(s):
            if i:
                if replaced:
                    u = _shu_osher_stage(form[i], values, k, h)
                else:
                    terms = [a[i, j] * k[j] for j in range(i) if a_nonzero[i][j]]
                    u = u0 + h * _sum(terms) if terms else u0
                new = self.stage(t0 + c[i] * h, u, Stage(i, s, t0, h))
                replaced = replaced or (new is not u and form is not None)
                u = new
                values.append(u)
            else:
                u = u0
            k.append(self.forward(t0 + c[i] * h, u))
        if replaced:
            u = _shu_osher_stage(form[s], values, k, h)
        else:
            terms = [b[i] * k[i] for i in range(s) if b_nonzero[i]]
            u = u0 + h * _sum(terms) if terms else u0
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


def _shu_osher_form(a, b, alpha):
    r"""The terms of the Shu–Osher form of the tableau ``(a, b)`` with the weights ``alpha`` (``None`` without them).

    ``form[m]``, ``1 <= m <= s`` (``m = s``: the new state), is ``(steps,
    slopes)``: ``steps`` lists ``(j, α_mj, γ_mj)`` for every ``α_mj != 0``,
    the term ``α_mj (u^(j) + γ_mj τ k_j)`` (a forward Euler step of size
    ``γ_mj τ``, ``γ_mj = β_mj / α_mj``, from ``u^(j)``), and ``slopes`` lists
    ``(j, β_mj)`` for every ``β_mj != 0`` with ``α_mj = 0``, the term ``τ
    β_mj k_j``. ``β_mj = A_mj - Σ_{j < l < m} α_ml A_lj`` (``A`` the rows of
    ``a`` and then ``b``), computed in ``float64``; a value within the bound
    of the round-off of that sum is zero.
    """
    if alpha is None:
        return None
    s = alpha.shape[0]
    rows = a.detach().to(device="cpu", dtype=torch.float64).tolist()
    rows.append(b.detach().to(device="cpu", dtype=torch.float64).tolist())
    weights = alpha.tolist()
    eps = torch.finfo(torch.float64).eps
    form = [None]
    for m in range(1, s + 1):
        steps, slopes = [], []
        for j in range(m):
            parts = [weights[m - 1][l] * rows[l][j] for l in range(j + 1, m)]
            beta = rows[m][j] - sum(parts)
            if abs(beta) <= 4 * (m + 1) * eps * (abs(rows[m][j]) + sum(abs(p) for p in parts)):
                beta = 0.0
            weight = weights[m - 1][j]
            if weight != 0.0:
                steps.append((j, weight, beta / weight))
            elif beta != 0.0:
                slopes.append((j, beta))
        form.append((steps, slopes))
    return form


def _shu_osher_stage(form, values, k, h):
    """``u^(m) = Σ_j α_mj (ũ^(j) + γ_mj τ k_j) + Σ_j τ β_mj k_j``, out of place, from the terms ``form`` of
    :func:`_shu_osher_form` (coefficients 1 and 0 skipped), the stage values ``values`` and the slopes ``k``.

    The forward Euler steps ``v_j = ũ^(j) + γ_mj τ k_j`` are combined as ``v_b + Σ_{j ≠ b} α_mj (v_j - v_b)``,
    ``b`` the step of the largest weight: the weights then sum to one exactly (``1/3 + 2/3`` of ``SSPRK3`` is ``1 -
    5.6e-17`` in ``float64``, which a sum term by term would take from the state in every step), and the state is
    rounded once, so that a conservative right-hand side keeps the sums of the state to round-off, as in the Butcher
    form."""
    steps, slopes = form
    forward = []
    for j, weight, ratio in steps:
        v = values[j]
        if ratio != 0.0:
            v = v + (h * k[j] if ratio == 1.0 else (ratio * h) * k[j])
        forward.append((weight, v))
    b = max(range(len(forward)), key=lambda i: forward[i][0])          # the first of the largest weight
    base = forward[b][1]
    terms = [weight * (v - base) for i, (weight, v) in enumerate(forward) if i != b]
    terms += [(beta * h) * k[j] for j, beta in slopes]
    return base + _sum(terms) if terms else base
