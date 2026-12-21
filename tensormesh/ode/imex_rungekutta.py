r"""Implicit-explicit (additive) Runge–Kutta schemes for ``du/dt = f_E(t, u) + f_I(t, u)``."""
import math

import torch

from .stages import Stage, call_stage_hook, check_stage_hook

__all__ = ["ImplicitExplicitRungeKutta", "ARS222", "ARS232", "ARK324L2SA"]


class ImplicitExplicitRungeKutta:
    r"""Base class of implicit-explicit (IMEX, additive) Runge–Kutta schemes.

    Integrates

    .. math::

        \frac{\mathrm{d}u}{\mathrm{d}t} = f_E(t, u) + f_I(t, u)

    with the explicit part ``f_E`` (the non-stiff terms, such as convection)
    treated explicitly and the implicit part ``f_I`` (the stiff terms, such
    as diffusion) implicitly, by two Runge–Kutta tableaus with the same
    nodes ``c``: ``a_explicit`` strictly lower triangular and ``a_implicit``
    lower triangular (diagonally implicit). Stage ``i`` and the new state are

    .. math::

        U_i &= u_0 + \tau \sum_{j < i} a^E_{ij} f_E(t_j, U_j) + \tau \sum_{j \le i} a^I_{ij} f_I(t_j, U_j),
        \qquad t_j = t_0 + c_j \tau, \\
        u_1 &= u_0 + \tau \sum_i \left(b^E_i f_E(t_i, U_i) + b^I_i f_I(t_i, U_i)\right).

    A stage with ``a_ii = a^I_ii != 0`` is a solve, ``U_i - τ a_ii f_I(t_i,
    U_i) = r_i`` with the known part ``r_i``, which :meth:`solve` does; the
    implicit slope of such a stage is then taken from the solve, ``τ f_I(t_i,
    U_i) = (U_i - r_i) / a_ii``, which saves an evaluation of ``f_I`` and
    does not multiply the error of the solve by the stiffness of ``f_I``
    (as an evaluation of ``f_I`` at ``U_i`` would). When the rows ``b`` are the
    last rows of the tableaus (a stiffly accurate scheme, such as
    :class:`ARS222`), the new state is the last stage value. Terms with a
    zero coefficient are skipped, and so are the slopes that no later stage
    and no ``b`` uses.

    Parameters
    ----------
    a_explicit : array_like
        ``[s, s]``, strictly lower triangular.
    b_explicit : array_like
        ``[s]``, summing to one.
    a_implicit : array_like
        ``[s, s]``, lower triangular, with the row sums of ``a_explicit``
        (the same nodes ``c``) and ``a_implicit[0, 0] = 0``: the first stage
        is explicit, as its node ``c_0 = 0`` requires.
    b_implicit : array_like
        ``[s]``, summing to one.
    explicit, implicit : collections.abc.Callable, optional
        Keyword-only: ``f_E(t, u)`` and ``f_I(t, u)``, returned by
        :meth:`explicit` and :meth:`implicit` (a subclass may override those
        instead). An explicit part that is neither given nor overridden is
        zero and is not evaluated. There is an implicit part when
        ``implicit`` or ``solve`` is given (or :meth:`implicit` or
        :meth:`solve` overridden). ``f_I`` itself is evaluated only for a
        stage that is not solved and whose implicit slope is used (the first
        stage of :class:`ARK324L2SA`) and for a solved stage value that a
        stage hook replaces; there ``implicit`` is required, and ``solve``
        alone raises :class:`TypeError` (at construction for a stage that is
        not solved, in :meth:`step` for a replaced one). :class:`ARS222` and
        :class:`ARS232` need ``solve`` only.
    solve : collections.abc.Callable, optional
        Keyword-only: ``solve(t, h, r)``, returned by :meth:`solve`; by
        default the ``solve`` attribute of ``implicit``, if it has one (see
        :class:`tensormesh.dg.ImplicitDiffusion`).
    stage_hook : Callable or sequence of Callable, optional
        Keyword-only: ``hook(t, u, stage)``, called with every stage value
        and with the new state (see :meth:`stage` and the notes); a sequence
        is applied in order. Assignable as the attribute :attr:`stage_hook`.

    Attributes
    ----------
    a_explicit, b_explicit, a_implicit, b_implicit, c : torch.Tensor
        The tableaus (``float64``, on the CPU); ``c`` the row sums.
    s : int
        The number of stages.
    stiffly_accurate : bool
        Whether ``b_explicit`` and ``b_implicit`` are the last rows of the
        tableaus, so that the new state is the last stage value.
    stage_hook
        ``None``, a callable or a tuple of callables (validated on
        assignment).

    Raises
    ------
    TypeError
        For a tableau that is not a real array, callables that are not
        callable, an implicit part without a solve, a solve without
        ``implicit`` where a stage that is not solved needs ``f_I``, and a
        stage hook that is not one.
    ValueError
        For tableaus of the wrong shape or structure, a nonzero
        ``a_implicit[0, 0]``, rows ``b`` that do not sum to one and nodes
        that differ between the tableaus.

    Notes
    -----
    *Stage hooks* (:class:`~tensormesh.ode.Stage`). With a stage hook (or an
    override of :meth:`stage`) the step calls ``stage(t_i, U_i, Stage(i, s,
    t0, dt))`` with every stage value once it is known, after the solve of
    an implicit stage and before ``f_E`` or ``f_I`` is evaluated at it, and
    with the new state (``i = s``), whose result it returns. Stage value 0 is
    ``u0`` (the first stage is explicit), and a replaced ``u0`` is the base
    of every stage. A stiffly accurate scheme evaluates nothing at its last
    stage value, which is the new state: the hook sees it once, as the new
    state. A hook that returns ``None`` or its argument changes nothing,
    bitwise. A hook that replaces a stage value ``U_i`` by ``Ũ_i`` (a
    limiter) changes the slopes evaluated at it, ``f_E(t_i, Ũ_i)`` and
    ``f_I(t_i, Ũ_i)`` (the implicit one then evaluated by :meth:`implicit`,
    no longer taken from the solve, so a replacing hook needs ``implicit``);
    the later stages are formed in the Butcher form above from ``u0`` and
    the slopes. That is not a convex combination of forward Euler steps of
    the stage values, whatever the coefficients: the
    strong-stability (positivity) argument of the Shu–Osher form of
    :class:`~tensormesh.ode.ExplicitRungeKutta` does not carry over, and a
    hook that keeps every stage value in a convex set (a positivity limiter)
    keeps the slopes well defined but proves nothing about the next stage
    value. See the built-in schemes for their stability properties.

    *Accuracy.* The order of an IMEX scheme holds for non-stiff problems; on
    a stiff part (``τ`` well above ``1 / |f_I'|``) the error is governed by
    the stage order as well (Prothero and Robinson, Math. Comp. 28, 1974),
    and with time-dependent boundary data the order can be reduced
    (Carpenter, Gottlieb, Abarbanel and Don, SIAM J. Sci. Comput. 16, 1995).

    Examples
    --------
    ``du/dt = i ω u - λ u``, the oscillation explicit and the decay implicit
    (``solve`` returns ``U`` with ``U - h f_I(t, U) = r``):

    .. code-block:: python

        import torch
        from tensormesh.ode import ARS222

        omega, lam = 2.0, 1e4
        stepper = ARS222(explicit=lambda t, u: torch.stack([-omega * u[1], omega * u[0]]),
                         implicit=lambda t, u: -lam * u,
                         solve=lambda t, h, r: r / (1 + lam * h))
        u = stepper.step(0.0, torch.tensor([1.0, 0.0], dtype=torch.float64), 0.01)
    """

    def __init__(self, a_explicit, b_explicit, a_implicit, b_implicit, *, explicit=None, implicit=None, solve=None,
                 stage_hook=None):
        aE = _tableau("a_explicit", a_explicit, 2)
        s = aE.shape[0]
        if aE.shape[1] != s:
            raise ValueError(f"a_explicit must be square [s, s], got {list(aE.shape)}")
        bE = _tableau("b_explicit", b_explicit, 1)
        aI = _tableau("a_implicit", a_implicit, 2)
        bI = _tableau("b_implicit", b_implicit, 1)
        for name, value, shape in (("b_explicit", bE, (s,)), ("a_implicit", aI, (s, s)), ("b_implicit", bI, (s,))):
            if tuple(value.shape) != shape:
                raise ValueError(f"{name} must have the shape {list(shape)} (s = {s} stages), got {list(value.shape)}")
        if bool((aE.triu() != 0).any()):
            raise ValueError(f"a_explicit must be strictly lower triangular (an explicit tableau), got {aE.tolist()}")
        if bool((aI.triu(1) != 0).any()):
            raise ValueError(f"a_implicit must be lower triangular (a diagonally implicit tableau), got {aI.tolist()}")
        for name, b in (("b_explicit", bE), ("b_implicit", bI)):
            if abs(float(b.sum()) - 1.0) > 1e-12:
                raise ValueError(f"{name} must sum to one, got {float(b.sum())!r}")
        c, cI = aE.sum(1), aI.sum(1)
        if bool(((c - cI).abs() > 1e-12).any()):
            raise ValueError(f"the tableaus must have the same nodes c (row sums), got {c.tolist()} (explicit) and "
                             f"{cI.tolist()} (implicit)")
        if float(aI[0, 0]) != 0.0:
            raise ValueError(f"a_implicit[0, 0] must be 0: the first stage is explicit (its node c_0 = 0 is that of "
                             f"the strictly lower triangular a_explicit), got {float(aI[0, 0])!r}")
        self.a_explicit, self.b_explicit, self.a_implicit, self.b_implicit, self.c = aE, bE, aI, bI, c
        self.s = s
        self.stiffly_accurate = bool(torch.equal(bE, aE[-1]) and torch.equal(bI, aI[-1]))
        if explicit is not None and not callable(explicit):
            raise TypeError(f"explicit must be a callable f_E(t, u) or None, got {type(explicit).__name__}")
        if implicit is not None and not callable(implicit):
            raise TypeError(f"implicit must be a callable f_I(t, u) or None, got {type(implicit).__name__}")
        if solve is None and implicit is not None:
            solve = getattr(implicit, "solve", None)
        if solve is not None and not callable(solve):
            raise TypeError(f"solve must be a callable solve(t, h, r) or None, got {type(solve).__name__}")
        self.f_explicit, self.f_implicit, self.f_solve = explicit, implicit, solve
        if self._has_implicit_function() and not self._has_solve() and bool((aI.diagonal() != 0).any()):
            raise TypeError("an implicit part needs a solve: pass solve=solve(t, h, r), an implicit part with a solve "
                            "method, or override solve")
        if self._has_solve() and not self._has_implicit_function():
            need_I = self._needed_slopes()[1]
            for i in range(s):
                if need_I[i] and float(aI[i, i]) == 0.0:
                    raise TypeError(f"{type(self).__name__}: stage {i} is not solved and its implicit slope "
                                    f"f_I(t, U_{i}) is used, but the implicit part was given by its solve alone; pass "
                                    f"implicit=f_I(t, u) as well (or override implicit)")
        self.stage_hook = stage_hook                     # validated by __setattr__

    def __setattr__(self, name, value):
        if name == "stage_hook":
            value = check_stage_hook(value)
        super().__setattr__(name, value)

    def _has_explicit(self) -> bool:
        return self.__dict__.get("f_explicit") is not None or \
            type(self).explicit is not ImplicitExplicitRungeKutta.explicit

    def _has_implicit_function(self) -> bool:
        """Whether ``f_I`` can be evaluated: ``implicit`` given or :meth:`implicit` overridden."""
        return self.__dict__.get("f_implicit") is not None or \
            type(self).implicit is not ImplicitExplicitRungeKutta.implicit

    def _has_solve(self) -> bool:
        """Whether a solve was given (or taken from ``implicit``) or :meth:`solve` overridden."""
        return self.__dict__.get("f_solve") is not None or type(self).solve is not ImplicitExplicitRungeKutta.solve

    def _has_implicit(self) -> bool:
        """Whether there is an implicit part: ``f_I``, or a solve for it."""
        return self._has_implicit_function() or self._has_solve()

    def _needed_slopes(self):
        """The stages whose explicit and implicit slopes a later stage or the new state uses.

        The last stage of a stiffly accurate scheme is the new state: none of its slopes is used."""
        s, gsa = self.s, self.stiffly_accurate
        aE, aI = self.a_explicit.tolist(), self.a_implicit.tolist()
        bE, bI = self.b_explicit.tolist(), self.b_implicit.tolist()
        has_explicit, has_implicit = self._has_explicit(), self._has_implicit()
        need_E = [has_explicit and (any(aE[m][i] != 0.0 for m in range(i + 1, s)) or (not gsa and bE[i] != 0.0))
                  for i in range(s)]
        need_I = [has_implicit and (any(aI[m][i] != 0.0 for m in range(i + 1, s)) or (not gsa and bI[i] != 0.0))
                  for i in range(s)]
        return need_E, need_I

    def explicit(self, t, u):
        r"""The explicit part ``f_E(t, u)``: ``explicit`` if it was given, else zero.

        Parameters
        ----------
        t : torch.Tensor
            The time, a 0-d tensor in the dtype of the state on its device.
        u : torch.Tensor
            A state of the shape of ``u0``.
        """
        f = self.__dict__.get("f_explicit")
        return torch.zeros_like(u) if f is None else f(t, u)

    def implicit(self, t, u):
        r"""The implicit part ``f_I(t, u)``: ``implicit`` if it was given, zero without an implicit part.

        Raises :class:`TypeError` when the implicit part was given by its
        solve alone: its ``f_I`` is not known.
        """
        f = self.__dict__.get("f_implicit")
        if f is not None:
            return f(t, u)
        if self._has_solve():
            raise TypeError(f"{type(self).__name__}.implicit: the implicit part was given by its solve alone; pass "
                            f"implicit=f_I(t, u) as well (or override implicit)")
        return torch.zeros_like(u)

    def solve(self, t, h, r):
        r"""The state ``U`` with ``U - h f_I(t, U) = r``: one implicit stage.

        Default: ``solve`` if it was given (or the ``solve`` attribute of
        ``implicit``), ``r`` itself without an implicit part.

        Parameters
        ----------
        t : torch.Tensor
            The time of the stage, a 0-d tensor in the dtype of the state.
        h : float or torch.Tensor
            ``a_ii dt``: a float for a float ``dt``, a tensor for a tensor
            ``dt``. Equal for all stages of a scheme with equal diagonal
            entries and a fixed ``dt``, so that a solver can reuse one
            factorisation.
        r : torch.Tensor
            The known part of the stage, of the shape of ``u0``.

        Returns
        -------
        torch.Tensor
            ``U``, of the shape of ``r``.
        """
        f = self.__dict__.get("f_solve")
        if f is not None:
            return f(t, h, r)
        if not self._has_implicit():
            return r
        raise NotImplementedError(f"{type(self).__name__}.solve: no solve for the implicit part")

    def stage(self, t, u, stage):
        r"""The stage hook: the state to continue with at a stage of :meth:`step`.

        Default: :attr:`stage_hook` applied to ``u`` (``u`` itself without
        one); subclasses may override it. Called only when the integrator
        has a stage hook or overrides this method (see the class notes).
        """
        return call_stage_hook(self.__dict__.get("stage_hook"), t, u, stage)

    def step(self, t0, u0, dt):
        r"""Advance one step from ``t0`` to ``t0 + dt``.

        The stages are combined out of place, so a step is differentiable with
        respect to ``u0``, ``dt`` and whatever the parts and the solve depend
        on (through the solve as the solve is: by the adjoint for a direct
        solve, see :class:`tensormesh.dg.ImplicitDiffusion`). ``u0`` may have
        any shape; the parts and the solve receive and return it.

        Parameters
        ----------
        t0 : float or torch.Tensor
            Initial time.
        u0 : torch.Tensor
            Initial state.
        dt : float or torch.Tensor
            The step ``τ``.

        Returns
        -------
        torch.Tensor
            The state at ``t0 + dt``, of the shape of ``u0``.

        Notes
        -----
        The stage times ``t0 + c_i dt`` are 0-d tensors in the dtype of
        ``u0`` on its device; the coefficients enter as Python floats. With
        a stage hook, see the class notes.
        """
        s = self.s
        aE, aI = self.a_explicit.tolist(), self.a_implicit.tolist()
        bE, bI = self.b_explicit.tolist(), self.b_implicit.tolist()
        c = self.c.to(dtype=u0.dtype, device=u0.device)
        h = dt
        gsa = self.stiffly_accurate
        has_implicit, evaluable = self._has_implicit(), self._has_implicit_function()
        hooked = self.__dict__.get("stage_hook") is not None or type(self).stage is not ImplicitExplicitRungeKutta.stage
        need_E, need_I = self._needed_slopes()
        if hooked:                                       # stage 0 is u0: the first stage is explicit
            u0 = self.stage(t0 + c[0] * h, u0, Stage(0, s, t0, h))
        dE, dI = [None] * s, [None] * s                  # τ f_E and τ f_I at the stage values
        u = u0
        for i in range(s):
            ti = t0 + c[i] * h
            terms = []
            for j in range(i):
                if aE[i][j] != 0.0 and dE[j] is not None:
                    terms.append(dE[j] if aE[i][j] == 1.0 else aE[i][j] * dE[j])
                if aI[i][j] != 0.0 and dI[j] is not None:
                    terms.append(dI[j] if aI[i][j] == 1.0 else aI[i][j] * dI[j])
            r = u0 + _sum(terms) if terms else u0
            solved = has_implicit and aI[i][i] != 0.0
            u = self.solve(ti, aI[i][i] * h, r) if solved else r
            last = gsa and i == s - 1                     # the new state: the hook sees it at the end
            replaced = False
            if hooked and i > 0 and not last:
                new = self.stage(ti, u, Stage(i, s, t0, h))
                replaced = new is not u
                u = new
            if need_E[i]:
                dE[i] = h * self.explicit(ti, u)
            if need_I[i]:
                if solved and not replaced:
                    dI[i] = (u - r) / aI[i][i]
                elif evaluable:
                    dI[i] = h * self.implicit(ti, u)
                else:                                     # a replaced solved stage (an unsolved one: at construction)
                    raise TypeError(f"{type(self).__name__}.step: the stage hook replaced the solved stage value {i}, "
                                    f"so its implicit slope must be evaluated at the new value, but the implicit part "
                                    f"was given by its solve alone; pass implicit=f_I(t, u) as well")
        if not gsa:
            terms = [bE[i] * dE[i] for i in range(s) if bE[i] != 0.0 and dE[i] is not None]
            terms += [bI[i] * dI[i] for i in range(s) if bI[i] != 0.0 and dI[i] is not None]
            u = u0 + _sum(terms) if terms else u0
        if hooked:
            u = self.stage(t0 + torch.ones_like(c[0]) * h, u, Stage(s, s, t0, h))
        return u


def _sum(terms):
    """The sum of a non-empty list of tensors, out of place, in the order given."""
    total = terms[0]
    for term in terms[1:]:
        total = total + term
    return total


def _tableau(name: str, value, dim: int) -> torch.Tensor:
    """``value`` as a finite ``float64`` CPU tensor of ``dim`` dimensions."""
    if isinstance(value, torch.Tensor):
        if value.dtype == torch.bool or value.is_complex():
            raise TypeError(f"{name} must be real, got a {value.dtype} tensor")
        out = value.detach().to(device="cpu", dtype=torch.float64).clone()
    else:
        try:
            out = torch.as_tensor(value, dtype=torch.float64)
        except (TypeError, ValueError, RuntimeError):
            raise TypeError(f"{name} must be a real tensor, array or nested sequence, got "
                            f"{type(value).__name__}") from None
    if out.dim() != dim:
        raise ValueError(f"{name} must have {dim} dimension{'s' if dim > 1 else ''}, got the shape {list(out.shape)}")
    if not bool(torch.isfinite(out).all()):
        raise ValueError(f"{name} must be finite")
    return out


class ARS222(ImplicitExplicitRungeKutta):
    r"""The second-order IMEX scheme (2,2,2) of Ascher, Ruuth and Spiteri.

    From *Implicit-explicit Runge-Kutta methods for time-dependent partial
    differential equations*, Appl. Numer. Math. 25 (1997) 151–167, with
    ``γ = 1 - 1/√2`` and ``δ = 1 - 1/(2γ)``:

    .. math::

        \begin{array}{c|ccc}
        0 & 0 & 0 & 0 \\
        \gamma & \gamma & 0 & 0 \\
        1 & \delta & 1 - \delta & 0 \\
        \hline
        & \delta & 1 - \delta & 0
        \end{array}
        \qquad
        \begin{array}{c|ccc}
        0 & 0 & 0 & 0 \\
        \gamma & 0 & \gamma & 0 \\
        1 & 0 & 1 - \gamma & \gamma \\
        \hline
        & 0 & 1 - \gamma & \gamma
        \end{array}

    (explicit left, implicit right). Per step: two evaluations of ``f_E``
    (at ``u0`` and at the first solve), two solves with the same ``h = γ
    dt``, no evaluation of ``f_I``.

    * Implicit part: the two-stage SDIRK of order 2 (Alexander, SIAM J.
      Numer. Anal. 14, 1977), **L-stable** and stiffly accurate, stage
      order 1; equal diagonal entries, so one factorisation serves both
      solves and every step of a fixed ``dt``.
    * Explicit part: **not SSP** (``δ = -1/√2 < 0``); its stability
      polynomial is ``1 + z + z²/2``, that of every two-stage second-order
      scheme, which contains no point of the imaginary axis but 0
      (``|R(iy)|² = 1 + y⁴/4``). The spectrum of a DG discretisation of
      convection lies close to the imaginary axis, so for
      convection-dominated problems of degree ``p >= 2`` this explicit part
      needs a very small step: on a periodic mesh of 6 × 6 squares (72
      triangles), velocity ``(1, 0.5)``, the largest stable ``cfl`` of
      :meth:`~tensormesh.dg.ConservationLaw.convective_time_step` with
      ``f_I = 0`` was 2.8, 1.9, 0.57 and 0.14 for ``p = 1`` to 4 (from the
      spectrum), and it falls on finer meshes. Use :class:`ARS232` or
      :class:`ARK324L2SA` there; an implicit diffusion that is not small
      damps the modes concerned.
    * The scheme is stiffly accurate as a whole (both ``b`` are the last
      rows): the new state is the second solve, ``u_1`` has ``f_I``
      implicitly in it, and with the L-stable implicit part a very stiff
      ``f_I`` is damped completely: on ``u' = λ_E u + λ_I u`` the
      amplification factor ``R(z_E, z_I)`` (``z = λ dt``) tends to 0 as
      ``z_I → -∞``, whatever ``z_E``. Where the diffusion dominates the
      convection on every mode that the step makes large (a small cell
      Péclet number), steps beyond the explicit limit above therefore stay
      stable: in ``examples/fluid/dg_imex``, ``p = 5``, ``ν = 0.05``, steps
      of up to 80 times the convective bound (``cfl = 40``).

    Parameters
    ----------
    explicit, implicit, solve : collections.abc.Callable, optional
        ``f_E(t, u)``, ``f_I(t, u)`` and ``solve(t, h, r)`` (by default
        ``implicit.solve``), as in :class:`ImplicitExplicitRungeKutta`. The
        scheme does not evaluate ``f_I``, so ``solve`` alone is an implicit
        part (``implicit`` is needed only by a stage hook that replaces the
        first solve).
    stage_hook : Callable or sequence of Callable, optional
        Keyword-only: a stage hook, called with ``u0``, the first solve and
        the new state.

    Examples
    --------
    .. code-block:: python

        import tensormesh.dg
        from tensormesh.ode import ARS222

        diffusion = tensormesh.dg.ImplicitDiffusion(law)          # assembles the diffusive operator once
        stepper = ARS222(lambda t, u: law.convective_rhs(u, t), diffusion)
        dt = 1e-2                                                 # fixed: one factorisation for every step
        u = stepper.step(0.0, u, dt)
    """

    def __init__(self, explicit=None, implicit=None, solve=None, *, stage_hook=None):
        g = 1.0 - 1.0 / math.sqrt(2.0)
        d = 1.0 - 1.0 / (2.0 * g)
        super().__init__([[0.0, 0.0, 0.0], [g, 0.0, 0.0], [d, 1.0 - d, 0.0]], [d, 1.0 - d, 0.0],
                         [[0.0, 0.0, 0.0], [0.0, g, 0.0], [0.0, 1.0 - g, g]], [0.0, 1.0 - g, g],
                         explicit=explicit, implicit=implicit, solve=solve, stage_hook=stage_hook)


class ARS232(ImplicitExplicitRungeKutta):
    r"""The second-order IMEX scheme (2,3,2) of Ascher, Ruuth and Spiteri.

    From the paper of :class:`ARS222`: its implicit part with a third
    explicit stage, ``γ = 1 - 1/√2`` and ``δ = -2√2/3``:

    .. math::

        \begin{array}{c|ccc}
        0 & 0 & 0 & 0 \\
        \gamma & \gamma & 0 & 0 \\
        1 & \delta & 1 - \delta & 0 \\
        \hline
        & 0 & 1 - \gamma & \gamma
        \end{array}
        \qquad
        \begin{array}{c|ccc}
        0 & 0 & 0 & 0 \\
        \gamma & 0 & \gamma & 0 \\
        1 & 0 & 1 - \gamma & \gamma \\
        \hline
        & 0 & 1 - \gamma & \gamma
        \end{array}

    Per step: three evaluations of ``f_E``, two solves with the same ``h =
    γ dt``, no evaluation of ``f_I``.

    * Implicit part: that of :class:`ARS222`, **L-stable** and stiffly
      accurate, stage order 1; one factorisation for both solves.
    * Explicit part: **not SSP** (``δ < 0``). With this ``δ``, ``b^T A
      A 1 = γ² (1 - δ) = 1/6``, so its stability polynomial is ``1 + z +
      z²/2 + z³/6``, that of the three-stage third-order schemes such as
      :class:`~tensormesh.ode.SSPRK3`, whose region contains the segment
      ``|y| <= √3`` of the imaginary axis: on the periodic mesh of
      :class:`ARS222` the largest stable ``cfl`` of the explicit part was
      3.5, 4.0, 4.5 and 4.7 for ``p = 1`` to 4, that of
      :class:`~tensormesh.ode.SSPRK3`. The second-order scheme for
      convection-dominated DG problems.
    * The new state is not the last stage value (the explicit ``b`` is not
      the last explicit row); the implicit part is stiffly accurate, so
      ``u_1`` is the second solve plus explicit increments, one of them
      ``-δ dt f_E(u0)``, which no solve damps: on ``u' = λ_E u + λ_I u``,
      ``R(z_E, z_I) → -δ z_E`` as ``z_I → -∞`` (``|δ| = 0.943``). A mode
      that the diffusion damps strongly grows unless ``|z_E| < 1.06``, so
      the step must stay within the explicit limit also where the diffusion
      dominates. With the spectral radius of the convective operator on the
      periodic DG meshes above, this scalar bound gives ``cfl`` below 1.5 to
      2.1 for ``p = 1`` to 5 (in ``examples/fluid/dg_imex``, ``p = 5``,
      ``ν = 0.05``, the scheme was still stable at ``cfl = 2.5`` and
      diverged at 5). :class:`ARS222` and :class:`ARK324L2SA` damp these
      modes.
    * No scheme of this form has both the segment of the imaginary axis
      and a limit that vanishes. With this implicit part (two solves after
      an explicit first stage) and a three-stage second-order explicit
      part, ``R(z_E, z_I) → z_E (b^E_1 - a^E_{31})`` as ``z_I → -∞``.
      Making that vanish leaves at most ``1 / (16 (1 - γ)) = √2/16 ≈
      0.088`` for ``c_3 = b^T A A 1 = γ a^E_{32} b^E_3``, the coefficient
      of ``z³`` of the explicit stability polynomial ``P`` (the largest at
      ``a^E_{32} = 1/(4γ)``), while the segment needs ``c_3 > 1/8``:
      ``|P(iy)|² = 1 + (1/4 - 2 c_3) y⁴ + c_3² y⁶``. The bound is the same
      for an implicit part that also uses the first stage (a stiffly
      accurate ESDIRK of order 2 with this ``γ`` and any second node).
      :class:`ARS232` has the segment, :class:`ARS222` the vanishing limit,
      and :class:`ARK324L2SA`, with a third solve, both.

    Parameters
    ----------
    explicit, implicit, solve : collections.abc.Callable, optional
        As in :class:`ARS222`: ``solve`` alone is an implicit part
        (``implicit`` is needed only by a stage hook that replaces a solve).
    stage_hook : Callable or sequence of Callable, optional
        Keyword-only: a stage hook, called with ``u0``, the two solves and
        the new state.
    """

    def __init__(self, explicit=None, implicit=None, solve=None, *, stage_hook=None):
        g = 1.0 - 1.0 / math.sqrt(2.0)
        d = -2.0 * math.sqrt(2.0) / 3.0
        super().__init__([[0.0, 0.0, 0.0], [g, 0.0, 0.0], [d, 1.0 - d, 0.0]], [0.0, 1.0 - g, g],
                         [[0.0, 0.0, 0.0], [0.0, g, 0.0], [0.0, 1.0 - g, g]], [0.0, 1.0 - g, g],
                         explicit=explicit, implicit=implicit, solve=solve, stage_hook=stage_hook)


#: ARK3(2)4L[2]SA of Kennedy and Carpenter (2003): the rational coefficients of the paper
_KC_GAMMA = 1767732205903 / 4055673282236
_KC_B = [1471266399579 / 7840856788654, -4482444167858 / 7529755066697, 11266239266428 / 11593286722821, _KC_GAMMA]
_KC_EXPLICIT = [
    [0.0, 0.0, 0.0, 0.0],
    [1767732205903 / 2027836641118, 0.0, 0.0, 0.0],
    [5535828885825 / 10492691773637, 788022342437 / 10882634858940, 0.0, 0.0],
    [6485989280629 / 16251701735622, -4246266847089 / 9704473918619, 10755448449292 / 10357097424841, 0.0],
]
_KC_IMPLICIT = [
    [0.0, 0.0, 0.0, 0.0],
    [_KC_GAMMA, _KC_GAMMA, 0.0, 0.0],
    [2746238789719 / 10658868560708, -640167445237 / 6845629431997, _KC_GAMMA, 0.0],
    list(_KC_B),
]


class ARK324L2SA(ImplicitExplicitRungeKutta):
    r"""The third-order additive Runge–Kutta scheme ARK3(2)4L[2]SA of Kennedy and Carpenter.

    From *Additive Runge–Kutta schemes for convection–diffusion–reaction
    equations*, Appl. Numer. Math. 44 (2003) 139–181: four stages, nodes
    ``c = (0, 2γ, 3/5, 1)``, ``γ ≈ 0.4358665``, the same
    ``b`` for both tableaus (the coefficients are the rational ones of the
    paper, in ``float64``). Per step: four evaluations of ``f_E``, one of
    ``f_I`` (at ``u0``) and three solves with the same ``h = γ dt``.

    * Implicit part: an ESDIRK (explicit first stage), **L-stable** and
      stiffly accurate, stage order 2; equal diagonal entries, so one
      factorisation serves all three solves and every step of a fixed
      ``dt``.
    * Explicit part: four stages of order 3, **not SSP** (``a_42 < 0``);
      the coefficient of ``z⁴`` of its stability polynomial is 0.0286. On
      the periodic mesh of :class:`ARS222` the largest stable ``cfl`` of
      the explicit part was 5.2, 5.8, 6.6 and 6.9 for ``p = 1`` to 4.
    * Coupled: on ``u' = λ_E u + λ_I u``, ``R(z_E, z_I) → 0`` as ``z_I →
      -∞`` (like ``1 / z_I``) whatever ``z_E``, as for :class:`ARS222`: a
      mode that the diffusion damps strongly is damped.
    * The new state is not the last stage value (the explicit ``b`` is not
      the last explicit row), so the hook sees four stage values and the new
      state.

    The embedded second-order method of the paper (for error control) is not
    used.

    Parameters
    ----------
    explicit, implicit, solve : collections.abc.Callable, optional
        As in :class:`ARS222`, but an implicit part needs ``implicit``: the
        scheme evaluates ``f_I`` at ``u0`` (``solve`` alone raises
        :class:`TypeError`).
    stage_hook : Callable or sequence of Callable, optional
        Keyword-only: a stage hook, called with ``u0``, the three solves and
        the new state.
    """

    def __init__(self, explicit=None, implicit=None, solve=None, *, stage_hook=None):
        super().__init__(_KC_EXPLICIT, _KC_B, _KC_IMPLICIT, _KC_B, explicit=explicit, implicit=implicit, solve=solve,
                         stage_hook=stage_hook)
