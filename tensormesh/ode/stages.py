r"""Stage hooks: a callable that sees, and may replace, every stage value of a time step.

A *stage hook* is a callable ``hook(t, u, stage)`` that an integrator calls
with every state at which it is about to evaluate its right-hand side, and
with the new state at the end of the step:

* ``t`` is the time of that state (a 0-d tensor in the dtype of the state, on
  its device);
* ``u`` the state, of the shape of the integrator's ``u0``;
* ``stage`` a :class:`Stage`: its index (``0, …, stage.count - 1`` the
  stage values, ``stage.count`` the state at the end), the number of stages
  of the scheme, and the start and size of the step.

The hook returns the state to continue with: ``None`` or ``u`` itself to keep
it (a check), or a new tensor of the same shape, dtype and device in its
place (a limiter, a projection). A hook raises to stop the step, which is how
a check reports a failure before the right-hand side is evaluated at a state
it cannot handle.

The protocol is the same for every integrator, so a hook written for
:class:`~tensormesh.ode.ExplicitRungeKutta` serves an implicit or
implicit-explicit integrator too: such an integrator calls it with each stage
value once that value is known (after the solve of an implicit stage), before
any right-hand side is evaluated at it, and with the new state at the end of
the step. How a replaced stage value enters the later stages is the
integrator's business (see :class:`~tensormesh.ode.ExplicitRungeKutta`).
"""
from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple, Union

import torch

__all__ = ["Stage", "StageHook", "call_stage_hook", "check_stage_hook"]

#: a stage hook: ``hook(t, u, stage) -> None or a state``
StageHook = Callable[[torch.Tensor, torch.Tensor, "Stage"], Optional[torch.Tensor]]


@dataclass(frozen=True)
class Stage:
    r"""Where a stage hook is called within a time step (immutable).

    Attributes
    ----------
    index : int
        ``0, …, count - 1`` for the stage values, in the order of the
        scheme, ``count`` for the state at the end of the step. Stage value
        ``0`` is the state at the start of the step when the first stage is
        explicit (every scheme of
        :class:`~tensormesh.ode.ExplicitRungeKutta`); when it is implicit (a
        DIRK or IMEX scheme with ``a_11 != 0``) it is the result of the
        first solve, and the state at the start of the step is no stage
        value.
    count : int
        The number of stages ``s`` of the scheme.
    start : float or torch.Tensor
        The time ``t0`` at the start of the step, as given to ``step``.
    step : float or torch.Tensor
        The step size ``dt``, as given to ``step``.
    """
    index: int
    count: int
    start: Union[float, torch.Tensor]
    step: Union[float, torch.Tensor]

    @property
    def final(self) -> bool:
        """Whether this is the state at the end of the step."""
        return self.index == self.count

    def describe(self) -> str:
        """A short description for messages: ``"stage 2 of 3 of the step from t = 0 with dt = 0.01"``."""
        where = "the end" if self.final else f"stage {self.index + 1} of {self.count}"
        return f"{where} of the step from t = {_number(self.start):.9g} with dt = {_number(self.step):.9g}"


def _number(value) -> float:
    if isinstance(value, torch.Tensor):
        return float(value.detach())
    return float(value)


def check_stage_hook(hook) -> Optional[Union[StageHook, Tuple[StageHook, ...]]]:
    r"""``hook`` validated: ``None``, a callable, or a sequence of callables (a tuple, applied in order).

    Raises
    ------
    TypeError
        For anything else (a tensor, a string, a sequence holding a
        non-callable).
    """
    if hook is None:
        return None
    if callable(hook) and not isinstance(hook, torch.Tensor):
        return hook
    if isinstance(hook, Sequence) and not isinstance(hook, (str, bytes)):
        hooks = tuple(hook)
        bad = [type(h).__name__ for h in hooks if not callable(h) or isinstance(h, torch.Tensor)]
        if bad:
            raise TypeError(f"stage_hook: every hook of a sequence must be a callable hook(t, u, stage), got {bad}")
        return hooks if hooks else None
    raise TypeError(f"stage_hook must be None, a callable hook(t, u, stage) or a sequence of them, got "
                    f"{type(hook).__name__}")


def call_stage_hook(hook, t, u: torch.Tensor, stage: Stage) -> torch.Tensor:
    r"""Apply a stage hook (or a tuple of them, in order) to ``u``: the state to continue with.

    ``None`` from a hook, or ``u`` itself, keeps the state (the same tensor
    object is returned, so a check costs no copy and leaves the results
    bitwise unchanged); a tensor replaces it.

    Raises
    ------
    TypeError
        If a hook returns something other than ``None`` or a tensor.
    ValueError
        If a hook returns a tensor of another shape, dtype or device.
    """
    if hook is None:
        return u
    for h in (hook if isinstance(hook, tuple) else (hook,)):
        out = h(t, u, stage)
        if out is None or out is u:
            continue
        if not isinstance(out, torch.Tensor):
            raise TypeError(f"a stage hook must return None or the state (a tensor), got {type(out).__name__} from "
                            f"{_name(h)} at {stage.describe()}")
        if out.shape != u.shape or out.dtype != u.dtype or out.device != u.device:
            raise ValueError(f"a stage hook must return a state of the shape, dtype and device of its argument "
                             f"({list(u.shape)}, {u.dtype}, {u.device}), got ({list(out.shape)}, {out.dtype}, "
                             f"{out.device}) from {_name(h)} at {stage.describe()}")
        u = out
    return u


def _name(hook) -> str:
    return getattr(hook, "__qualname__", None) or type(hook).__name__

