r"""Admissible states of a conservation law: checks at every point the residual evaluates (experimental).

A law declares the quantities that must stay positive with
:meth:`ConservationLaw.admissibility <tensormesh.dg.ConservationLaw.admissibility>`
(:class:`~tensormesh.dg.CompressibleEuler` and its subclasses: the density and
the pressure). :meth:`ConservationLaw.check_admissible
<tensormesh.dg.ConservationLaw.check_admissible>` evaluates them at every
point set the residual uses (the cell quadrature points, both sides of every
interior facet, the interior side of every boundary facet and the exterior
states the boundary terms use) and raises :class:`InadmissibleStateError`,
with an :class:`AdmissibilityReport` of the worst point, when one of them is
not positive or the state is not finite there. :class:`AdmissibilityCheck` is
the same check as a stage hook of the time integrators of
:mod:`tensormesh.ode`, so that a run stops at the stage where the state left
the admissible set, before the right-hand side is evaluated at it and before a
NaN can appear.

**Experimental:** not part of the API reference yet; the interface may still
change.
"""
import math
import weakref
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import torch

from ..space.evaluate import _version_counter

__all__ = ["AdmissibilityCheck", "AdmissibilityReport", "InadmissibleStateError"]


@dataclass(frozen=True)
class AdmissibilityReport:
    r"""Where a state of a law is not admissible: the worst point of the check.

    Attributes
    ----------
    quantity : str
        The quantity that is not positive (``"density"``, ``"pressure"``, …,
        the keys of :meth:`ConservationLaw.admissibility`), or ``"finite"``
        when the state itself is NaN or infinite there.
    value : float
        Its smallest value (a NaN or infinite component of the state for
        ``"finite"``).
    where : str
        ``"cell"`` (a cell quadrature point), ``"interior facet"``,
        ``"boundary facet"`` (the interior side), ``"exterior state"`` (the
        state a boundary condition gives the numerical flux), ``"viscous
        exterior state"`` (the one it gives the viscous terms), ``"cell
        mean"`` (the mean of a cell, from
        :class:`~tensormesh.dg.PositivityLimiter`) or ``"limiter point"`` (a
        point of the set ``S_K`` of
        :meth:`PositivityLimiter.time_step <tensormesh.dg.PositivityLimiter.time_step>`).
    index : int
        The cell for ``"cell"``, ``"cell mean"`` and ``"limiter point"``,
        otherwise the facet (a row of ``mesh.entities.facets``).
    cell : int
        The cell whose state it is (for an interior facet, the cell on
        ``side``).
    side : str or None
        ``"minus"`` or ``"plus"`` on an interior facet, ``None`` otherwise.
    group : str or None
        The boundary group of a boundary facet or exterior state.
    point : int or None
        The quadrature point (of the cell rule, or of the facet rule), the
        point of ``S_K`` for a limiter point; ``None`` for a cell mean.
    x : tuple of float
        Its physical coordinates (for a cell mean: of the cell's reference
        centroid).
    batch : tuple of int
        The index in the leading batch dimensions of the state (``()``
        without them).
    time : float
        The time of the state.
    stage : tensormesh.ode.Stage or None
        The stage of a time step at which the state was checked (when the
        check ran as a stage hook).
    minima : dict
        ``{quantity: smallest value}`` over every point set, for every
        quantity of the law (NaN where the state is not finite).
    """
    quantity: str
    value: float
    where: str
    index: int
    cell: int
    side: Optional[str]
    group: Optional[str]
    point: Optional[int]
    x: Tuple[float, ...]
    batch: Tuple[int, ...]
    time: float
    stage: object = None
    minima: Dict[str, float] = field(default_factory=dict)

    def message(self) -> str:
        """The report in words, as the message of :class:`InadmissibleStateError`."""
        when = f"t = {self.time:.9g}"
        if self.stage is not None:
            describe = getattr(self.stage, "describe", None)
            when += f" ({describe() if callable(describe) else self.stage})"
        if self.where in ("cell", "limiter point"):
            place = f"cell {self.index}"
        elif self.where == "cell mean":
            place = f"the mean of cell {self.index}"
        elif self.where == "interior facet":
            place = f"interior facet {self.index} ({self.side} side, cell {self.cell})"
        elif self.where == "boundary facet":
            place = f"boundary facet {self.index} (group {self.group!r}, cell {self.cell})"
        else:
            place = f"the {self.where} of boundary facet {self.index} (group {self.group!r}, cell {self.cell})"
        point = ", ".join(f"{c:.6g}" for c in self.x)
        batch = f", batch index {self.batch}" if self.batch else ""
        if self.quantity == "finite":
            what = f"the state is not finite ({self.value})"
        else:
            what = f"{self.quantity} = {self.value:.6g} is not positive"
        minima = ", ".join(f"{k} {v:.6g}" for k, v in self.minima.items())
        if self.point is None:
            at = ""
        elif self.where == "limiter point":
            at = f", point {self.point} of the positivity limiter"
        else:
            at = f", quadrature point {self.point}"
        over = "all cell means" if self.where == "cell mean" else "all points"
        return (f"inadmissible state at {when}: {what} at {place}{at}, x = ({point})"
                f"{batch}" + (f"; smallest values over {over}: {minima}" if minima else ""))


class InadmissibleStateError(RuntimeError):
    r"""A state of a law is not admissible at a point the residual evaluates (experimental).

    Raised by :meth:`ConservationLaw.check_admissible
    <tensormesh.dg.ConservationLaw.check_admissible>`, by
    :class:`AdmissibilityCheck` and by :meth:`ConservationLaw.time_step
    <tensormesh.dg.ConservationLaw.time_step>`. ``report`` is the
    :class:`AdmissibilityReport` of the worst point.
    """

    def __init__(self, report: AdmissibilityReport):
        super().__init__(report.message())
        self.report = report

    def __reduce__(self):
        return (type(self), (self.report,))


class AdmissibilityCheck:
    r"""A stage hook that checks the admissibility of every stage value of a time step (experimental).

    ``AdmissibilityCheck(law)`` is a callable ``check(t, u, stage)`` for the
    ``stage_hook`` of the integrators of :mod:`tensormesh.ode`: it calls
    :meth:`ConservationLaw.check_admissible
    <tensormesh.dg.ConservationLaw.check_admissible>` on the state at the
    start of a step, on every stage value before the right-hand side is
    evaluated at it, and on the new state, and raises
    :class:`InadmissibleStateError` (with the time and the stage) at the
    first one that is not admissible. It returns ``None``: the states and
    their graph are untouched, so a step gives the same results, bitwise and
    in its derivatives, with or without the check.

    Parameters
    ----------
    law : ConservationLaw
        The law whose :meth:`~tensormesh.dg.ConservationLaw.admissibility`
        is checked (a law that does not override it: finite states only).

    Attributes
    ----------
    law : ConservationLaw
    minima : dict
        ``{quantity: smallest value}`` over every point set of every state
        that passed the check so far (``reset`` clears it; the values of a
        state that fails are in the ``report`` of the error).
    checks : int
        The number of states that passed the check so far.

    Notes
    -----
    The state at the start of a step is the new state of the step before:
    a check of the same tensor, unchanged since (the same object and the
    same in-place version; not for inference tensors, which count no
    in-place changes), is skipped, so a step of
    :class:`~tensormesh.ode.SSPRK3` costs three checks. A check needs the
    values of the state: it reads them to the host once (one
    synchronisation on a GPU), and cannot run inside :func:`torch.func.vmap`
    (:class:`RuntimeError`).

    Examples
    --------
    .. code-block:: python

        from tensormesh.dg import AdmissibilityCheck, InadmissibleStateError
        from tensormesh.ode import SSPRK3

        check = AdmissibilityCheck(law)
        stepper = SSPRK3(lambda t, u: law.rhs(u, t), stage_hook=check)
        try:
            while t < t_end:
                dt = min(float(law.time_step(u, t)), t_end - t)
                u, t = stepper.step(t, u, dt), t + dt
        except InadmissibleStateError as error:
            print(error.report.time, error.report.where, error.report.value)
        print(check.minima)                          # e.g. {"density": 0.106, "pressure": 0.078}
    """

    def __init__(self, law):
        if not callable(getattr(law, "check_admissible", None)):
            raise TypeError(f"AdmissibilityCheck needs a ConservationLaw, got {type(law).__name__}")
        self.law = law
        self.minima: Dict[str, float] = {}
        self.checks = 0
        self._last = None                                 # (weakref of the last state checked, its version)

    def reset(self) -> None:
        """Forget the minima, the count and the last state checked."""
        self.minima = {}
        self.checks = 0
        self._last = None

    def __call__(self, t, u, stage=None):
        last, version = self._last, _version_counter(u)
        if last is not None and version is not None and last[0]() is u and last[1] == version:
            return None                                   # checked already (the new state of the step before)
        self._last = None
        minima = self.law.check_admissible(u, t, stage=stage)
        self.checks += 1
        for name, value in minima.items():
            old = self.minima.get(name)
            self.minima[name] = value if old is None or not value >= old else old
        if version is not None:                           # inference tensors count no in-place changes: no memo
            try:
                self._last = (weakref.ref(u), version)
            except TypeError:                             # a tensor that takes no weak reference
                pass
        return None

    def __repr__(self) -> str:
        return f"AdmissibilityCheck({type(self.law).__name__}, checks={self.checks})"


def _location(index: int, shape: Tuple[int, ...]) -> Tuple[int, ...]:
    """The multi-index of a flat ``index`` into ``shape`` (row-major)."""
    out = []
    for size in reversed(shape):
        out.append(index % size)
        index //= size
    return tuple(reversed(out))


def _minimum(values: torch.Tensor) -> torch.Tensor:
    """The smallest value, NaN if any is NaN; ``inf`` for an empty tensor."""
    if values.numel() == 0:
        return values.new_full((), math.inf)
    return values.amin()
