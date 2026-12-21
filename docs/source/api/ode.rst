tensormesh.ode
==============

.. py:module:: tensormesh.ode

Runge-Kutta methods
-------------------

.. math::

        \begin{array}{c|c}
        \textbf  c & \mathfrak A \\
        \hline
        &\textbf b^\top
        \end{array}
        \quad = \quad 
        \begin{array}{c|ccc}
        c_1 & a_{11} & \cdots & a_{1s}\\
        \vdots & \vdots & \ddots & \vdots \\
        c_s & a_{s1} & \cdots & a_{ss}\\\hline
        & b_1 & \cdots & b_s
        \end{array}
        \qquad 
        \textbf c, \textbf b \in \mathbb R^s,\mathfrak A\in  \mathbb R^{s\times s}


.. math::

    \textbf k_i =\textbf f(t+c_i\tau, \textbf u +\tau \sum_{j=1}^s a_{ij}\textbf k_j)\quad \Psi^{t,t+\tau}\textbf u = \textbf u+\tau\sum_{i=1}^s b_i \textbf  k_i

.. math::

    c_i = \sum_j a_{ij}


Base classes
------------

.. autoclass:: tensormesh.ode.ExplicitRungeKutta
    :members:
    :show-inheritance:

.. autoclass:: tensormesh.ode.ImplicitLinearRungeKutta
    :members:
    :show-inheritance:

Stage hooks
-----------

The explicit and the implicit-explicit schemes take ``stage_hook=``, a
callable ``hook(t, u, stage)`` called with every stage value before the
right-hand side is evaluated at it (in an implicit-explicit scheme: after
its solve) and with the new state; it may return a replacement, as a
limiter does. :class:`Stage` says which value it sees.

.. autoclass:: tensormesh.ode.Stage
    :members:
    :exclude-members: index, count, start, step

.. autofunction:: tensormesh.ode.stages.check_stage_hook

.. autofunction:: tensormesh.ode.stages.call_stage_hook

Built-in schemes
----------------

.. autoclass:: tensormesh.ode.ExplicitEuler
    :members:
    :show-inheritance:

.. autoclass:: tensormesh.ode.SSPRK3
    :members:
    :show-inheritance:

.. autoclass:: tensormesh.ode.RK4
    :members:
    :show-inheritance:

.. autoclass:: tensormesh.ode.ImplicitLinearEuler
    :members:
    :show-inheritance:

.. autoclass:: tensormesh.ode.MidPointLinearEuler
    :members:
    :show-inheritance:


Implicit-explicit Runge-Kutta methods
-------------------------------------

For ``u' = f_E(t, u) + f_I(t, u)`` with a non-stiff ``f_E`` (convection)
and a stiff ``f_I`` (diffusion), an additive Runge–Kutta method pairs an
explicit tableau :math:`(A^E, b^E)` for ``f_E`` with a diagonally implicit
one :math:`(A^I, b^I)` for ``f_I``, on the same nodes ``c``:

.. math::

    U_i = u + \tau \sum_{j<i} a^E_{ij}\, f_E(t + c_j\tau, U_j)
            + \tau \sum_{j \le i} a^I_{ij}\, f_I(t + c_j\tau, U_j),
    \qquad
    \Psi^{t,t+\tau} u = u + \tau \sum_i \left(b^E_i f_E(t + c_i\tau, U_i)
                                       + b^I_i f_I(t + c_i\tau, U_i)\right).

A stage with :math:`a^I_{ii} \ne 0` is one solve ``U - h f_I(t_i, U) = r``,
``h = a^I_ii τ``, by the ``solve(t, h, r)`` of the caller (by default
``implicit.solve``); :class:`tensormesh.dg.ImplicitDiffusion` is such an
implicit part for the diffusive terms of a DG law. The built-in schemes
have equal diagonal entries, so one factorisation serves every solve of a
fixed step.

.. list-table::
   :header-rows: 1
   :widths: 20 7 36 37

   * - Scheme
     - Order
     - Implicit part
     - Explicit part
   * - :class:`ARS222`
     - 2
     - SDIRK, L-stable, stiffly accurate, stage order 1; the new state is
       the last solve
     - not SSP; stability polynomial :math:`1 + z + z^2/2`, no point of
       the imaginary axis but 0
   * - :class:`ARS232`
     - 2
     - that of :class:`ARS222`
     - not SSP; the stability polynomial of :class:`SSPRK3`
   * - :class:`ARK324L2SA`
     - 3
     - ESDIRK, L-stable, stiffly accurate, stage order 2
     - not SSP

On ``u' = λ_E u + λ_I u`` the amplification factor ``R(z_E, z_I)``
(``z = λ τ``) of :class:`ARS222` and :class:`ARK324L2SA` tends to 0 as
``z_I → -∞`` whatever ``z_E``; that of :class:`ARS232` tends to ``-δ
z_E`` (``|δ| = 0.943``), so with :class:`ARS232` the step must stay within
the stability limit of the explicit part also where the implicit part
dominates. No scheme of the form of :class:`ARS232` (three stages, two
solves) has both a limit 0 and a segment of the imaginary axis in the
stability region of its explicit part (see the notes of :class:`ARS232`);
:class:`ARK324L2SA`, with a third solve, has both.

.. autoclass:: tensormesh.ode.ImplicitExplicitRungeKutta
    :members:

.. autoclass:: tensormesh.ode.ARS222
    :show-inheritance:

.. autoclass:: tensormesh.ode.ARS232
    :show-inheritance:

.. autoclass:: tensormesh.ode.ARK324L2SA
    :show-inheritance:
