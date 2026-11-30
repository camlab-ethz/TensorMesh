import torch
from tensormesh.sparse import SparseMatrix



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
    def __init__(self, a, b):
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
        self.__post_init__()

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
        """
        a = self.a.type(u0.dtype).to(u0.device)
        b = self.b.type(u0.dtype).to(u0.device)
        c = self.c.type(u0.dtype).to(u0.device)
        pattern = self.__dict__.get("_nonzero")
        if pattern is None:              # a subclass that set a and b without the base constructor
            pattern = self._nonzero = ((self.a != 0).tolist(), (self.b != 0).tolist())
        a_nonzero, b_nonzero = pattern
        h = dt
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


def _sum(terms):
    """The sum of a non-empty list of tensors, out of place, in the order given."""
    total = terms[0]
    for term in terms[1:]:
        total = total + term
    return total



