r"""The diffusive terms of a law as the implicit part of an implicit-explicit scheme (experimental)."""
import operator
from collections import OrderedDict

import torch
import torch_sla
from torch.nn.parameter import UninitializedBuffer, UninitializedParameter
from torch_sla import SparseFactorization, SparseTensor

from ..sparse import SparseMatrix
from ..space.evaluate import EvaluatorBase, _version_counter
from .admissibility import _is_functorch
from .law import ConservationLaw

__all__ = ["ImplicitDiffusion"]

_BACKENDS = ("auto", "cudss", "scipy")
_SECOND_TIME = 2.0 ** -0.5                                # the second time of the affinity check


class ImplicitDiffusion:
    r"""The diffusive terms of a law, for the implicit part of an implicit-explicit scheme (experimental).

    With the split ``M du/dt = R_c(u, t) + R_d(u, t)`` of the law
    (:meth:`~ConservationLaw.convective_residual`,
    :meth:`~ConservationLaw.diffusive_residual`) and a diffusive residual
    that is affine in the state, ``R_d(u, t) = A u + g(t)`` (the Dirichlet
    data in ``g``), the object is the implicit part ``f_I(t, u) = M⁻¹
    R_d(u, t)`` of :class:`~tensormesh.ode.ImplicitExplicitRungeKutta`
    (``__call__``, :meth:`~ConservationLaw.diffusive_rhs`) and its stage
    solve (:meth:`solve`): ``U - h f_I(t, U) = r``, that is ``(M - h A) U =
    M r + h g(t)``, computed as

    .. math::

        U = r + (M - h A)^{-1}\, h\, R_d(r, t),

    one evaluation of the diffusive residual (with the boundary data at
    ``t``) and one sparse solve. ``A`` and the block-diagonal ``M`` are
    assembled once, at construction: BR2 couples a cell with its facet
    neighbours only, so the columns of ``A`` of all cells of one colour of a
    distance-2 colouring of the cells (no two cells of a colour share a
    neighbour) come from one batched evaluation of the residual, ``nb · C``
    evaluations per colour. ``M - h A`` is factorised by
    ``torch_sla.SparseFactorization`` (SuperLU on the CPU, cuDSS on
    CUDA) once per value of ``h = a_ii dt``: the built-in schemes have equal
    diagonal entries, so with a fixed ``dt`` one factorisation serves every
    stage and every step. The last ``cache_size`` factorisations are kept.

    Parameters
    ----------
    law : ConservationLaw
        A law with viscous terms that are affine in the state, with a
        Jacobian that does not depend on the time: a
        :class:`~tensormesh.dg.LinearAdvection` with a ``diffusion`` (the
        boundary data, ``inflow``, may depend on the time), or a subclass
        with such a viscous flux and viscous boundary state. Checked at
        construction: the residual of a random state must match the
        assembled operator at ``t = 0`` and at ``t = 1/√2``.
    backend : str, optional
        Keyword-only, ``"auto"``, ``"cudss"`` or ``"scipy"``. The
        factorisation on a CUDA law: ``"cudss"``, or
        ``"scipy"`` (SuperLU of a copy on the CPU, the right-hand sides and
        the solutions moved to and from the CPU, differentiably); ``"auto"``
        (default) takes cuDSS when it is installed (``pip install
        "tensormesh-fem[cudss]"``), else SuperLU on the CPU. A CPU law
        always uses SuperLU.
    cache_size : int, optional
        Keyword-only. The number of factorisations kept (default 2: a fixed
        step and a shorter last one). A factorisation that the graph of a
        solve still needs for its backward pass stays alive after it leaves
        the cache.

    Attributes
    ----------
    law : ConservationLaw
        The law.
    colours : int
        The number of colours of the assembly.

    Raises
    ------
    TypeError
        For a law that is not a :class:`ConservationLaw`, or a
        ``cache_size`` that is not a positive integer.
    NotImplementedError
        For a law without viscous terms, with shock capturing (the
        artificial viscosity depends on the state through its sensor), with
        a diffusive residual that is not affine in the state (such as
        :class:`~tensormesh.dg.CompressibleNavierStokes`; see the notes), and
        with a diffusive operator that depends on the time.
    ValueError
        For an unknown ``backend``, and ``"cudss"`` with a CPU law.

    Notes
    -----
    *Derivatives.* A solve is differentiable with respect to ``r``, ``h``
    and the parameters of the law (the diffusion, the boundary data, the
    mesh points): the gradient goes through the residual by automatic
    differentiation and through the solve by the adjoint, one solve with the
    transposed factors (``torch_sla.SparseFactorization``), not by
    unrolling an iteration. A factorisation made without gradients (under
    :class:`torch.no_grad` or ``torch.inference_mode``) is not reused by
    a solve that needs the derivative in the values of ``M - h A``; that
    solve factorises again and keeps the new factorisation instead. The
    operator and its factorisations belong to the law as it was at
    construction: :meth:`solve`, :meth:`matrix`, :attr:`jacobian` and
    :attr:`mass_matrix` raise :class:`RuntimeError` when they see a change
    of the parameters or buffers of the law or of its submodules (other
    than its evaluators), of the mesh points, penalty, device or precision;
    build a new object then (once per evaluation of a loss whose parameters
    change, for instance). They see another tensor or value in the place of
    one, also under a name switched to another tensor or submodule of the
    law (the object keeps those it was built with alive, so that a new
    tensor is told from the one it replaced whatever its address in memory),
    an in-place change that the version counter of a tensor records, and a
    change of the contents of an inference tensor, which has no version
    counter: the object keeps a copy of the bytes of each and compares them
    on every call (so NaN equals NaN only with the same bits at the same
    position: a NaN whose payload changes is a change), which costs a pass
    over them and can allocate temporary copies of conjugate, negative and
    quantized tensors (build the law's tensors and points outside
    ``torch.inference_mode`` to avoid it). An inference tensor on the meta
    device (it holds no contents), of a layout other than strided and
    sparse, or an uninitialized parameter or buffer of a lazy module (it
    holds no contents yet) is not compared, and a change of it is not seen.
    Use only views whose conjugation and negation PyTorch can resolve: the
    construction raises for a negative view of a ``bool`` tensor (which
    only the private ``torch._neg_view`` makes). They do not see
    a write to a tensor with a version counter that leaves both its identity
    and its version as they were: through ``.data`` (as
    :func:`torch.nn.utils.vector_to_parameters` writes), through a NumPy or
    DLPack view, or by some loads in PyTorch's swap mode
    (``torch.__future__.set_swap_module_params_on_conversion(True)``), such
    as a partial ``load_state_dict(..., assign=True)``, which swaps in the
    storage of the loaded tensor; a load that copies into the tensor or
    replaces it is seen, and so is a write through a NumPy view to an
    inference tensor that is compared. After a write that is not seen build
    a new object; after one to the mesh points, give the law new points
    first (``law.update_points(points.clone())``).
    The assembled values carry the graph of the assembly
    back to the parameters of the law that require gradients, and one
    backward pass frees it, as for any tensor computed once from
    parameters: for a second backward pass through solves of the same
    object pass ``retain_graph=True`` to the first, or build a new object.
    :mod:`torch.func` transforms are not supported (the solve raises
    :class:`RuntimeError`).

    *Conservation.* With periodic or no-flux boundaries the integral of
    the solution is conserved to round-off: the columns of ``A`` sum to
    zero against the constant (the BR2 fluxes cancel between neighbours),
    and the solve is direct.

    *Not covered.* Nonlinear diffusive terms (the viscous terms of
    :class:`~tensormesh.dg.CompressibleNavierStokes`, the artificial
    viscosity of :class:`~tensormesh.dg.ArtificialViscosity`) need a Newton
    iteration per stage, with the Jacobian of the diffusive residual at the
    stage value (assembled by the same colouring with forward-mode
    derivatives, and again whenever it changes), a globalisation, a
    sensor that is smooth or frozen within a step, and gradients by the
    implicit function theorem at the converged stage; they are not
    implemented. :class:`~tensormesh.dg.PositivityLimiter` and
    :class:`~tensormesh.dg.AdmissibilityCheck` work as stage hooks of the
    implicit-explicit schemes, but no positivity property is shown for
    them: none of the explicit parts of :class:`~tensormesh.ode.ARS222`,
    :class:`~tensormesh.ode.ARS232` and :class:`~tensormesh.ode.ARK324L2SA`
    is SSP, and a BR2 solve does not keep cell means in an admissible set. On strongly distorted curved
    cells (see :attr:`ConservationLaw.scaled_jacobian`) the BR2 operator
    can have eigenvalues with a positive real part; an implicit step then
    damps such a mode at large steps instead of following it (an L-stable
    scheme damps every mode as ``h → ∞``), which hides the instability of
    the semi-discrete system rather than curing it.

    Examples
    --------
    .. code-block:: python

        import torch
        import tensormesh.dg
        from tensormesh.mesh import structured_box
        from tensormesh.ode import ARS232
        from tensormesh.space import FunctionSpace

        mesh = structured_box((0.0, 0.0), (1.0, 1.0), cells=(32, 32))
        mesh.make_periodic([1.0, 0.0], [0.0, 1.0])
        law = tensormesh.dg.LinearAdvection.from_space(FunctionSpace(mesh, "DG", 3), velocity=[1.0, 0.5],
                                                       diffusion=0.05)
        u = law.project(lambda x: torch.sin(2 * torch.pi * x[..., 0]) * torch.cos(2 * torch.pi * x[..., 1]))
        diffusion = tensormesh.dg.ImplicitDiffusion(law)             # the BR2 operator, assembled once
        stepper = ARS232(lambda t, u: law.convective_rhs(u, t), diffusion)
        dt = float(law.convective_time_step(u, cfl=0.5))          # about 80 times law.time_step(u) here
        t = 0.0
        for _ in range(20):
            u, t = stepper.step(t, u, dt), t + dt                 # one factorisation for all steps
    """

    def __init__(self, law, *, backend: str = "auto", cache_size: int = 2):
        if not isinstance(law, ConservationLaw):
            raise TypeError(f"law must be a ConservationLaw, got {type(law).__name__}")
        if not isinstance(backend, str) or backend not in _BACKENDS:
            raise ValueError(f"backend must be one of {_BACKENDS}, got {backend!r}")
        if isinstance(cache_size, bool) or not isinstance(cache_size, int) or cache_size < 1:
            raise TypeError(f"cache_size must be a positive integer, got {cache_size!r}")
        if not law.has_viscous:
            raise NotImplementedError(f"ImplicitDiffusion: {type(law).__name__} has no viscous terms")
        if law.shock_capturing is not None:
            raise NotImplementedError("ImplicitDiffusion: the artificial viscosity of shock capturing depends on the "
                                      "state (through its sensor), so the diffusive terms are not linear; a nonlinear "
                                      "implicit solve is not implemented")
        if backend == "cudss" and law.device.type != "cuda":
            raise ValueError(f"backend='cudss' needs a law on CUDA, got one on {law.device}")
        self.law = law
        self.backend = backend
        self.cache_size = cache_size
        self._factorizations = OrderedDict()             # value of h -> (factorisation, whether it carries gradients)
        with torch.inference_mode(False):                # normal tensors (with their graph) also under inference mode
            self._assemble()
        self._state, self._objects = _law_state(law)     # after the assembly: with the caches it filled
        self._values = _unversioned_copies(self._objects)

    # ------------------------------------------------------------------ #
    def __call__(self, t, u: torch.Tensor) -> torch.Tensor:
        r"""``f_I(t, u) = law.diffusive_rhs(u, t)``, ``[..., n_dofs, C]``."""
        return self.law.diffusive_rhs(u, t)

    def solve(self, t, h, r: torch.Tensor) -> torch.Tensor:
        r"""``U`` with ``U - h f_I(t, U) = r``: ``r + (M - h A)⁻¹ h R_d(r, t)``, ``[..., n_dofs, C]``.

        Parameters
        ----------
        t : float or torch.Tensor
            The time of the stage (the boundary data of the residual).
        h : float or torch.Tensor
            ``a_ii dt``, non-negative; ``M - h A`` is factorised once per
            value (a tensor ``h`` that requires grad: at every call).
        r : torch.Tensor
            ``[..., n_dofs, C]``, any leading batch dimensions.

        Raises
        ------
        RuntimeError
            If the law changed since construction (see the class notes), and
            inside a :mod:`torch.func` transform.
        ValueError
            For a negative or non-finite ``h``.
        """
        if any(isinstance(x, torch.Tensor) and _is_functorch(x) for x in (r, h, t)):
            raise RuntimeError("ImplicitDiffusion.solve cannot run inside a torch.func transform (grad, vmap, jacrev, "
                               "jvp, ...): the sparse factorisation reads the values of the matrix and of the "
                               "right-hand side. Use torch.autograd for derivatives (they go through the solve by "
                               "the adjoint) and leading dimensions of r for batches")
        self._check_fresh()
        value = float(h.detach()) if isinstance(h, torch.Tensor) else float(h)
        if not value >= 0 or value == float("inf"):
            raise ValueError(f"h must be a finite non-negative number, got {value!r}")
        if value == 0.0:
            return r
        factorization, host = self._factorization(h, value)
        lead = tuple(r.shape[:-2])
        b = (h * self.law.diffusive_residual(r, t)).reshape(lead + (self._size,))
        x = factorization.solve(b.cpu() if host else b, batched=True)
        if host:
            x = x.to(r.device)
        return r + x.reshape(r.shape)

    def matrix(self, h) -> SparseMatrix:
        r"""``M - h A``: :class:`~tensormesh.sparse.SparseMatrix` ``[N, N]``, ``N = n_dofs · C`` (row ``i · C + c``).

        Like :meth:`solve`, the matrices raise :class:`RuntimeError` once the
        law changed since construction.
        """
        self._check_fresh()
        return SparseMatrix(self._mass_values - h * self._jacobian_values, self._row, self._col,
                            (self._size, self._size))

    @property
    def jacobian(self) -> SparseMatrix:
        r"""``A = ∂R_d/∂u``, the assembled operator: :class:`~tensormesh.sparse.SparseMatrix` ``[N, N]``."""
        self._check_fresh()
        return SparseMatrix(self._jacobian_values, self._row, self._col, (self._size, self._size))

    @property
    def mass_matrix(self) -> SparseMatrix:
        r"""``M``, the block-diagonal mass matrix on the pattern of :attr:`jacobian`."""
        self._check_fresh()
        return SparseMatrix(self._mass_values, self._row, self._col, (self._size, self._size))

    def __repr__(self) -> str:
        return (f"ImplicitDiffusion({type(self.law).__name__}, n={self._size}, nnz={int(self._row.numel())}, "
                f"colours={self.colours}, backend={self.backend!r}, factorizations={len(self._factorizations)})")

    # ------------------------------------------------------------------ #
    def _check_fresh(self) -> None:
        """:class:`RuntimeError` if the law changed since the operator was assembled.

        The ids of the state name the objects held since then. The objects are compared too for a copy (``deepcopy``,
        pickling): it holds copies of them, and its state the ids of the originals, which other objects can take once
        the originals are freed. Tensors without a version counter (inference tensors) are compared bit for bit
        with the copies of their bytes made at construction, all but those on the meta device, of another layout or
        uninitialized (of a lazy module)."""
        state, objects = _law_state(self.law)
        if (state != self._state or any(map(operator.is_not, objects, self._objects))
                or self._values and not all(_same_values(objects[i], key, kept) for i, key, kept in self._values)):
            raise RuntimeError("ImplicitDiffusion: the law changed since the operator was assembled (its parameters, "
                               "buffers, mesh points, penalty, device or precision); build a new ImplicitDiffusion")

    def _factorization(self, h, value: float):
        """The factorisation of ``M - h A`` and whether it lives on the CPU for a CUDA law.

        A factorisation made without gradients (under :class:`torch.no_grad` or ``torch.inference_mode``, or
        before the law had parameters that require them) has constant values: it is not reused by a solve that needs
        the derivative in the values of ``M - h A``, which gets a new one in its place."""
        law = self.law
        if law.device.type == "cpu":
            backend, host = "scipy", False
        elif self.backend == "scipy" or (self.backend == "auto" and not torch_sla.is_cudss_available()):
            backend, host = "scipy", True
        else:
            backend, host = "cudss", False
        cached = not (isinstance(h, torch.Tensor) and h.requires_grad)   # else new values at every call
        graded = torch.is_grad_enabled() and (self._mass_values.requires_grad or self._jacobian_values.requires_grad)
        entry = self._factorizations.get(value) if cached else None
        if entry is not None and (entry[1] or not graded):
            self._factorizations.move_to_end(value)
            return entry[0], host
        values = self._mass_values - h * self._jacobian_values
        row, col = self._row, self._col
        if host:
            values, row, col = values.cpu(), self._row_cpu, self._col_cpu
        matrix = SparseTensor(values, row, col, (self._size, self._size))
        factorization = SparseFactorization(matrix, matrix_type="general", backend=backend)
        if cached:                                       # replaces one without gradients
            self._factorizations[value] = (factorization, bool(values.requires_grad))
            self._factorizations.move_to_end(value)
            while len(self._factorizations) > self.cache_size:
                self._factorizations.popitem(last=False)
        return factorization, host

    def _assemble(self) -> None:
        """``A`` and ``M`` on the block pattern of the facet neighbours, by probing with the colours of the cells."""
        law = self.law
        E, nb, C = law._n_cells, law.space.nb, law.components
        n, dtype, device = law.n_dofs, law.dtype, law.device
        self._size = n * C
        table = law._neighbour_table().detach().cpu().tolist() if E else []
        closed = [sorted(set(row) | {e}) for e, row in enumerate(table)]
        colour = _distance_two_colouring(closed)
        self.colours = max(colour) + 1 if colour else 0
        pairs = [[] for _ in range(self.colours)]                          # (row cell, column cell) by column colour
        for f, cells in enumerate(closed):
            for g in cells:
                pairs[colour[g]].append((f, g))
        k = nb * C
        local = torch.arange(k, device=device)
        g0 = law.diffusive_residual(torch.zeros(n, C, dtype=dtype, device=device), 0.0)     # R_d(0, 0) = g(0)
        colour_t = torch.tensor(colour, dtype=torch.long, device=device)
        rows, cols, jac, mass = [], [], [], []
        for c in range(self.colours):
            cells = (colour_t == c).nonzero().squeeze(1)
            probes = torch.zeros(k, E, k, dtype=dtype, device=device)       # probe (i, c'): 1 at dof (K, i, c')
            probes[local[:, None], cells[None, :], local[:, None]] = 1
            probes = probes.reshape(k, n, C)
            y = (law.diffusive_residual(probes, 0.0) - g0).reshape(k, E, k)     # [probe, row cell, row local]
            m = law.mass(probes).reshape(k, E, k)
            del probes
            p = torch.tensor(pairs[c], dtype=torch.long, device=device)     # [P, 2]
            f, g = p[:, 0], p[:, 1]
            jac.append(y[:, f].permute(1, 2, 0).reshape(-1))                # [P, row local, column local]
            mass.append(m[:, f].permute(1, 2, 0).reshape(-1))               # zero off the diagonal blocks
            rows.append((f[:, None, None] * k + local[None, :, None]).expand(-1, k, k).reshape(-1))
            cols.append((g[:, None, None] * k + local[None, None, :]).expand(-1, k, k).reshape(-1))
            del y, m
        empty = torch.zeros(0, dtype=torch.long, device=device)
        self._row = torch.cat(rows) if rows else empty
        self._col = torch.cat(cols) if cols else empty
        self._jacobian_values = torch.cat(jac) if jac else torch.zeros(0, dtype=dtype, device=device)
        self._mass_values = torch.cat(mass) if mass else torch.zeros(0, dtype=dtype, device=device)
        self._row_cpu, self._col_cpu = self._row.cpu(), self._col.cpu()
        self._check_affine(g0)

    def _check_affine(self, g0: torch.Tensor) -> None:
        """The residual of a random state against the assembled operator, at ``t = 0`` and at ``t = 1/√2``: catches
        nonlinear diffusive terms and an operator that depends on the time."""
        law = self.law
        if self._size == 0:
            return
        generator = torch.Generator().manual_seed(0)
        jacobian = SparseMatrix(self._jacobian_values.detach(), self._row, self._col, (self._size, self._size))
        tolerance = torch.finfo(law.dtype).eps ** 0.5
        with torch.no_grad():
            v = (2 * torch.rand(law.n_dofs, law.components, generator=generator, dtype=torch.float64) - 1)
            v = v.to(dtype=law.dtype, device=law.device)
            assembled = (jacobian @ v.reshape(-1)).reshape(v.shape)
            for t, g in ((0.0, g0), (_SECOND_TIME, None)):
                if g is None:
                    g = law.diffusive_residual(torch.zeros_like(v), t)
                exact = law.diffusive_residual(v, t) - g
                error = float((exact - assembled).abs().max())
                scale = float(exact.abs().max()) + float(g.abs().max())
                if error <= tolerance * max(scale, torch.finfo(law.dtype).tiny):
                    continue
                if t == 0.0:
                    raise NotImplementedError(
                        f"ImplicitDiffusion: the diffusive residual of {type(law).__name__} is not affine in the state "
                        f"(the assembled operator misses it by {error:.3g} relative to {scale:.3g}); nonlinear "
                        f"diffusive terms (such as those of CompressibleNavierStokes) need a Newton iteration per "
                        f"stage, which is not implemented")
                raise NotImplementedError(
                    f"ImplicitDiffusion: the diffusive operator of {type(law).__name__} depends on the time (at t = "
                    f"{t:.4g} it differs from the one assembled at t = 0 by {error:.3g} relative to {scale:.3g}); an "
                    f"operator that changes with the time needs a new assembly and factorisation per stage time, "
                    f"which is not implemented (boundary data that depend on the time are supported)")


def _distance_two_colouring(closed):
    """Greedy colours of the cells such that no two cells of a colour are within two facet neighbours of each other.

    ``closed[e]``: the cell ``e`` and its facet neighbours. Two cells within distance two share a cell whose closed
    neighbourhood holds both, so the columns of one colour never meet in a row of the operator."""
    colour = [-1] * len(closed)
    for e, cells in enumerate(closed):
        used = set()
        for f in cells:
            for g in closed[f]:
                if colour[g] >= 0:
                    used.add(colour[g])
        c = 0
        while c in used:
            c += 1
        colour[e] = c
    return colour


def _law_state(law):
    """What the assembled operator depends on, and the objects it names: ``(state, objects)``.

    The state names the law's tensors and other objects by ``id()`` (the tensors with their version counters) next
    to its settings. An ``id()`` names an object only while it lives: once a tensor is freed, as the buffer that an
    assignment ``law.diffusion = 0.2`` replaces, a new tensor can get its address. ``objects`` are those objects in
    the order of the state; the operator holds them, so that none of them is freed meanwhile.
    """
    objects = []

    def identity(value):
        if isinstance(value, torch.Tensor):
            objects.append(value)
            return ("tensor", id(value), _version_counter(value))
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        objects.append(value)
        return ("object", id(value))

    # the tensors of the law and of its submodules, except its evaluators (which cache geometry lazily; the points
    # stand for them), and its settings. Every name is recorded, also a second name of a tensor or submodule (the
    # named iterators skip those by default), so that a name switched to another tensor or submodule of the law is seen
    items = [law.dtype, law.device, float(law.viscous_penalty), identity(law.shock_capturing),
             identity(law.evaluator.points)]
    stack, seen = [("", law)], {id(law)}
    while stack:
        prefix, module = stack.pop()
        items += [(prefix + name, identity(value))
                  for name, value in module.named_parameters(recurse=False, remove_duplicate=False)]
        items += [(prefix + name, identity(value))
                  for name, value in module.named_buffers(recurse=False, remove_duplicate=False)]
        for name, child in module._modules.items():
            if not isinstance(child, EvaluatorBase):
                items.append((prefix + name, identity(child)))
                if child is not None and id(child) not in seen:              # the tensors of each module once
                    seen.add(id(child))
                    stack.append((f"{prefix}{name}.", child))
    items += [(name, identity(getattr(law, name, None))) for name in type(law)._CONSTANTS]
    return tuple(items), tuple(objects)


#: the layouts whose contents :func:`_parts` knows
_COMPARED_LAYOUTS = (torch.strided, torch.sparse_coo, torch.sparse_csr, torch.sparse_csc, torch.sparse_bsr,
                     torch.sparse_bsc)


def _unversioned_copies(objects):
    """``(index, key, bytes)`` of each tensor of ``objects`` without a version counter (an inference tensor), whose
    in-place changes show only in its contents, once for a tensor named twice: its :func:`_key` and a copy of the
    bytes of its parts (a copy of the tensor would not do: one of a ``bool`` tensor can change its bytes). A tensor
    on the meta device or an uninitialized parameter or buffer of a lazy module (neither holds contents), or one of
    another layout, is not compared; every other one is."""
    copies, seen = [], set()
    for i, value in enumerate(objects):
        if (isinstance(value, torch.Tensor) and _version_counter(value) is None and id(value) not in seen
                and value.device.type != "meta" and value.layout in _COMPARED_LAYOUTS
                and not isinstance(value, (UninitializedParameter, UninitializedBuffer))):
            seen.add(id(value))
            copies.append((i, _key(value), tuple(_bytes(part).clone() for part in _parts(value.detach()))))
    return tuple(copies)


def _key(tensor):
    """What the bytes of the parts of ``tensor`` leave out: its layout, device, dtype, shape and quantization scheme."""
    return (tensor.layout, tensor.device, tensor.dtype, None if tensor.is_nested else tensor.shape,
            tensor.qscheme() if tensor.is_quantized else None)


def _parts(tensor):
    """The dense tensors that hold the contents of ``tensor``: itself, the tensors of a nested one, the integers and
    the quantization parameters of a quantized one, or the indices and values of a sparse one. Those of a quantized
    tensor are temporary copies; the others are views."""
    layout = tensor.layout
    if tensor.is_nested:
        return tensor.unbind()
    if tensor.is_quantized:
        if tensor.qscheme() in (torch.per_tensor_affine, torch.per_tensor_symmetric):
            return (tensor.int_repr(), torch.tensor(tensor.q_scale(), dtype=torch.float64),
                    torch.tensor(tensor.q_zero_point()))
        return (tensor.int_repr(), tensor.q_per_channel_scales(), tensor.q_per_channel_zero_points(),
                torch.tensor(tensor.q_per_channel_axis()))
    if layout == torch.strided:
        return (tensor,)
    if layout == torch.sparse_coo:
        return tensor._indices(), tensor._values()
    if layout in (torch.sparse_csr, torch.sparse_bsr):
        return tensor.crow_indices(), tensor.col_indices(), tensor.values()
    return tensor.ccol_indices(), tensor.row_indices(), tensor.values()       # sparse_csc, sparse_bsc


def _same_values(tensor, key, kept) -> bool:
    """Whether ``tensor`` still holds what it held when :func:`_unversioned_copies` kept its ``key`` and the bytes
    ``kept`` of its parts: the same bytes, so that NaN equals NaN only with the same bits at the same position (a
    NaN whose payload changes is a change)."""
    if _key(tensor) != key:
        return False
    parts = _parts(tensor.detach())
    return len(parts) == len(kept) and all(torch.equal(_bytes(a), b) for a, b in zip(parts, kept))


def _bytes(tensor):
    """The bytes of the elements of ``tensor``, ``[*shape, itemsize]``: a view of an ordinary dense tensor whatever
    its strides and dtype (a view as bytes needs a last stride of 1, which the dimension of size 1 added at the end
    has), of a temporary copy with the conjugation or negation of a conjugate or negative view resolved."""
    return tensor.resolve_conj().resolve_neg().unsqueeze(-1).view(torch.uint8)
