r"""Numerical modes of the cross-section of a wave port (experimental).

:func:`port_modes` solves the eigenproblem of the guided modes of a planar
cross-section of a 3-D waveguide, filled with any (piecewise constant,
possibly lossy) materials, in the port's own discrete trace space, and returns
them as :class:`PortModes`, which :class:`~tensormesh.space.MultiModeWavePort`
takes in place of the analytic modes of :func:`~tensormesh.space.rectangular_modes`:

.. code-block:: python

    from tensormesh.space import MultiModeWavePort, PortSystem, port_modes

    modes = port_modes(mesh, "port1", k0, eps=eps_r, n_modes=3)       # eps_r: [E] per tetrahedron
    p1 = MultiModeWavePort(vol, "port1", modes)                        # the PEC rim of the modes
    p2 = MultiModeWavePort(vol, "port2", port_modes(mesh, "port2", k0, eps=eps_r, n_modes=3))
    system = PortSystem(S, [p1, p2])
    S_par = system.sparameters(S - k0 ** 2 * M, k0, solve)            # [6, 6]

Formulation (Lee, Sun and Cendes; time convention ``e^{+iωt}``, a mode
``(e_t + ẑ e_z) e^{-iβζ}``, ``ẑ`` the inward normal of the port): with
``ê_t`` in ``"N1curl"`` and ``ê_z`` in ``"Lagrange"`` of the same degree on
the 2-D mesh of the port's facets,

.. code-block:: text

    A_tt = (μr⁻¹ curl ê_t, curl f_t) − k0² (εr ê_t, f_t)
    B_tt = (μr⁻¹ ê_t, f_t),   B_tz = (μr⁻¹ ∇ê_z, f_t),   B_zz = (μr⁻¹ ∇ê_z, ∇f_z) − k0² (εr ê_z, f_z)
    [A_tt 0; 0 0] x = λ B x,   λ = −β²

reduced to the transverse block ``X_t = (B⁻¹ [A_tt; 0])_t`` (``n_t × n_t``),
whose eigenvectors ``x_k`` are the transverse fields ``e_t``; ``y_k =
λ_k⁻¹ X_z x_k``, ``e_z = iβ_k y_k`` and the admittance field ``g_k =
μr⁻¹ (iβ_k e_t + ∇_t e_z)`` (``∝ n × H``), whose functional ``r_k = iβ_k (B_tt
x_k + B_tz y_k)`` (``F ↦ ∮ g_k · F``) and norm ``N_k = x_kᵀ r_k`` make the
modes biorthogonal, ``x_kᵀ r_l = 0`` for ``k ≠ l``, also in lossy media.

**Experimental:** the interface may still change.
"""
import functools
import math
import numbers
import warnings
from collections.abc import Sequence
from typing import Dict, List, Optional, Tuple

import meshio
import numpy as np
import scipy.linalg
import torch
import torch.autograd.forward_ad as fwAD

from ..element import element_type2element, element_type2order
from ..mesh import Mesh
from .assembler import _complex_of, _python_number
from .facet_assembler import _select_facets
from .ports import _closure_dofs, _usable
from .space import FunctionSpace

__all__ = ["PortModes", "port_modes"]

#: the port's vertices must lie within this distance of their plane, relative to the extent of the port
COPLANAR_RTOL = 1e-9
#: the 2-D N1curl field must equal the tangential trace of the 3-D field to this relative tolerance, or to
#: ``PLANARITY_FACTOR`` times the measured relative distance of the port's vertices from their plane if larger
TRACE_RTOL = 1e-12
PLANARITY_FACTOR = 100.0
#: a mode is real when ``|Im β²| <= REAL_RTOL · max(|β²|, k0²)``
REAL_RTOL = 1e-10
#: modes with ``|β_k² − β_l²| <= CLUSTER_RTOL · max(|β_k²|, |β_l²|, k0²)`` form a degenerate cluster
CLUSTER_RTOL = 1e-8
#: the equilibrated biorthogonality matrix ``S sym(Xᵀ R) S`` of the listed modes is singular when its smallest
#: singular value is at most this share of the largest
SINGULAR_RTOL = 1e-12
#: a mode's norm vanishes when ``|N_k| <= NORM_RTOL · ‖x_k‖ ‖r_k‖``
NORM_RTOL = 1e-12
#: a mode is at its cut-off when ``|β_k| <= CUTOFF_RTOL · k0 · sqrt(max |εr μr|)``
CUTOFF_RTOL = 1e-12
#: the Rayleigh admittance ``N_k / (x_kᵀ T x_k)`` is undefined when ``|x_kᵀ T x_k| <= RAYLEIGH_RTOL · x_kᴴ T x_k``
RAYLEIGH_RTOL = 1e-8
#: a cluster is defective when the smallest singular value of its matrix (a complex cluster), or the smallest
#: eigenvalue of the Gram matrix ``Uᵀ T U`` of its basis (a real cluster), is below this share of the largest
DEFECTIVE_RTOL = 1e-8
#: the eigenvectors of a real cluster computed in complex arithmetic (lossless materials in a complex dtype) span a
#: real subspace: the singular values of ``[Re U, Im U]`` beyond the cluster's size are at most this share
SPAN_RTOL = 1e-6
#: singular values (of a Takagi factorisation) and eigenvalues (of its unitary factor) closer than this are one block
BLOCK_RTOL = 1e-8
#: a mode has no transverse curl (no ``H_z``), or no ``e_z``, when the energy ratio, or the norm ratio, of ``kinds``
#: is at most this
KIND_RTOL = 1e-6
#: ``reference=``: a listed mode matches a mode of the reference when the squared cosine of the angle between them in
#: the inner product of the port operator ``T`` (between a mode and the span of a degenerate cluster, where one of them
#: belongs to one) is at least this; above 1/2 no other mode of nearly orthogonal modes can match as well
MATCH_MIN = 0.5
#: after a symmetric diagonal scaling, an LU pivot of ``B`` counts as zero below ``eps^(2/3)`` of the largest
PIVOT_RTOL = torch.finfo(torch.float64).eps ** (2.0 / 3.0)

_CPU = torch.device("cpu")


# ---------------------------------------------------------------------------
# arguments
# ---------------------------------------------------------------------------
def _check_mesh(mesh) -> None:
    if not isinstance(mesh, Mesh):
        raise TypeError(f"mesh must be a tensormesh.Mesh, got {type(mesh).__name__}")
    elements = mesh.elements()
    if not isinstance(elements, torch.Tensor):
        raise ValueError(f"port_modes needs a mesh of one cell type, got {list(elements)}")
    element_type = mesh.default_element_type
    try:
        cell = element_type2element(element_type)
    except (KeyError, IndexError):
        cell = None
    if cell is None or getattr(cell, "dim", None) != 3 or cell.n_vertex != 4:
        raise ValueError(f"port_modes needs a 3-D mesh of tetrahedra (the cross-section of a port is a set of "
                         f"triangles), got '{element_type}' cells")
    if element_type2order[element_type] != 1:
        raise NotImplementedError(f"port_modes supports straight tetrahedra only ('tetra'), got '{element_type}': "
                                  f"the cross-section of a curved port would need curved triangles")


def _vmap_error() -> NotImplementedError:
    return NotImplementedError("port_modes does not support torch.func.vmap (here k0, the materials or the points are "
                               "batched): the eigenproblem of every cross-section is solved on its own, in NumPy, and "
                               "its listed modes (their count, order and normalisation) are chosen from its values; "
                               "call port_modes once per batch element instead")


def _forward_nesting() -> Optional[int]:
    """How many forward-mode transforms of :mod:`torch.func` (``jvp``, ``jacfwd``) are active, counted on the
    interpreter stack of :mod:`torch.func`; ``None`` where this PyTorch does not expose it (private)."""
    try:
        stack = torch._C._functorch.get_interpreter_stack()
        jvp = torch._C._functorch.TransformType.Jvp
        return sum(1 for level in stack or () if level.key() == jvp)
    except Exception:                                  # an API that moved: unknown, which refuses forward mode
        return None


def _nested_forward_error(nesting: Optional[int]) -> NotImplementedError:
    seen = (f"{nesting} forward-mode transforms of torch.func are active" if nesting is not None else
            "this PyTorch does not expose how many forward-mode transforms of torch.func are active")
    return NotImplementedError(
        f"port_modes does not support forward mode over forward mode ({seen}): PyTorch runs the forward-mode rule of "
        "an autograd function with forward-mode AD switched off, so torch.func.jvp of jvp, jacfwd of jacfwd or jacfwd "
        "of hessian would miss the outer tangent inside the rule and return a wrong derivative. Combine forward mode "
        "with reverse mode instead: torch.func.hessian (jacfwd of jacrev), jacrev of jacfwd, jacrev of jacrev, jvp "
        "of grad, torch.autograd.forward_ad over backward, or backward / torch.autograd.grad with create_graph=True")


def _differentiated(*values) -> bool:
    """Whether a derivative is asked of one of ``values``: a tensor that requires grad (reverse mode, also under
    :func:`torch.func.grad`) or carries a forward-mode tangent (:mod:`torch.autograd.forward_ad`,
    :func:`torch.func.jvp`)."""
    return any(isinstance(value, torch.Tensor) and (value.requires_grad or fwAD.unpack_dual(value).tangent is not None)
               for value in values)


class _Sink:
    """Carries the result of a :class:`_Bottom` call or the listed modes of a :class:`_ListedEigen` call out of their
    forward (private; deliberately not a container, which :mod:`torch.func` would flatten and copy)."""

    def __init__(self, **items):
        self.__dict__.update(items)


class _Bottom(torch.autograd.Function):
    """Runs ``fn`` on the values of tensors, outside every transform of :mod:`torch.func` (private).

    The forward of an autograd function runs on the plain tensors below the transforms of :func:`torch.func.grad`
    and :func:`torch.func.jvp` (whose wrapped tensors have no storage that NumPy could read), so ``fn`` may read
    them with NumPy and build tensors that stay plain; its result leaves through ``sink.value``. It carries no
    derivative: ``fn`` computes what depends on the values only (the topology of the port, the listed modes'
    kinds). Under :func:`torch.func.vmap` it raises :class:`NotImplementedError`.
    """

    @staticmethod
    def forward(fn, sink, *tensors):
        with torch.no_grad():
            sink.value = fn(*(t.detach() for t in tensors))
        return torch.zeros(())

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.mark_non_differentiable(output)
        ctx.n_inputs = len(inputs)

    @staticmethod
    def backward(ctx, grad):
        return (None,) * ctx.n_inputs

    @staticmethod
    def jvp(ctx, *tangents):
        return None

    @staticmethod
    def vmap(info, in_dims, *args):
        raise _vmap_error()


def _bottom(fn, *tensors):
    """``fn(*values)`` on the plain values of ``tensors`` (at least one tensor), below the transforms of
    :mod:`torch.func`; :class:`NotImplementedError` under :func:`torch.func.vmap` (private)."""
    sink = _Sink(value=None)
    _Bottom.apply(fn, sink, *tensors)
    return sink.value


def _check_int(value, name: str, low: int, high: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    value = int(value)
    if value < low or (high is not None and value > high):
        bound = f"in {low} .. {high}" if high is not None else f">= {low}"
        raise ValueError(f"{name} must be {bound}, got {value}")
    return value


def _check_k0(k0) -> Tuple[float, torch.Tensor, float]:
    """``(value, k0 as a float64 CPU 0-d tensor keeping a graph, machine epsilon of k0's precision)``."""
    if isinstance(k0, torch.Tensor):
        if k0.dtype == torch.bool or k0.is_complex() or not k0.is_floating_point():
            raise TypeError(f"k0 must be a real positive number or a real floating 0-d tensor, got a {k0.dtype} "
                            f"tensor")
        if k0.dim() != 0:
            raise ValueError(f"k0 must be a number or a 0-d tensor, got the shape {list(k0.shape)}")
        value, eps = float(k0.detach()), torch.finfo(k0.dtype).eps
        tensor = k0.to(device=_CPU, dtype=torch.float64)
    else:
        if isinstance(k0, bool) or not isinstance(k0, numbers.Real):
            raise TypeError(f"k0 must be a real positive number or a real 0-d tensor, got {k0!r}")
        value, eps = float(k0), torch.finfo(torch.float64).eps
        tensor = torch.tensor(value, dtype=torch.float64)
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"k0 must be positive and finite, got {value}")
    return value, tensor, eps


def _material(value, name: str, n_cell: int) -> Tuple[torch.Tensor, bool]:
    """``(values, complex)``: a float64 / complex128 CPU tensor, 0-d or ``[E]`` per cell, keeping its graph."""
    if value is None:
        return torch.tensor(1.0, dtype=torch.float64), False
    if isinstance(value, torch.Tensor):
        if value.dtype == torch.bool or not (value.is_floating_point() or value.is_complex()):
            raise TypeError(f"{name} must be None, a number, or a floating or complex tensor (0-d or [E] per cell), "
                            f"got a {value.dtype} tensor")
        if value.dim() not in (0, 1) or (value.dim() == 1 and value.shape[0] != n_cell):
            raise ValueError(f"{name} must be a number, a 0-d tensor or a tensor [E] = [{n_cell}] per cell, got "
                             f"the shape {list(value.shape)}")
        values = value.detach()
        if not bool(torch.isfinite(values).all()):
            raise ValueError(f"{name} must be finite")
        if bool((values == 0).any()):
            raise ValueError(f"{name} must not be zero")
        is_complex = value.is_complex()
        return value.to(device=_CPU, dtype=torch.complex128 if is_complex else torch.float64), is_complex
    number = _python_number(value)
    if number is None or isinstance(number, bool):
        raise TypeError(f"{name} must be None, a number or a tensor (0-d or [E] per cell), got "
                        f"{type(value).__name__}")
    if not (math.isfinite(abs(number))):
        raise ValueError(f"{name} must be finite, got {number}")
    if number == 0:
        raise ValueError(f"{name} must not be zero")
    is_complex = isinstance(number, complex)
    return torch.tensor(number, dtype=torch.complex128 if is_complex else torch.float64), is_complex


def _selection(mesh, selector, kind: str, what: str) -> np.ndarray:
    """Ascending unique facet ids of a selector of :func:`port_modes` (``pec=``, ``natural=``); empty for ``None``."""
    if selector is None:
        return np.zeros(0, dtype=np.int64)
    if isinstance(selector, Sequence) and not isinstance(selector, (str, bytes)) and len(selector) > 0 \
            and all(isinstance(name, str) for name in selector):
        parts = [_select_facets(mesh, name, kind).numpy() for name in selector]
        return np.unique(np.concatenate(parts)).astype(np.int64)
    try:
        ids = _select_facets(mesh, selector, kind)
    except ValueError as error:
        raise ValueError(f"{what}: {error}") from None
    return np.unique(ids.numpy()).astype(np.int64)


# ---------------------------------------------------------------------------
# the cross-section: frame, 2-D mesh, spaces, DOF maps, essential conditions
# ---------------------------------------------------------------------------
class _Section:
    """Everything of the port's cross-section that depends on the topology and the detached points (private).

    ``P`` ``[n_points, 3]``: the values of the mesh's points, float64 on the CPU (a plain tensor, see
    :class:`_Bottom`).
    """

    def __init__(self, mesh, P: torch.Tensor, ids: np.ndarray, degree: int, quadrature_order: int, pec, natural):
        ent = mesh.entities
        self.ids = ids
        n_points = mesh.n_points
        facets = ent.facets.detach().cpu().numpy()                                 # [n_facet, 3] point ids
        tri3 = facets[ids]                                                          # [F, 3], ascending
        image = getattr(mesh, "periodic_image", None)
        verts = np.unique(tri3.reshape(-1))
        if image is not None:
            image = image.detach().cpu().numpy()
            size = np.bincount(image, minlength=n_points)
            if bool((size[image[verts]] > 1).any()):
                raise NotImplementedError("port_modes does not support ports with identified (periodic) vertices: "
                                          "the cross-section of such a port is itself periodic")
        self.verts = verts
        self.cells = torch.from_numpy(ent.facet_cells.detach().cpu().numpy()[ids, 0])   # the cell behind each facet
        X = P[torch.from_numpy(verts)]
        # the facet normals, oriented out of their cells, and the plane
        elements = mesh.elements().detach().cpu().numpy()[:, :4]
        cells = ent.facet_cells.detach().cpu().numpy()[ids, 0]
        corners = P[torch.from_numpy(tri3)]                                          # [F, 3, 3]
        cross = torch.linalg.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        cell_points = elements[cells]                                               # [F, 4]
        opposite = np.array([[p for p in row if p not in face][0] for row, face in zip(cell_points, tri3)])
        inward = ((P[torch.from_numpy(opposite)] - corners[:, 0]) * cross).sum(-1)
        cross = torch.where((inward > 0)[:, None], -cross, cross)                  # outward, length 2 · area
        total = cross.sum(0)
        if not float(torch.linalg.vector_norm(total)) > 0:
            raise ValueError("the port's facets have no common outward normal")
        n_out = total / torch.linalg.vector_norm(total)
        if bool(((cross @ n_out) <= 0).any()):
            raise ValueError("the port's facets are not all oriented alike: a port must lie on one side of the domain")
        origin = X.mean(0)
        extent = float(torch.linalg.vector_norm(X.max(0).values - X.min(0).values))
        distance = float(((X - origin) @ n_out).abs().max())
        if distance > COPLANAR_RTOL * extent:
            raise ValueError(f"the port's facets are not coplanar: a vertex lies {distance:.3e} from their mean plane, "
                             f"more than {COPLANAR_RTOL} times the extent {extent:.3e} of the port")
        self.planarity = distance / extent if extent > 0 else 0.0                # the relative planarity defect
        # the frame, by frame_of with the orientation of every facet and the axis of û fixed here
        tri2 = np.searchsorted(verts, tri3)                                         # [F, 3] in verts
        self.tri2, self.flip = torch.from_numpy(tri2), inward > 0
        self.axis = int(torch.argmin(n_out.abs()))
        self.origin, self.axes, self.normal = self.frame_of(X)                     # axes [3, 2]
        self.extent = extent
        # the 2-D mesh: vertices in ascending 3-D order, triangles in the order of the facets (ascending ids)
        p2 = ((X - self.origin) @ self.axes).numpy()
        with torch.inference_mode(False):
            self.mesh2d = Mesh(meshio.Mesh(points=p2, cells=[("triangle", tri2.astype(np.int64))]))
            self.space_t = FunctionSpace(self.mesh2d, "N1curl", degree)
            self.space_z = FunctionSpace(self.mesh2d, "Lagrange", degree)
            self.space_3d = FunctionSpace(mesh, "N1curl", degree)
        self.degree, self.quadrature_order = degree, quadrature_order
        self._dof_map(mesh)
        self._essential(mesh, pec, natural)

    def frame_of(self, X: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(origin [3], axes [3, 2], normal [3])`` of the port's vertices ``X [n_v, 3]`` (float64, CPU).

        ``origin`` is the mean of the vertices and ``normal`` the inward normal (minus the normalised sum of the
        outward facet normals); ``axes = [û, v̂]``, ``û`` the coordinate axis :attr:`axis` projected onto the plane
        and ``v̂ = normal × û``. The facet orientations (:attr:`flip`) and the axis are fixed at construction, so the
        frame is a smooth function of ``X``: ``port_modes`` computes it from the live points, so that the gradients
        of ``profile`` and ``admittance_profile`` see a rotation of the port plane. The operations are those of the
        construction, so the frame of the same points is the stored one to the bit.
        """
        corners = X[self.tri2]                                                      # [F, 3, 3]
        cross = torch.linalg.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        cross = torch.where(self.flip[:, None], -cross, cross)                    # outward
        total = cross.sum(0)
        z = -(total / torch.linalg.vector_norm(total))                             # inward
        u = torch.zeros(3, dtype=X.dtype)
        u[self.axis] = 1.0
        u = u - (u @ z) * z
        u = u / torch.linalg.vector_norm(u)
        v = torch.linalg.cross(z, u)
        return X.mean(0), torch.stack([u, v], 1), z

    def _dof_map(self, mesh) -> None:
        """``map3``: the 3-D N1curl DOF of every 2-D N1curl DOF; checked to be a bijection onto the port's closure."""
        ent, ent2 = mesh.entities, self.mesh2d.entities
        n_points = mesh.n_points
        Vt, V3, k = self.space_t, self.space_3d, self.degree
        edges3 = ent.edges.detach().cpu().numpy()
        port_edges = np.unique(ent.face_edges.detach().cpu().numpy()[self.ids].reshape(-1))
        e2 = self.verts[ent2.edges.detach().cpu().numpy()]                          # 2-D edges as 3-D point ids
        keys3 = edges3[port_edges, 0] * n_points + edges3[port_edges, 1]
        order = np.argsort(keys3)
        keys2 = e2[:, 0] * n_points + e2[:, 1]
        at = np.searchsorted(keys3[order], keys2)
        if port_edges.size != e2.shape[0] or not np.array_equal(keys3[order][np.minimum(at, keys3.size - 1)], keys2):
            raise RuntimeError("port_modes: the edges of the 2-D cross-section do not match those of the port")
        self.edge3 = port_edges[order][at]                                          # 3-D edge of each 2-D edge
        self.port_edges = port_edges
        map3 = np.full(Vt.n_dofs, -1, dtype=np.int64)
        map3[Vt.entity_dofs(1).numpy().reshape(-1)] = V3.entity_dofs(1).numpy()[self.edge3].reshape(-1)
        if k > 1:
            map3[Vt.entity_dofs(2).numpy().reshape(-1)] = V3.entity_dofs(2).numpy()[self.ids].reshape(-1)
        closure = np.unique(_closure_dofs(V3, self.ids))
        if (map3 < 0).any() or not np.array_equal(np.sort(map3), closure):
            raise RuntimeError("port_modes: the DOFs of the 2-D cross-section are not those of the port's trace")
        self.map3 = map3

    def _essential(self, mesh, pec, natural) -> None:
        """The PEC edges of the cross-section and the essential DOFs of both 2-D spaces (PEC wins)."""
        ent = mesh.entities
        ids = self.ids
        face_edges = ent.face_edges.detach().cpu().numpy()
        boundary = ent.boundary_facets.detach().cpu().numpy()
        natural_ids = _selection(mesh, natural, "boundary", "natural")
        pec_ids = _selection(mesh, pec, "any", "pec")
        for name, chosen in (("natural", natural_ids), ("pec", pec_ids)):
            if np.isin(chosen, ids).any():
                raise ValueError(f"{name}= selects facets of the port itself; it names the walls and conductors "
                                 f"around the port")
        walls = boundary[~np.isin(boundary, ids) & ~np.isin(boundary, natural_ids)]
        pec_edges3 = np.intersect1d(self.port_edges, face_edges[walls].reshape(-1))
        if pec_ids.size:
            pec_edges3 = np.union1d(pec_edges3, np.intersect1d(self.port_edges, face_edges[pec_ids].reshape(-1)))
        edge2_of = {int(e3): i for i, e3 in enumerate(self.edge3)}
        pec2 = np.array(sorted(edge2_of[int(e)] for e in pec_edges3), dtype=np.int64)
        Vt, Vz = self.space_t, self.space_z
        dir_t = np.zeros(Vt.n_dofs, dtype=bool)
        dir_z = np.zeros(Vz.n_dofs, dtype=bool)
        if pec2.size:
            dir_t[Vt.entity_dofs(1).numpy()[pec2].reshape(-1)] = True
            vertices = np.unique(self.mesh2d.entities.edges.detach().cpu().numpy()[pec2].reshape(-1))
            g2l = self.mesh2d.entities.vertex_g2l.detach().cpu().numpy()
            dir_z[Vz.entity_dofs(0).numpy()[g2l[vertices]].reshape(-1)] = True
            edge_dofs = Vz.entity_dofs(1).numpy()
            if edge_dofs.shape[1]:
                dir_z[edge_dofs[pec2].reshape(-1)] = True
        self.pec_edges = pec2
        free_t = np.flatnonzero(~dir_t)
        self.free_t = free_t[np.argsort(self.map3[free_t], kind="stable")]       # in ascending 3-D order
        self.free_z = np.flatnonzero(~dir_z)
        self.free3 = self.map3[self.free_t]
        self.dirichlet3 = np.zeros(self.space_3d.n_dofs, dtype=bool)
        self.dirichlet3[self.map3[dir_t]] = True


def _trace_check(section: _Section, P: torch.Tensor) -> None:
    """The 2-D N1curl field equals the tangential trace of the 3-D field (float64, a vector of distinct entries).

    To ``max(TRACE_RTOL, PLANARITY_FACTOR · δ)``, ``δ`` the relative planarity defect of the port: a vertex out of the
    plane by ``d`` tilts its facets by about ``d / h``, by which their tangential traces differ from the plane's.
    ``P``: the values of the mesh's points, as for :class:`_Section`.
    """
    V3, Vt, q = section.space_3d, section.space_t, section.quadrature_order
    with torch.inference_mode(False):
        trace = V3.trace(torch.from_numpy(section.ids), q).to(_CPU).double()
        trace.update_points(P)
        evaluator = Vt.evaluator(q).double()
        evaluator.update_points(section.mesh2d.points.detach().to(torch.float64))
    with torch.no_grad():
        u3 = torch.zeros(V3.n_dofs, dtype=torch.float64)
        dofs = torch.from_numpy(np.sort(section.map3))
        u3[dofs] = 1.0 + 0.5 * torch.arange(dofs.numel(), dtype=torch.float64) / max(dofs.numel(), 1)
        value = trace.value(u3, "minus")
        n = trace.normal
        tangent = value - (value * n).sum(-1, keepdim=True) * n
        u2 = u3[torch.from_numpy(section.map3)]
        mapped = evaluator.value(u2) @ section.axes.T                              # [F, Q, 3]
        x3, x2 = trace.x, evaluator.x @ section.axes.T + section.origin
        scale = float(tangent.abs().max())
        error = float((tangent - mapped).abs().max()) if tangent.shape == mapped.shape else math.inf
        off = float((x3 - x2).abs().max()) if x3.shape == x2.shape else math.inf
    # the 2-D points are the projections of the 3-D ones onto the port's plane: apart by the coplanarity at most
    rtol = max(TRACE_RTOL, PLANARITY_FACTOR * section.planarity)
    if not (error <= rtol * scale and off <= 2 * COPLANAR_RTOL * section.extent):
        raise RuntimeError(f"port_modes: the N1curl field of the 2-D cross-section does not reproduce the tangential "
                           f"trace of the 3-D field (relative difference {error / max(scale, 1e-300):.3e}, tolerance "
                           f"{rtol:.1e} for a port planar to {section.planarity:.1e}; points {off:.3e} apart); the 2-D "
                           f"DOFs are not the port's trace DOFs")


# ---------------------------------------------------------------------------
# dense assembly of the pencil on the free DOFs
# ---------------------------------------------------------------------------
def _scatter(local: torch.Tensor, rows: torch.Tensor, cols: torch.Tensor, n_rows: int, n_cols: int) -> torch.Tensor:
    """Dense ``[n_rows, n_cols]`` from local blocks ``[E, a, b]`` at positions ``rows [E, a]``, ``cols [E, b]`` (−1: out)."""
    keep = (rows[:, :, None] >= 0) & (cols[:, None, :] >= 0)
    r = rows[:, :, None].expand(keep.shape)[keep]
    c = cols[:, None, :].expand(keep.shape)[keep]
    out = torch.zeros(n_rows, n_cols, dtype=local.dtype)
    return out.index_put((r, c), local[keep], accumulate=True)


class _Pencil:
    """The dense matrices of the pencil on the free DOFs, at the live 2-D points (private)."""

    def __init__(self, section: _Section, p2: torch.Tensor, k0: torch.Tensor, eps2: torch.Tensor,
                 mu_inv2: torch.Tensor, complex_: bool):
        Vt, Vz, q = section.space_t, section.space_z, section.quadrature_order
        with torch.inference_mode(False):
            ev_t, ev_z = Vt.evaluator(q), Vz.evaluator(q)
        weights = ev_t._canonical["w"]
        if not bool((weights > 0).all()):
            raise ValueError(f"the triangle rule of quadrature_order = {q} has a negative weight "
                             f"({float(weights.min()):.4g}), which port_modes refuses (as the ports do): pass "
                             f"2 * degree (the default) or another order whose rule has positive weights (on "
                             f"triangles, every order but 3 and 7)")
        ev_t.update_points(p2)
        ev_z.update_points(p2)
        self.ev_t, self.ev_z = ev_t, ev_z
        bt = ev_t.basis(derivative=True)
        bz = ev_z.basis(derivative=True)
        phi, curl = bt["value"], bt["curl"]                                         # [E, Q, nt, 2], [E, Q, nt]
        psi, grad = bz["value"], bz["grad"]                                         # [E, Q, nz], [E, Q, nz, 2]
        if psi.dim() == 2:
            psi = psi.expand(curl.shape[0], *psi.shape)
        w = ev_t.JxW
        if w.shape[1] != phi.shape[1]:
            w = w.expand(phi.shape[0], phi.shape[1])
        mass_t = torch.einsum("eq,eqid,eqjd->eij", w, phi, phi)
        curl_t = torch.einsum("eq,eqi,eqj->eij", w, curl, curl)
        mixed = torch.einsum("eq,eqid,eqjd->eij", w, phi, grad)
        stiff_z = torch.einsum("eq,eqid,eqjd->eij", w, grad, grad)
        mass_z = torch.einsum("eq,eqi,eqj->eij", w, psi, psi)
        n_t, n_z = section.free_t.size, section.free_z.size
        pos_t = torch.full((Vt.n_dofs,), -1, dtype=torch.long)
        pos_t[torch.from_numpy(section.free_t)] = torch.arange(n_t)
        pos_z = torch.full((Vz.n_dofs,), -1, dtype=torch.long)
        pos_z[torch.from_numpy(section.free_z)] = torch.arange(n_z)
        rt, rz = pos_t[Vt.cell_dofs], pos_z[Vz.cell_dofs]
        mi = mu_inv2 if mu_inv2.dim() == 0 else mu_inv2[:, None, None]
        ep = eps2 if eps2.dim() == 0 else eps2[:, None, None]
        k2 = k0 * k0
        self.T = _scatter(mass_t, rt, rt, n_t, n_t)                                # real
        self.Btt = _scatter(mi * mass_t, rt, rt, n_t, n_t)
        self.Att = _scatter(mi * curl_t - k2 * ep * mass_t, rt, rt, n_t, n_t)
        self.Btz = _scatter(mi * mixed, rt, rz, n_t, n_z)
        self.Bzz = _scatter(mi * stiff_z - k2 * ep * mass_z, rz, rz, n_z, n_z)
        dtype = torch.complex128 if complex_ else torch.float64
        self.Btt, self.Att, self.Btz, self.Bzz = (m.to(dtype) for m in (self.Btt, self.Att, self.Btz, self.Bzz))
        self.dtype = dtype
        self.n_t, self.n_z = n_t, n_z

    def reduced(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """``(X_t, X_z)``: ``B [X_t; X_z] = [A_tt; 0]``, with ``B`` checked nonsingular through its LU pivots."""
        n_t, n_z = self.n_t, self.n_z
        B = torch.cat([torch.cat([self.Btt, self.Btz], 1), torch.cat([self.Btz.T, self.Bzz], 1)], 0)
        rhs = torch.cat([self.Att, torch.zeros(n_z, n_t, dtype=self.dtype)], 0)
        with torch.no_grad():
            scale = B.detach().abs().amax(1)
            if not bool((scale > 0).all() & torch.isfinite(scale).all()):
                raise ValueError("the matrix B of the mode problem has a zero or non-finite row")
            scale = scale.rsqrt()
        s = scale.to(self.dtype)
        LU, pivots, info = torch.linalg.lu_factor_ex(s[:, None] * B * s[None, :])
        with torch.no_grad():
            d = LU.detach().diagonal().abs()
            top = float(d.max()) if d.numel() else 1.0
            ok = int(info) == 0 and bool(torch.isfinite(d).all()) and bool((d > PIVOT_RTOL * top).all())
        if not ok:
            small = float(d.min()) if d.numel() else 0.0
            raise ValueError(f"the matrix B of the mode problem is singular (after a symmetric scaling its smallest LU "
                             f"pivot is {small / top:.3e} of the largest): its Schur complement −k0² M_zz is "
                             f"nonsingular for an exact facet rule and k0 > 0, so check quadrature_order (>= 2 * "
                             f"degree), the materials and the PEC conditions")
        X = s[:, None] * torch.linalg.lu_solve(LU, pivots, s[:, None] * rhs)
        return X[:n_t], X[n_t:]


# ---------------------------------------------------------------------------
# clusters, conjugate pairs and their diagonalisation
# ---------------------------------------------------------------------------
def _components(n: int, edges: List[Tuple[int, int]]) -> np.ndarray:
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in edges:
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)
    return np.array([find(i) for i in range(n)], dtype=np.int64)


class _Spectrum:
    """Sorted eigenvalues, clusters, conjugate pairs and the listed units of the reduced matrix (private).

    ``lossless``: the materials are real (also when given in a complex dtype); default ``real_input``.
    """

    def __init__(self, lam: np.ndarray, real_input: bool, k2: float, n_modes: int, lossless: Optional[bool] = None):
        n = lam.shape[0]
        b2 = -lam
        scale = np.maximum(np.abs(b2), k2)
        self.real_input = real_input
        self.lossless = real_input if lossless is None else bool(lossless)
        self.is_real = np.abs(b2.imag) <= REAL_RTOL * scale
        partner = np.full(n, -1, dtype=np.int64)
        if real_input:                                       # LAPACK returns exact conjugate pairs of a real matrix
            free = set(i for i in range(n) if lam[i].imag < 0)
            for i in (i for i in range(n) if lam[i].imag > 0):
                j = i + 1                                    # LAPACK's order: the pair is adjacent
                if j not in free or lam[j] != np.conj(lam[i]):
                    if not free:
                        raise RuntimeError("port_modes: the complex eigenvalues of the real reduced matrix are not "
                                           "in conjugate pairs")
                    j = min(free, key=lambda j: abs(lam[j] - np.conj(lam[i])))
                partner[i], partner[j] = j, i
                free.discard(j)
            if free:
                raise RuntimeError("port_modes: the complex eigenvalues of the real reduced matrix are not in "
                                   "conjugate pairs")
            b2 = np.where(self.is_real, b2.real, b2)
        self.b2, self.partner = b2, partner
        # clusters: connected components of |b2_i - b2_j| <= CLUSTER_RTOL max(|b2_i|, |b2_j|, k0²); for real materials
        # among modes on the same side of the real axis (real ones, or non-real ones of the same sign of Im β²), so
        # that a conjugate pair close to the real axis (|Im β²| just above REAL_RTOL) is a pair, not a cluster of real
        # modes. Lossy materials have neither pairs nor real clusters: no side there, so that REAL_RTOL never cuts
        # through modes in one half-plane
        if self.lossless:
            side = np.where(self.is_real, 0, np.sign(b2.imag)).astype(np.int64)
        else:
            side = np.zeros(n, dtype=np.int64)
        by_real = np.argsort(b2.real, kind="stable")
        re = b2.real[by_real]
        bound = CLUSTER_RTOL * max(float(np.abs(b2).max()) if n else 0.0, k2)
        edges = []
        for a in range(n):
            i = by_real[a]
            stop = int(np.searchsorted(re, re[a] + bound, side="right"))
            for c in range(a + 1, stop):
                j = by_real[c]
                if side[i] == side[j] and abs(b2[i] - b2[j]) <= CLUSTER_RTOL * max(abs(b2[i]), abs(b2[j]), k2):
                    edges.append((int(i), int(j)))
        self.label = _components(n, edges)
        self.order = np.lexsort((b2.imag, np.abs(b2.imag), -b2.real))
        self.position = np.empty(n, dtype=np.int64)
        self.position[self.order] = np.arange(n)
        members: Dict[int, List[int]] = {}
        for i in range(n):
            members.setdefault(int(self.label[i]), []).append(i)
        self.members = members
        # the listed modes: the first n_modes, extended over clusters and conjugate partners to a fixed point
        listed = set(int(i) for i in self.order[:n_modes])
        while True:
            grown = set(listed)
            for i in listed:
                grown.update(members[int(self.label[i])])
                if partner[i] >= 0:
                    grown.update(members[int(self.label[partner[i]])])
            if grown == listed:
                break
            listed = grown
        labels = sorted({int(self.label[i]) for i in listed}, key=lambda c: min(self.position[members[c]]))
        self.units = [sorted(members[c], key=lambda i: self.position[i]) for c in labels]
        self.listed = listed

    def kind(self, unit: List[int]) -> str:
        """``"simple"`` (one mode), ``"real"`` or ``"complex"`` (a cluster).

        ``"real"``: every member is real (to ``REAL_RTOL``) and the materials are real, given in a real dtype (a
        self-conjugate cluster of a real matrix) or in a complex one (§19.1: the cluster then takes a real basis of
        ``span(Re U, Im U)``; simple modes of a complex dtype are not snapped, §18.4). Every other cluster is complex.
        """
        if len(unit) == 1:
            return "simple"
        if all(bool(self.is_real[i]) for i in unit):
            if self.real_input:
                if all(self.partner[i] < 0 or int(self.partner[i]) in unit for i in unit):
                    return "real"
            elif self.lossless:
                return "real"
        return "complex"

    def partner_unit(self, unit: List[int]) -> Optional[int]:
        """For a complex cluster or simple complex mode of a real matrix, the index of its conjugate unit."""
        if not self.real_input or self.partner[unit[0]] < 0 or int(self.partner[unit[0]]) in unit:
            return None
        target = int(self.label[self.partner[unit[0]]])
        for index, other in enumerate(self.units):
            if int(self.label[other[0]]) == target:
                return index
        return None


def _real_orthogonal_diagonaliser(Z: np.ndarray) -> np.ndarray:
    """A real orthogonal ``O`` with ``Oᵀ Z O`` diagonal, ``Z`` unitary and complex symmetric (``Re Z``, ``Im Z`` commute)."""
    A, B = Z.real, Z.imag
    A = (A + A.T) / 2
    B = (B + B.T) / 2
    a, O = np.linalg.eigh(A)
    p, i = a.shape[0], 0
    while i < p:
        j = i + 1
        while j < p and a[j] - a[i] <= BLOCK_RTOL:
            j += 1
        if j - i > 1:                                        # a repeated eigenvalue of Re Z: refine with Im Z
            block = O[:, i:j]
            _, inner = np.linalg.eigh(block.T @ B @ block)
            O[:, i:j] = block @ inner
        i = j
    return O


def _takagi(H: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The Autonne–Takagi factorisation ``H = W diag(σ) Wᵀ`` of a complex symmetric ``H`` (``W`` unitary, ``σ >= 0``).

    From the SVD ``H = U Σ Vᴴ``: in each block of equal singular values ``conj(V_b) = U_b Z_b`` with ``Z_b`` unitary
    and complex symmetric, ``Z_b = O diag(e^{iφ}) Oᵀ`` with ``O`` real orthogonal (``Re Z_b`` and ``Im Z_b`` commute;
    a repeated eigenvalue of ``Re Z_b`` is refined with ``Im Z_b``), and ``W_b = U_b O diag(e^{iφ/2})``.
    """
    U, s, Vh = np.linalg.svd(H)
    m = s.shape[0]
    W = np.zeros_like(U)
    i = 0
    top = float(s[0]) if m else 0.0
    while i < m:
        j = i + 1
        while j < m and s[i] - s[j] <= BLOCK_RTOL * top:
            j += 1
        Ub = U[:, i:j]
        Z = Ub.conj().T @ Vh[i:j, :].T
        Z = (Z + Z.T) / 2
        O = _real_orthogonal_diagonaliser(Z)
        phase = np.angle(np.diagonal(O.T @ Z @ O))
        W[:, i:j] = (Ub @ O) * np.exp(0.5j * phase)[None, :]
        i = j
    return W, s


def _cutoff_error(modes: List[int], k0: float) -> ValueError:
    return ValueError(f"modes {modes} are at their cut-off at k0 = {k0!r} (|β| <= {CUTOFF_RTOL} k0 sqrt(max|εr μr|)): "
                      f"their admittance is not defined; choose another k0")


def _inverse(matrix: np.ndarray) -> np.ndarray:
    """``matrix⁻¹`` of the eigenvalues of listed modes (diagonal, or real 2 × 2 blocks); ``ValueError`` if singular."""
    try:
        inverse = np.linalg.inv(matrix)
    except np.linalg.LinAlgError:
        inverse = None
    if inverse is None or not bool(np.isfinite(inverse).all()):
        raise ValueError("a listed mode is at its cut-off (λ = −β² = 0): its admittance is not defined; choose "
                         "another k0")
    return inverse


def _defective_error(m: int, what: str, values: np.ndarray) -> ValueError:
    return ValueError(f"a degenerate cluster of {m} modes is defective ({what} {np.asarray(values).tolist()}): an "
                      f"exceptional point of the guide, at which its modes cannot be biorthogonalised; choose another k0")


def _real_span(V: np.ndarray, Xt: np.ndarray, T: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """``(Q, Λ)``: a real orthonormal basis ``Q`` ``[n_t, m]`` of ``span(Re V, Im V)`` and ``Λ = Qᵀ X_t Q`` (§19.1).

    ``V`` ``[n_t, m]``: eigenvectors of a cluster of real modes of the real matrix ``X_t``, computed in complex
    arithmetic (lossless materials given in a complex dtype), each a real vector up to its phase and round-off;
    ``X_t Q = Q Λ`` to round-off. The orthonormal ``Q`` would hide nearly dependent eigenvectors (an exceptional
    point), so ``V`` itself is checked first, as the real path checks its basis: ``ValueError`` when the Hermitian
    Gram matrix ``V̂ᴴ T V̂`` of the unit columns ``V̂`` (whose eigenvalues are those of ``Uᵀ T U`` for the real vectors
    ``U``) has an eigenvalue at most ``DEFECTIVE_RTOL`` of the largest. ``[Re V̂, Im V̂]`` must have rank ``m``
    (``RuntimeError`` otherwise, an internal check).
    """
    m = V.shape[1]
    norms = np.linalg.norm(V, axis=0)
    Vn = V / np.where(norms > 0, norms, 1.0)[None, :]
    G = Vn.conj().T @ T @ Vn
    w = np.linalg.eigvalsh((G + G.conj().T) / 2)
    if not (w[-1] > 0 and w[0] > DEFECTIVE_RTOL * w[-1]):
        raise _defective_error(m, "the Gram matrix of its eigenvectors has the eigenvalues", w)
    Q, s, _ = np.linalg.svd(np.concatenate([Vn.real, Vn.imag], 1), full_matrices=False)
    if s.size > m and not s[m] <= SPAN_RTOL * s[0]:
        raise RuntimeError(f"port_modes: the eigenvectors of a cluster of {m} real modes do not span a real subspace "
                           f"(singular values {s[:m + 1].tolist()} of [Re U, Im U])")
    Q = Q[:, :m]
    return Q, Q.T @ Xt @ Q


def _diagonalise(kind: str, U: np.ndarray, lam_block: np.ndarray, Xz: np.ndarray, Btt: np.ndarray,
                 Btz: np.ndarray, T: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """``(X_c, Y_c)``: a biorthogonal basis of a cluster's span and its longitudinal parts.

    ``U`` ``[n_t, m]`` spans the cluster, ``lam_block`` ``[m, m]`` with ``X_t U = U lam_block`` (diagonal, or real
    2 × 2 blocks for the real basis of a conjugate pair), so ``Y_U = X_z U lam_block⁻¹`` keeps ``B_zt U + B_zz Y_U =
    0`` exactly. With ``W_U = B_tt U + B_tz Y_U`` and ``H = sym(Uᵀ W_U)``: a real cluster is diagonalised by the real
    symmetric pencil ``H q = μ (Uᵀ T U) q`` (Cholesky, then ``eigh``), which keeps a degenerate TE/TM pair apart; a
    complex cluster by the Autonne–Takagi factorisation of ``H``. ``ValueError`` for a defective cluster (a nearly
    dependent basis ``U``: ``Uᵀ T U`` or ``H`` nearly singular) and for a singular ``lam_block`` (a cut-off).
    """
    if kind == "real":                       # real data, possibly held in a complex dtype (lossless materials)
        U, lam_block, Xz, Btt, Btz, T = (np.real(a) for a in (U, lam_block, Xz, Btt, Btz, T))
    Y = Xz @ U @ _inverse(lam_block)
    W = Btt @ U + Btz @ Y
    H = U.T @ W
    H = (H + H.T) / 2
    if kind == "real":
        G = U.T @ T @ U
        G = (G + G.T) / 2
        w = np.linalg.eigvalsh(G)
        L = None
        if w[-1] > 0 and w[0] > DEFECTIVE_RTOL * w[-1]:
            try:
                L = np.linalg.cholesky(G)
            except np.linalg.LinAlgError:
                L = None
        if L is None:
            raise _defective_error(U.shape[1], "the Gram matrix of its basis has the eigenvalues", w)
        Linv = np.linalg.inv(L)
        C = Linv @ H @ Linv.T
        _, Q = np.linalg.eigh((C + C.T) / 2)
        V = Linv.T @ Q
    else:
        s = np.linalg.svd(H, compute_uv=False)
        if not (s.size and s[-1] > DEFECTIVE_RTOL * s[0]):
            raise _defective_error(U.shape[1], "its biorthogonality matrix has the singular values", s)
        Wt, _ = _takagi(H)
        V = Wt.conj()
    return U @ V, Y @ V


def _block_diagonal(blocks: List[np.ndarray], dtype) -> np.ndarray:
    size = sum(block.shape[0] for block in blocks)
    out = np.zeros((size, size), dtype=dtype)
    at = 0
    for block in blocks:
        m = block.shape[0]
        out[at:at + m, at:at + m] = block
        at += m
    return out


def _ritz(spectrum: "_Spectrum", lam: np.ndarray, vec: np.ndarray, Xz: np.ndarray, Att: np.ndarray, Btt: np.ndarray,
          Btz: np.ndarray, Bzz: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The Rayleigh–Ritz pairs ``(θ [K], x [n_t, K])`` of the pencil ``(diag(A_tt, 0), B)`` on the listed span.

    The span is that of the listed eigenvectors of ``X_t`` (a real basis for a real ``X_t``: a conjugate pair
    contributes ``Re v`` and ``Im v``), lifted to the full pencil with ``Y_U = X_z U Λ_U⁻¹`` (``Λ_U`` with real 2 × 2
    blocks for pairs, so that ``B_zt U + B_zz Y_U = 0``). The projected pencil is ``K × K``, complex symmetric (real
    for a real ``X_t``, whose eigenvalues then come in exact conjugate pairs) and well conditioned, so its
    eigenvectors carry no error of order ``eps ‖X_t‖ / (|λ| gap)`` inside the span.
    """
    order = sorted(spectrum.listed, key=lambda i: spectrum.position[i])
    real = spectrum.real_input
    columns, blocks, seen = [], [], set()
    for i in order:
        if i in seen:
            continue
        if real and lam[i].imag != 0:
            j = int(spectrum.partner[i])
            p = i if lam[i].imag > 0 else j
            a, b = lam[p].real, lam[p].imag
            columns += [vec[:, p].real, vec[:, p].imag]
            blocks.append(np.array([[a, b], [-b, a]]))
            seen.update((i, j))
        else:
            columns.append(vec[:, i].real if real else vec[:, i])
            blocks.append(np.array([[lam[i].real if real else lam[i]]]))
            seen.add(i)
    U = np.stack(columns, 1)
    Lam = _block_diagonal(blocks, np.float64 if real else np.complex128)
    Y = Xz @ U @ _inverse(Lam)
    A_hat = U.T @ Att @ U
    B_hat = U.T @ (Btt @ U + Btz @ Y) + Y.T @ (Btz.T @ U + Bzz @ Y)
    A_hat, B_hat = (A_hat + A_hat.T) / 2, (B_hat + B_hat.T) / 2
    theta, Q = scipy.linalg.eig(A_hat, B_hat)
    if not bool(np.isfinite(theta).all()):
        raise ValueError("the listed modes span a singular pencil (a mode of vanishing norm): choose another k0")
    return theta.astype(np.complex128), (U @ Q).astype(np.complex128)


def _off_diagonal(H: torch.Tensor) -> float:
    """``max_{k≠l} |H_kl| / sqrt(|H_kk H_ll|)`` (``0.0`` for one mode): how far the modes are from biorthogonal."""
    K = H.shape[0]
    if K < 2:
        return 0.0
    with torch.no_grad():
        a = torch.diagonal(H.detach()).abs().sqrt()
        return float((H.detach().abs() / (a[:, None] * a[None, :])).fill_diagonal_(0).max())


def _check_modes(beta: torch.Tensor, X: torch.Tensor, R: torch.Tensor, H: torch.Tensor, k0: float,
                 epsmu: float) -> None:
    """The checks of the listed modes (``ValueError``): cut-offs, vanishing norms ``N_k = H_kk``, a singular ``H``.

    A mode is at its cut-off when ``|β_k| <= 1e-12 k0 sqrt(epsmu)`` (``epsmu`` the largest ``|εr μr|``), its norm
    vanishes when ``|N_k| <= 1e-12 ‖x_k‖ ‖r_k‖``, and ``H`` is singular when the smallest singular value of the
    equilibrated ``S H S`` (``S = diag(|H_kk|^{-1/2})``, the corner block of :class:`PortSystem`) is at most
    ``1e-12`` of the largest.
    """
    K = H.shape[0]
    with torch.no_grad():
        cutoff = [k for k in range(K) if float(beta[k].detach().abs()) <= CUTOFF_RTOL * k0 * math.sqrt(epsmu)]
        if cutoff:
            raise _cutoff_error(cutoff, k0)
        N = torch.diagonal(H.detach())
        size = torch.linalg.vector_norm(X.detach(), dim=0) * torch.linalg.vector_norm(R.detach(), dim=0)
        vanish = [k for k in range(K) if not float(N[k].abs()) > NORM_RTOL * float(size[k])]
        if vanish:
            raise ValueError(f"modes {vanish} have a vanishing norm N_k = x_kᵀ r_k at k0 = {k0!r} (an exceptional or "
                             f"turning point of the guide): they cannot terminate the port; choose another k0")
        s = N.abs().rsqrt()
        sigma = torch.linalg.svdvals(s[:, None] * H.detach() * s[None, :])
        if not float(sigma[-1]) > SINGULAR_RTOL * float(sigma[0]):
            raise ValueError(f"the biorthogonality matrix sym(Xᵀ R) of the listed modes is singular at k0 = {k0!r} "
                             f"(equilibrated, its singular values reach {float(sigma[-1] / sigma[0]):.3e} of the "
                             f"largest): nearly dependent modes; choose another k0 or n_modes")


# ---------------------------------------------------------------------------
# the listed modes and the derivatives of the listed simple eigenpairs
# ---------------------------------------------------------------------------
def _listed_modes(job: _Sink, Xt: torch.Tensor, Xz: torch.Tensor, Att: torch.Tensor, Btt: torch.Tensor,
                  Btz: torch.Tensor, Bzz: torch.Tensor, T: torch.Tensor) -> _Sink:
    """The listed modes of the reduced matrix ``X_t`` (plain tensors, read with NumPy; private).

    ``job`` carries ``n_modes``, ``k0`` (a float), ``lossless``, ``epsmu`` and ``derivative`` (whether a derivative
    is asked, which a listed cluster refuses). Returns, per listed mode and unit by unit, the eigenvalue ``lam``,
    the transverse vector ``x`` scaled so that its largest entry ``x[i*]`` is ``1``, the longitudinal vector ``y``
    of a cluster's mode (``None`` for a simple mode, whose ``y = X_z x / λ`` is computed in the graph), whether it is
    real, ``i*``, and the units (the indices of the modes of each simple mode or cluster).
    """
    k_value, k2 = job.k0, job.k0 * job.k0
    lam_all, vec_all = torch.linalg.eig(Xt)
    lam_np, vec_np = lam_all.numpy(), vec_all.numpy()
    real_input = not Xt.is_complex()
    Xz_np = Xz.numpy()
    dense = (Btt.numpy(), Btz.numpy(), T.numpy())
    # the listed span from the eigenvalues of X_t, then its Rayleigh–Ritz pairs on the symmetric pencil (A, B):
    # inside the span of nearly degenerate modes the eigenvectors of X_t err by about eps ‖X_t‖ / (|λ| gap), which
    # the small, well-conditioned projected pencil removes
    listed = _Spectrum(lam_np, real_input, k2, job.n_modes, job.lossless)
    cutoff = sorted(int(listed.position[i]) for i in listed.listed
                    if abs(lam_np[i]) <= (CUTOFF_RTOL * k_value) ** 2 * job.epsmu)    # |β| <= 1e-12 k0 sqrt(εμ)
    if cutoff:
        raise _cutoff_error(cutoff, k_value)
    lam_np, vec_np = _ritz(listed, lam_np, vec_np, Xz_np, Att.numpy(), dense[0], dense[1], Bzz.numpy())
    spectrum = _Spectrum(lam_np, real_input, k2, lam_np.shape[0], job.lossless)
    if job.derivative and any(len(unit) > 1 for unit in spectrum.units):
        bad = [unit for unit in spectrum.units if len(unit) > 1]
        values = ", ".join(f"{complex(-lam_np[unit[0]]):.6g} ({len(unit)} modes)" for unit in bad)
        raise ValueError(f"derivatives are requested (k0, the materials or the points require grad or carry a "
                         f"forward-mode tangent) but listed modes form degenerate clusters at β² = {values}: "
                         f"port_modes differentiates simple eigenvalues only; compute these modes under "
                         f"torch.no_grad(), or list another n_modes")

    # the listed modes: (lam, x, y) per mode, unit by unit; y is None where y = X_z x / lam
    lam_list, x_list, y_list, real_list, istar, units = [], [], [], [], [], []
    done: Dict[int, Tuple[np.ndarray, Optional[np.ndarray], complex]] = {}
    for index, unit in enumerate(spectrum.units):
        kind = spectrum.kind(unit)
        partner = spectrum.partner_unit(unit)
        start = len(lam_list)
        if partner is not None and partner in done:              # the conjugates of a processed unit
            X, Y, lam = done[partner]
            X, Y, lam = X.conj(), (None if Y is None else Y.conj()), complex(np.conj(lam))
            real = False
        elif kind == "simple":
            i = unit[0]
            real = bool(spectrum.real_input and spectrum.is_real[i])     # then lam_np[i] is exactly real
            X = vec_np[:, [i]].real.astype(np.complex128) if real else vec_np[:, [i]].astype(np.complex128)
            Y = None
            lam = complex(lam_np[i].real) if real else complex(lam_np[i])
        else:
            if kind == "real" and not spectrum.real_input:
                # lossless materials in a complex dtype: the computed eigenvectors are complex combinations of real
                # modes, so the cluster takes a real basis of span(Re U, Im U)
                U, lam_block = _real_span(vec_np[:, unit], Xt.numpy().real, dense[2].real)
                lam = complex(-np.mean(spectrum.b2[unit].real))
            elif kind == "real":
                columns, blocks = [], []
                for i in unit:
                    if lam_np[i].imag == 0:
                        columns.append(vec_np[:, i].real)
                        blocks.append(np.array([[lam_np[i].real]]))
                    elif lam_np[i].imag > 0:
                        v = vec_np[:, i]
                        a, b = lam_np[i].real, lam_np[i].imag
                        columns += [v.real, v.imag]
                        blocks.append(np.array([[a, b], [-b, a]]))
                U = np.stack(columns, 1).astype(np.complex128)
                lam_block = np.zeros((U.shape[1], U.shape[1]), dtype=np.complex128)
                at = 0
                for block in blocks:
                    m = block.shape[0]
                    lam_block[at:at + m, at:at + m] = block
                    at += m
                lam = complex(-np.mean(spectrum.b2[unit].real))
            else:
                U = vec_np[:, unit].astype(np.complex128)
                lam_block = np.diag(lam_np[unit]).astype(np.complex128)
                lam = complex(np.mean(lam_np[unit]))
            X, Y = _diagonalise(kind, U, lam_block, Xz_np, *dense)
            X, Y = X.astype(np.complex128), Y.astype(np.complex128)
            real = kind == "real"
        done[index] = (X, Y, lam)
        for c in range(X.shape[1]):
            x = X[:, c]
            i_star = int(np.argmax(np.abs(x)))
            scale = x[i_star]
            x = x / scale
            lam_list.append(lam)
            x_list.append(x)
            y_list.append(None if Y is None else Y[:, c] / scale)
            real_list.append(real)
            istar.append(i_star)
        units.append(tuple(range(start, len(lam_list))))
    return _Sink(lam=lam_list, x=x_list, y=y_list, real=real_list, istar=istar, units=units)


def _bordered(block: torch.Tensor, column: torch.Tensor, row: torch.Tensor) -> torch.Tensor:
    """``[[block, column], [rowᵀ, 0]]`` ``[n + 1, n + 1]`` (differentiable; private)."""
    top = torch.cat([block, column[:, None]], 1)
    bottom = torch.cat([row, torch.zeros(1, dtype=row.dtype)])[None, :]
    return torch.cat([top, bottom], 0)


def _unit_vector(n: int, i: int) -> torch.Tensor:
    u = torch.zeros(n, dtype=torch.complex128)
    u[i] = 1.0
    return u


def _eigen_jvp(Xt, lam, vec, istar, dXt) -> Tuple[torch.Tensor, torch.Tensor]:
    """The tangents ``(λ̇ [K], ẋ [n_t, K])`` of the listed simple eigenpairs for the tangent ``Ẋ_t`` (private).

    Per mode, the bordered tangent system ``[[X_t − λ_k I, −x_k], [u_kᵀ, 0]] [ẋ_k; λ̇_k] = [−Ẋ_t x_k; 0]``: the
    derivative of ``X_t x_k = λ_k x_k`` with the normalisation ``u_kᵀ x_k = 1`` (``u_k = e_{i*}``) kept. Its matrix
    is the transpose of that of the adjoint system of :func:`_eigen_vjp`, so the two rules are adjoint to each
    other. Torch operations throughout: differentiable again.
    """
    n, K = vec.shape
    c = torch.complex128
    A, dA = Xt.to(c), dXt.to(c)
    eye = torch.eye(n, dtype=c)
    dlam, dvec = [], []
    for k in range(K):
        x = vec[:, k].to(c)
        M = _bordered(A - lam[k].to(c) * eye, -x, _unit_vector(n, istar[k]))
        rhs = torch.cat([-(dA @ x), torch.zeros(1, dtype=c)])
        solution = torch.linalg.solve(M, rhs)
        dvec.append(solution[:n])
        dlam.append(solution[n])
    return torch.stack(dlam), torch.stack(dvec, 1)


def _vanishes(*tensors: torch.Tensor) -> bool:
    """Whether every entry of ``tensors`` is zero, so that a mode's adjoint solve can be skipped; ``False`` where
    that cannot be read, under :func:`torch.func.vmap` (the cotangents of :func:`torch.func.jacrev` and
    :func:`torch.func.hessian`), which refuses data-dependent control flow (private)."""
    try:
        return not any(bool((t != 0).any()) for t in tensors)
    except RuntimeError:
        return False


def _eigen_vjp(Xt, lam, vec, istar, grad_lam, grad_vec, real_input: bool) -> torch.Tensor:
    """The gradient with respect to ``X_t`` of the listed simple eigenpairs, PyTorch's convention (private).

    Per mode, the bordered adjoint system ``[[X_tᵀ − λ_k I, u_k], [−x_kᵀ, 0]] [ξ_k; α_k] = [x̄_k; λ̄_k]`` with the
    holomorphic adjoints ``x̄_k = conj(grad_x_k)``, ``λ̄_k = conj(grad_λ_k)`` (PyTorch's conjugate Wirtinger
    convention; a missing gradient is zero), and ``X̄ = −Σ_k ξ_k x_kᵀ``: ``conj(X̄)`` for a complex ``X_t``, ``Re X̄``
    for a real one. Torch operations throughout: differentiable again (second derivatives).
    """
    n, K = vec.shape
    c = torch.complex128
    A = Xt.to(c)
    eye = torch.eye(n, dtype=c)
    out = torch.zeros(n, n, dtype=c)
    for k in range(K):
        xb = grad_vec[:, k].conj().to(c) if grad_vec is not None else torch.zeros(n, dtype=c)
        lb = grad_lam[k].conj().to(c) if grad_lam is not None else torch.zeros((), dtype=c)
        if _vanishes(xb, lb):
            continue
        x = vec[:, k].to(c)
        M = _bordered(A.T - lam[k].to(c) * eye, _unit_vector(n, istar[k]), -x)
        xi = torch.linalg.solve(M, torch.cat([xb, lb.reshape(1)]))[:n]
        out = out - torch.outer(xi, x)
    grad = out.real if real_input else out.conj()
    return grad.to(Xt.dtype)


class _ListedEigen(torch.autograd.Function):
    r"""The listed modes of ``X_t``; derivatives of their simple eigenpairs ``(λ_k, x_k)``, ``u_kᵀ x_k = 1`` (private).

    The forward runs :func:`_listed_modes` (on plain tensors, also under :mod:`torch.func`, see :class:`_Bottom`),
    leaves its record in ``job.listed`` and returns ``lam [K]`` and ``vec [n_t, K]`` (complex, ``vec[i*_k, k] ==
    1``). The derivatives are those of the eigenpairs of ``X_t`` (the other inputs enter the forward's
    Rayleigh–Ritz refinement only): :func:`_eigen_vjp` in reverse mode, :func:`_eigen_jvp` in forward mode, both
    bordered solves that never divide by a difference of eigenvalues and never touch the unlisted spectrum (whose
    degeneracies do not matter), written in torch operations so that they are differentiable again. A listed
    cluster refuses derivatives (``job.derivative``) in the forward. :func:`torch.func.vmap` raises
    :class:`NotImplementedError`, and so does forward mode over forward mode (:func:`_nested_forward_error`).
    """

    @staticmethod
    def forward(Xt, Xz, Att, Btt, Btz, Bzz, T, job):
        with torch.no_grad():
            listed = _listed_modes(job, *(m.detach() for m in (Xt, Xz, Att, Btt, Btz, Bzz, T)))
        job.listed = listed
        lam = torch.tensor(listed.lam, dtype=torch.complex128)
        vec = torch.from_numpy(np.stack(listed.x, 1).astype(np.complex128))
        return lam, vec

    @staticmethod
    def setup_context(ctx, inputs, output):
        Xt, job = inputs[0], inputs[-1]
        lam, vec = output
        ctx.istar = list(job.listed.istar)
        ctx.real_input = not Xt.is_complex()
        ctx.save_for_backward(Xt, lam, vec)
        ctx.save_for_forward(Xt, lam, vec)

    @staticmethod
    def backward(ctx, grad_lam, grad_vec):
        Xt, lam, vec = ctx.saved_tensors
        return (_eigen_vjp(Xt, lam, vec, ctx.istar, grad_lam, grad_vec, ctx.real_input),) + (None,) * 7

    @staticmethod
    def jvp(ctx, dXt, *tangents):
        Xt, lam, vec = ctx.saved_tensors
        if dXt is None:
            return torch.zeros_like(lam), torch.zeros_like(vec)
        # this rule runs with forward-mode AD switched off: under a second forward-mode transform its result would
        # miss the outer tangents of Xt, lam, vec and dXt, so refuse rather than return a wrong derivative
        nesting = _forward_nesting()
        if nesting is None or nesting > 1:
            raise _nested_forward_error(nesting)
        return _eigen_jvp(Xt, lam, vec, ctx.istar, dXt)

    @staticmethod
    def vmap(info, in_dims, *args):
        raise _vmap_error()


# ---------------------------------------------------------------------------
# the modes
# ---------------------------------------------------------------------------
class PortModes:
    r"""Numerical modes of a port's cross-section, from :func:`port_modes` (experimental).

    A read-only record of the ``K`` listed modes at one free-space
    wavenumber ``k0`` and at the points of the mesh when :func:`port_modes`
    ran, built by :func:`port_modes` only: it keeps a copy of the coordinates
    of the port's vertices, and a
    :class:`~tensormesh.space.MultiModeWavePort` refuses the modes at other
    points, also after an in-place change of ``mesh.points``. Every mode ``k`` is a
    discrete field of the port's own trace space: its transverse electric
    field ``e_t,k`` is the trace of a DOF vector ``x_k`` of the 3-D
    ``"N1curl"`` field on the port's free DOFs (those on the closure of its
    facets that are not PEC), so a :class:`~tensormesh.space.MultiModeWavePort`
    launches and reads it exactly, without projection. ``g_k = μr⁻¹ (iβ_k
    e_t,k + ∇_t e_z,k)`` is its admittance field, ``r_k`` (``F ↦ ∮ g_k · F``)
    its port functional and ``N_k = x_kᵀ r_k`` its norm; the modes are
    biorthogonal, ``x_kᵀ r_l = 0`` for ``k ≠ l`` (unconjugated, lossy media
    included), not orthogonal in ``L²`` on inhomogeneous cross-sections. In
    floating point the eigenvectors of nearly degenerate modes are
    biorthogonal only to about ``ε ‖X_t‖ / (|λ| gap)``, so the port works
    with the whole matrix ``H = sym(Xᵀ R)`` (port term ``R H⁻¹ Rᵀ``), whose
    off-diagonal size :attr:`biorthogonality` reports.

    Attributes
    ----------
    k0 : float
        The free-space wavenumber of the modes.
    n_modes : int
        ``K``, the number of listed modes (``n_modes`` of :func:`port_modes`
        extended over degenerate clusters and conjugate pairs).
    n_requested : int
        The ``n_modes`` asked for.
    degree, quadrature_order : int
        The degree of the spaces and the exactness degree of the facet rule.
    facets : torch.Tensor
        ``[F]`` long, the port's facet ids, ascending, on the mesh's device.
    dirichlet : torch.Tensor
        ``[n_dofs]`` bool, the port's PEC DOFs among those of the 3-D
        ``"N1curl"`` field of this degree on the mesh (single field, no
        offset), on the mesh's device; a copy.
    beta : torch.Tensor
        ``[K]`` complex, the propagation constants: real and positive for
        forward propagating modes (negative for backward waves, whose power
        flows against their phase), ``−iα`` (``α > 0``) for evanescent ones,
        ``Im β <= 0`` for complex and lossy modes.
    gamma : torch.Tensor
        ``[K]`` complex, the Rayleigh admittance ``N_k / (x_kᵀ T x_k)``
        (``T`` the port operator ``∮ (n × E) · (n × F)``), the modal admittance
        of a ``TE``, ``TM`` or ``TEM`` mode; ``nan`` where ``|x_kᵀ T x_k| <=
        1e-8 x_kᴴ T x_k`` (complex modes).
    propagating : torch.Tensor
        ``[K]`` bool at :attr:`k0`. For real materials (also given in a
        complex dtype) ``Re β² > 0`` and ``|Im β²| <= 1e-10 max(|β²|, k0²)``:
        the complex modes of a lossless guide, which carry no net power
        alone, are not propagating. For lossy materials ``Re β² > 0`` (a
        classification only: every lossy mode decays).
    kinds : tuple of str
        ``"TE"`` when ``ρ_z <= 1e-6``, ``"TM"`` when ``ρ_c <= 1e-6``,
        ``"TEM"`` when both, ``"hybrid"`` otherwise, with the dimensionless
        ratios ``ρ_c = ‖μr^{-1/2} curl_t e_t‖² / (‖μr^{-1/2} curl_t e_t‖² +
        k0² ‖εr^{1/2} e_t‖²)`` (no transverse curl, so no ``H_z``) and ``ρ_z =
        ‖∇_t e_z‖ / (|β| ‖e_t‖ + ‖∇_t e_z‖)``, with the moduli of complex
        materials.
    clusters : tuple of tuple of int
        The listed modes that form degenerate clusters (within ``1e-8``),
        each as a tuple of mode indices.
    norms : torch.Tensor
        ``[K]`` complex, ``N_k = H_kk``.
    aligned : torch.Tensor
        ``[K]`` bool: the modes aligned to the modes of ``reference=`` of
        :func:`port_modes` (simple modes matched to simple ones, scaled to
        ``|N_k| = 1`` with the sign that follows the reference); all
        ``False`` without a reference.
    biorthogonality : float
        ``max_{k≠l} |H_kl| / sqrt(|H_kk H_ll|)`` of ``H = sym(Xᵀ R)`` (``0`` for
        one mode): round-off for well separated modes, larger for nearly
        degenerate ones, whose eigenvectors are less accurate.
    vectors, functionals : torch.Tensor
        ``[n_dofs, K]`` complex, ``X`` (the DOF vectors ``x_k``) and ``R``
        (the functionals ``r_k``) on the 3-D field's numbering, zero off the
        port's free DOFs (new tensors at every access).
    free_dofs : torch.Tensor
        ``[n_F]`` long, the port's free DOFs (ascending), on the mesh's device.
    n_dofs : int
        The DOFs of the 3-D ``"N1curl"`` field of this degree on the mesh
        (the length of ``dirichlet`` and of the columns of ``vectors``).
    mesh2d : tensormesh.Mesh
        The 2-D triangle mesh of the cross-section (float64, CPU): the
        port's vertices in ascending 3-D order, in the frame :attr:`frame`,
        the triangles in the order of :attr:`facets`.
    space_t, space_z : FunctionSpace
        The ``"N1curl"`` and ``"Lagrange"`` spaces on :attr:`mesh2d`.
    e_t, e_z : torch.Tensor
        ``[K, space_t.n_dofs]`` and ``[K, space_z.n_dofs]`` complex: the DOF
        vectors of ``e_t,k`` and ``e_z,k`` on the 2-D spaces (CPU).
    frame : tuple of torch.Tensor
        ``(origin [3], axes [3, 2], normal [3])`` float64 CPU, detached:
        ``p_2d = (x − origin) @ axes``, ``normal = û × v̂`` the inward normal
        of the port.
    dtype, device
        The real dtype and the device of the mesh's points, on which the
        tensors live (complex counterpart for complex quantities).

    Notes
    -----
    Without ``reference=``, the phase of every mode is fixed by its largest
    transverse DOF, which is ``1`` (real for a real ``β²`` of real
    materials, given in a real dtype). The index of that DOF is chosen
    without gradient, so the scale-dependent outputs (``vectors``,
    ``functionals``, ``norms``, the 2-D fields, the profiles) are not
    continuous where two DOFs tie for the largest modulus, as on symmetric
    meshes: there mode ``k`` changes by a factor ``c_k`` of modulus 1 (``−1``
    for a real mode). The S-parameters use the vectors ``x_k / sqrt(N_k)``
    (principal root), which such a factor changes by the sign ``σ_k = c_k
    sqrt(N_k) / sqrt(c_k² N_k) = ±1``: an S-parameter from mode ``k`` to
    mode ``l`` of the same or another port changes by ``σ_k σ_l``, so that a
    transmission coefficient or the coupling of two modes can change sign
    where the index of one of its modes changes, and, for a lossy mode, also
    where ``N_k`` crosses the negative real axis. Continuous are ``β``,
    ``γ``, the port term, every ``|S|`` (the powers) and the reflection of a
    mode into itself (``k = l`` at one port). With ``reference=`` the
    S-parameters are continuous along a sweep (see *Phase reference* in
    :func:`port_modes`, and :attr:`aligned`). Inside a
    degenerate cluster the modes are one biorthogonal basis of its span,
    which is arbitrary (it may differ between platforms): the port term
    depends on the span only, and per-mode S-parameters inside a cluster
    depend on the basis, so that only invariants of the cluster (its block
    of ``|S|²`` sums, say) compare.
    """

    def __init__(self, **state):
        self.__dict__.update(state)

    # ------------------------------------------------------------------ #
    # state
    # ------------------------------------------------------------------ #
    k0 = property(lambda self: self._k0, doc="The free-space wavenumber of the modes (a float).")
    n_modes = property(lambda self: int(self._N.shape[0]), doc="``K``, the number of listed modes.")
    n_requested = property(lambda self: self._requested, doc="The ``n_modes`` asked of :func:`port_modes`.")
    degree = property(lambda self: self._degree, doc="The degree of the spaces.")
    quadrature_order = property(lambda self: self._quadrature_order, doc="The exactness degree of the facet rule.")
    kinds = property(lambda self: self._kinds, doc="``\"TE\"``, ``\"TM\"``, ``\"TEM\"`` or ``\"hybrid\"`` per mode.")
    clusters = property(lambda self: self._clusters, doc="The degenerate clusters among the listed modes.")
    mesh2d = property(lambda self: self._section.mesh2d, doc="The 2-D mesh of the cross-section.")
    space_t = property(lambda self: self._section.space_t, doc="The ``\"N1curl\"`` space on :attr:`mesh2d`.")
    space_z = property(lambda self: self._section.space_z, doc="The ``\"Lagrange\"`` space on :attr:`mesh2d`.")
    dtype = property(lambda self: self._dtype, doc="The real dtype of the mesh's points.")
    device = property(lambda self: self._device, doc="The device of the mesh's points.")
    n_dofs = property(lambda self: self._section.space_3d.n_dofs, doc="DOFs of the 3-D field of this degree.")
    biorthogonality = property(lambda self: self._biorthogonality,
                               doc="``max_{k≠l} |H_kl| / sqrt(|H_kk H_ll|)`` of ``H = sym(Xᵀ R)``.")

    @property
    def frame(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(origin [3], axes [3, 2], normal [3])``, float64 on the CPU (detached copies; the profiles and their
        gradients use the frame computed from the live points, see :func:`port_modes`)."""
        s = self._section
        return s.origin.clone(), s.axes.clone(), s.normal.clone()

    @property
    def facets(self) -> torch.Tensor:
        """``[F]`` long: the port's facet ids, ascending, on the mesh's device."""
        return torch.from_numpy(self._section.ids).to(self._device)

    @property
    def dirichlet(self) -> torch.Tensor:
        """``[n_dofs]`` bool: the port's PEC DOFs on the 3-D field's numbering, on the mesh's device (a copy)."""
        return torch.from_numpy(self._section.dirichlet3.copy()).to(self._device)

    @property
    def free_dofs(self) -> torch.Tensor:
        """``[n_F]`` long: the port's free DOFs on the 3-D field's numbering, ascending, on the mesh's device."""
        return torch.from_numpy(self._section.free3.copy()).to(self._device)

    @property
    def beta(self) -> torch.Tensor:
        """``[K]`` complex: the propagation constants."""
        return _usable(self._beta)

    @property
    def gamma(self) -> torch.Tensor:
        """``[K]`` complex: the Rayleigh admittances ``N_k / (x_kᵀ T x_k)`` (``nan`` where undefined)."""
        return _usable(self._gamma)

    @property
    def propagating(self) -> torch.Tensor:
        """``[K]`` bool: the propagating modes (real materials: ``Re β² > 0`` and ``β²`` real; lossy: ``Re β² > 0``)."""
        return self._propagating.clone()

    @property
    def norms(self) -> torch.Tensor:
        """``[K]`` complex: ``N_k = x_kᵀ r_k``."""
        return _usable(self._N)

    @property
    def aligned(self) -> torch.Tensor:
        """``[K]`` bool: the modes aligned to the modes of ``reference=`` (simple modes matched to simple ones; all
        ``False`` without a reference), on the mesh's device (a copy)."""
        return self._aligned.clone()

    def _dense(self, free: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(self.n_dofs, free.shape[1], dtype=free.dtype, device=free.device)
        return out.index_copy(0, torch.from_numpy(self._section.free3).to(free.device), free)

    @property
    def vectors(self) -> torch.Tensor:
        """``[n_dofs, K]`` complex: the DOF vectors ``x_k`` (zero off the free DOFs; a new tensor)."""
        return self._dense(_usable(self._X))

    @property
    def functionals(self) -> torch.Tensor:
        """``[n_dofs, K]`` complex: the functionals ``r_k`` (zero off the free DOFs; a new tensor)."""
        return self._dense(_usable(self._R))

    @property
    def e_t(self) -> torch.Tensor:
        """``[K, space_t.n_dofs]`` complex: the 2-D DOF vectors of the transverse fields (CPU)."""
        return _usable(self._et)

    @property
    def e_z(self) -> torch.Tensor:
        """``[K, space_z.n_dofs]`` complex: the 2-D DOF vectors of the longitudinal fields (CPU)."""
        return _usable(self._ez)

    # ------------------------------------------------------------------ #
    # profiles at the port's points
    # ------------------------------------------------------------------ #
    def _check_index(self, k) -> int:
        if isinstance(k, bool) or not isinstance(k, numbers.Integral):
            raise TypeError(f"the mode index must be an integer, got {k!r}")
        if not -self.n_modes <= int(k) < self.n_modes:
            raise IndexError(f"mode index {k} out of range for {self.n_modes} modes")
        return int(k) % self.n_modes

    def _evaluators(self, quadrature_order):
        q = self._quadrature_order if quadrature_order is None else _check_int(quadrature_order,
                                                                               "quadrature_order", 1)
        s = self._section
        with torch.inference_mode(False):
            ev_t, ev_z = s.space_t.evaluator(q), s.space_z.evaluator(q)
        points = _usable(self._p2)
        ev_t.update_points(points)
        ev_z.update_points(points)
        return ev_t, ev_z

    def _out(self, values: torch.Tensor, real: bool) -> torch.Tensor:
        mapped = values @ _usable(self._axes).T.to(values.dtype)                  # the live axes: see port_modes
        if real:
            return mapped.real.to(device=self._device, dtype=self._dtype)
        return mapped.to(device=self._device, dtype=_complex_of(self._dtype))

    def profile(self, k, quadrature_order: Optional[int] = None) -> torch.Tensor:
        r"""The transverse electric field ``e_t,k`` at the port's facet quadrature points.

        Parameters
        ----------
        k : int
            The mode index.
        quadrature_order : int, optional
            The exactness degree of the facet rule; default the modes' own.

        Returns
        -------
        torch.Tensor
            ``[F, Qf, 3]`` at the points ``port.x`` of a port on
            :attr:`facets` (in their order) with that facet rule, tangential
            to the port; real for a real ``β²`` of real materials given in a
            real dtype, complex otherwise; on the mesh's device,
            differentiable like the modes. For inspection: passing it to
            :class:`~tensormesh.space.WavePort` needs an explicit
            ``dirichlet`` (and a real profile).
        """
        k = self._check_index(k)
        ev_t, _ = self._evaluators(quadrature_order)
        return self._out(ev_t.value(_usable(self._et)[k]), bool(self._real[k]))

    def admittance_profile(self, k, quadrature_order: Optional[int] = None) -> torch.Tensor:
        r"""The admittance field ``g_k = μr⁻¹ (iβ_k e_t,k + ∇_t e_z,k)`` at the port's facet quadrature points.

        ``g = γ e`` for a ``TE``, ``TM`` or ``TEM`` mode (``γ`` the modal
        admittance). For real materials given in a real dtype: purely
        imaginary for a real propagating ``β² > 0``, real for a real
        evanescent ``β² < 0`` (returned real then); complex otherwise.
        Parameters and shape as :meth:`profile`.
        """
        k = self._check_index(k)
        ev_t, ev_z = self._evaluators(quadrature_order)
        beta = _usable(self._beta2)[k]
        et = ev_t.value(_usable(self._et)[k])                                       # [F, Q, 2]
        gez = ev_z.grad(_usable(self._ez)[k])                                       # [F, Q, 2]
        mu_inv = _usable(self._mu_inv2)
        mi = mu_inv if mu_inv.dim() == 0 else mu_inv[:, None, None]
        g = mi * (1j * beta * et + gez)
        real = bool(self._real[k]) and bool(self._b2_real[k] < 0)
        return self._out(g, real)

    def __repr__(self) -> str:
        betas = ", ".join(f"{complex(b):.6g}" for b in self._beta.detach().cpu().tolist())
        return (f"PortModes(k0={self._k0:.6g}, n_modes={self.n_modes}, kinds={list(self._kinds)}, beta=[{betas}], "
                f"degree={self._degree}, n_facet={self._section.ids.size}, n_free={self._section.free3.size}, "
                f"dtype={self._dtype}, device={self._device})")


def _kinds(section: _Section, k0: float, et2: torch.Tensor, ez2: torch.Tensor, beta: torch.Tensor,
           eps2: torch.Tensor, mu_inv2: torch.Tensor) -> Tuple[str, ...]:
    """The kinds of the modes from the dimensionless ratios of the class notes (moduli of complex materials).

    On plain tensors (run through :func:`_bottom`), with evaluators of its own at the 2-D points of the section.
    """
    with torch.no_grad():
        q = section.quadrature_order
        with torch.inference_mode(False):
            ev_t, ev_z = section.space_t.evaluator(q), section.space_z.evaluator(q)
        p2 = section.mesh2d.points.detach().to(torch.float64)
        ev_t.update_points(p2)
        ev_z.update_points(p2)
        w = ev_t.JxW.detach()
        et2, ez2 = et2.detach(), ez2.detach()
        values = ev_t.value(et2)                                                    # [K, F, Q, 2]
        curls = ev_t.curl(et2)                                                      # [K, F, Q]
        grads = ev_z.grad(ez2)                                                      # [K, F, Q, 2]
        mi = mu_inv2.detach().abs()
        ep = eps2.detach().abs()
        mi = mi if mi.dim() == 0 else mi[:, None]
        ep = ep if ep.dim() == 0 else ep[:, None]
        curl_energy = (mi * w * curls.abs() ** 2).sum((-2, -1))
        mass_energy = k0 * k0 * (ep * w * (values.abs() ** 2).sum(-1)).sum((-2, -1))
        rho_curl = curl_energy / (curl_energy + mass_energy)
        norm_t = (w * (values.abs() ** 2).sum(-1)).sum((-2, -1)).sqrt()
        norm_z = (w * (grads.abs() ** 2).sum(-1)).sum((-2, -1)).sqrt()
        rho_z = norm_z / (beta.detach().abs() * norm_t + norm_z)
    out = []
    for c, z in zip(rho_curl.tolist(), torch.nan_to_num(rho_z, nan=0.0).tolist()):
        no_curl, no_z = c <= KIND_RTOL, z <= KIND_RTOL
        out.append("TEM" if no_curl and no_z else "TE" if no_z else "TM" if no_curl else "hybrid")
    return tuple(out)



# ---------------------------------------------------------------------------
# the phase reference: the listed modes matched to the modes of a reference
# ---------------------------------------------------------------------------
def _check_reference(reference, section: _Section, degree: int) -> None:
    """``reference`` is :class:`PortModes` of the same port: the same facets with the same vertices and triangles, as
    many DOFs on the mesh, the same free DOFs and degree, so that the DOFs of both correspond; the points may differ
    (private)."""
    if not isinstance(reference, PortModes):
        raise TypeError(f"reference must be PortModes (from port_modes), got {type(reference).__name__}")
    theirs = reference._section
    differ = [what for what, same in (
        ("degree", reference.degree == degree),
        ("facets", np.array_equal(theirs.ids, section.ids)),
        ("vertices of the facets", np.array_equal(theirs.verts, section.verts)),
        ("triangles", torch.equal(theirs.tri2, section.tri2)),
        ("number of DOFs on the mesh", theirs.space_3d.n_dofs == section.space_3d.n_dofs),
        ("free DOFs", np.array_equal(theirs.free3, section.free3))) if not same]
    if differ:
        raise ValueError(f"the reference holds the modes of another port: its {', '.join(differ)} differ from these "
                         f"({theirs.ids.size} facets, {theirs.free3.size} free DOFs of {theirs.space_3d.n_dofs} and "
                         f"degree {reference.degree}, against {section.ids.size}, {section.free3.size} of "
                         f"{section.space_3d.n_dofs} and {degree} here); the same facets with the same vertices and "
                         f"triangles, DOFs, PEC DOFs and degree are needed")


def _span_affinity(Q: np.ndarray, TQ: np.ndarray, V: np.ndarray, TV: np.ndarray) -> float:
    """The mean ``cos²`` of the principal angles between the spans of the columns of ``Q`` and of ``V`` in the inner
    product of ``T`` (``TQ = T Q``, ``TV = T V``): ``trace(G_Q⁻¹ C G_V⁻¹ Cᴴ) / min(dim)``, ``G_Q = Qᴴ T Q``,
    ``G_V = Vᴴ T V``, ``C = Qᴴ T V``. It depends on the two spans only, not on their bases; for one vector on a side
    it is ``cos²`` of the angle between the vector and the other span (private)."""
    C = Q.conj().T @ TV
    total = np.trace(np.linalg.solve(Q.conj().T @ TQ, C) @ np.linalg.solve(V.conj().T @ TV, C.conj().T)).real
    return float(total) / min(Q.shape[1], V.shape[1])


def _match(clusters, units, X: torch.Tensor, N: torch.Tensor, T: torch.Tensor, Xr: torch.Tensor, Nr: torch.Tensor):
    """The listed modes matched to the modes of a reference (plain tensors, see :class:`_Bottom`; private).

    ``clusters``, ``Xr`` and ``Nr``: the degenerate clusters, vectors and norms of the reference; ``units``: the
    simple modes and the degenerate clusters of the listed modes ``X``, ``N``. Every pair of a reference mode ``j``
    and a listed mode ``k`` takes the affinity of their units, :func:`_span_affinity`: ``cos²`` of the angle between
    ``x_j`` and ``x_k`` in the inner product of ``T`` (``|x_jᴴ T x_k|² / (x_jᴴ T x_j · x_kᴴ T x_k)``) for two simple
    modes, between one of them and the span of the other's cluster, or the mean ``cos²`` of the principal angles
    between the spans of two clusters, which does not depend on their bases. The assignment of largest total
    affinity matches them; inside the places of a reference cluster, and among the modes of a cluster here, any
    assignment is as good, and the listed order is kept. A place is aligned when its match has at least
    :data:`MATCH_MIN`, both modes are simple and their phases agree up to a sign. Returns ``order`` (``order[j]``:
    the listed mode in place of the reference's mode ``j``), whether each place is aligned and its sign ``s_j``: that
    of ``Re ê_jᴴ T ê_k``, ``ê = x / sqrt(N)`` the vectors that the S-parameters use, and the simple modes of the
    reference without a clear counterpart (a description of each).
    """
    import scipy.optimize

    Xn, Nn, Tm = X.numpy(), N.numpy(), T.numpy()
    Xr = Xr.to(device=_CPU, dtype=torch.complex128).numpy()
    Nr = Nr.to(device=_CPU, dtype=torch.complex128).numpy()
    K, Kr = Xn.shape[1], Xr.shape[1]
    if Kr != K:
        raise ValueError(f"the reference lists {Kr} modes, these modes {K}: a crossing of modes at the truncation "
                         f"boundary changed the count (degenerate clusters and conjugate pairs are never cut); align "
                         f"to modes with the same count, or list another n_modes")
    TXn, TXr = Tm @ Xn, Tm @ Xr
    old_clusters = [sorted(cluster) for cluster in clusters]
    new_clusters = [sorted(unit) for unit in units if len(unit) > 1]
    clustered_old = {j for g in old_clusters for j in g}
    clustered_new = {k for h in new_clusters for k in h}
    old_units = old_clusters + [[j] for j in range(K) if j not in clustered_old]
    new_units = new_clusters + [[k] for k in range(K) if k not in clustered_new]
    affinity = np.empty((K, K))                                                   # [Kr, K]
    for g in old_units:
        for h in new_units:
            affinity[np.ix_(g, h)] = _span_affinity(Xr[:, g], TXr[:, g], Xn[:, h], TXn[:, h])
    _, order = scipy.optimize.linear_sum_assignment(affinity, maximize=True)
    order = [int(k) for k in order]
    # the affinities tie inside the places of a reference cluster and among the modes of a cluster here: keep the
    # listed order in both (any assignment there is as good), sorting each in turn, with the places of a cluster here
    # read from the current order, until both hold; a sorting never adds an inversion to `order` and removes one when
    # it changes it, so this ends
    while True:
        before = list(order)
        for g in old_clusters:
            for j, k in zip(g, sorted(order[j] for j in g)):
                order[j] = k
        for h in new_clusters:
            places = [j for j in range(K) if order[j] in h]
            for j, k in zip(places, sorted(order[j] for j in places)):
                order[j] = k
        if order == before:
            break
    matched, signs, lost = [], [], []
    for j, k in enumerate(order):
        simple = j not in clustered_old and k not in clustered_new
        overlap = complex((Xr[:, j] / np.sqrt(Nr[j] + 0j)).conj() @ (TXn[:, k] / np.sqrt(Nn[k] + 0j)))
        clear = bool(affinity[j, k] >= MATCH_MIN and abs(overlap.real) >= 0.5 * abs(overlap))
        if simple and not clear:
            lost.append(f"{j} (cos² {float(affinity[j, k]):.3f})")
        matched.append(simple and clear)
        signs.append(-1.0 if simple and clear and overlap.real < 0 else 1.0)
    return order, matched, signs, lost


def port_modes(mesh, facets, k0, *, eps=None, mu=None, pec=None, natural=None, n_modes: int = 4, degree: int = 1,
               quadrature_order: Optional[int] = None, max_dense: int = 2000, reference=None) -> PortModes:
    r"""The guided modes of the planar cross-section of a waveguide port (experimental).

    Solves the eigenproblem of Lee, Sun and Cendes (see the module notes) on
    the 2-D mesh of the port's facets, with ``"N1curl"`` and ``"Lagrange"``
    spaces of the degree of the 3-D field built so that the 2-D ``"N1curl"``
    DOFs are the 3-D field's trace DOFs on the port (checked), with the
    port's facet rule and the materials of the tetrahedra behind the
    facets, and returns the ``n_modes`` modes of largest ``Re β²`` as
    :class:`PortModes` for
    :class:`~tensormesh.space.MultiModeWavePort`.

    Parameters
    ----------
    mesh : tensormesh.Mesh
        A 3-D mesh of straight tetrahedra (``"tetra"``), on any device, in any
        precision; the dense eigenproblem is solved on the CPU in float64 or
        complex128, and the results return to the mesh's device and dtype.
    facets : None, str, torch.Tensor or sequence
        The port's facets, a selector of boundary facets as in
        :class:`~tensormesh.space.SpaceFacetAssembler` (a side-set name, a
        mask, facet ids); coplanar (every vertex within ``1e-9`` times the
        port's extent of their plane; the check of the 2-D trace DOFs then
        allows ``max(1e-12, 100 δ)``, ``δ`` that relative distance) and on
        one side of the domain.
    k0 : float or torch.Tensor
        The free-space wavenumber ``2π f / c``, real and positive; a 0-d
        tensor may require grad.
    eps, mu : None, numbers.Number or torch.Tensor, optional
        The relative permittivity and permeability: ``None`` (1), a number, a
        0-d tensor, or a tensor ``[E]`` per tetrahedron (``element_data`` of
        the volume problem), real or complex (``Im εr < 0`` for a passive
        lossy medium), not zero; tensors may require grad. Each facet takes
        the value of the tetrahedron behind it.
    pec : None, str, sequence of str, torch.Tensor or sequence, optional
        Perfect conductors inside the cross-section, as facets of any kind
        (the facets of a zero-thickness trace, say): their edges in the port
        plane are PEC (``e_t · t = 0`` and ``e_z = 0``).
    natural : None, str, sequence of str, torch.Tensor or sequence, optional
        Boundary facets around the port whose edges in the port plane are
        left free (a magnetic or symmetry wall). Every other edge of the
        port's rim, shared with a boundary facet outside the port, is PEC;
        PEC wins at shared edges and vertices.
    n_modes : int, optional
        How many modes, ``1 <= n_modes <= n_t``; extended to whole degenerate
        clusters and (for real materials given in a real dtype)
        complex-conjugate pairs, which are never cut. Default 4.
    degree : int, optional
        The degree ``k`` of the spaces, 1 to 4 (that of the volume's
        ``"N1curl"`` field). Default 1.
    quadrature_order : int, optional
        The exactness degree of the facet rule, the port's; default ``2 k``.
        Rules with a negative weight (orders 3 and 7) are refused.
    max_dense : int, optional
        The largest number of free transverse unknowns ``n_t`` of the dense
        eigenproblem. Default 2000.
    reference : PortModes, optional
        Modes of the same port to follow, those of the previous step of a
        sweep over ``k0``, the materials or the points, say: the listed
        modes (the same set) take the order of the reference's, matched by
        their overlaps, and every simple mode matched to a simple mode is
        scaled to ``|N_k| = 1`` with the sign that follows the reference, so
        that the S-parameters are continuous along the sweep (see *Phase
        reference*). The reference is a constant: it chooses the order and
        the signs, and no derivative flows into it. Default ``None``: the
        modes in the order of ``Re β²``, each with its largest transverse DOF
        ``1``.

    Returns
    -------
    PortModes
        Sorted by ``(−Re β², |Im β²|, Im β²)``: real propagating modes
        before evanescent ones (complex modes of a large ``Re β²`` may come
        between them), conjugate pairs adjacent; degenerate clusters as
        contiguous blocks.

    Raises
    ------
    TypeError
        For a ``mesh`` that is not a :class:`~tensormesh.Mesh`, non-integer
        counts, a ``k0`` that is not a real number or real 0-d tensor,
        materials that are not numbers or floating tensors, a ``reference``
        that is not :class:`PortModes`.
    ValueError
        For a mesh that is not made of tetrahedra, invalid counts, a ``k0``
        that is not positive and finite, materials of the wrong shape or with
        a zero, an empty, non-planar or doubly oriented set of facets, ``pec``
        or ``natural`` that select port facets (``natural`` also for interior
        facets), a facet rule with a negative weight, no free DOF, a singular
        ``B``, a listed mode at its cut-off (``|β| <= 1e-12 k0 sqrt(max|εr
        μr|)``) or of vanishing norm (``|N_k| <= 1e-12 ‖x_k‖ ‖r_k‖``), a
        defective cluster, a singular biorthogonality matrix (the smallest
        singular value of the equilibrated ``sym(Xᵀ R)`` at most ``1e-12`` of
        the largest), and when derivatives are requested (in reverse or
        forward mode) and a listed mode is degenerate. For a ``reference``
        of another port (facets, PEC DOFs, degree) or with another number of
        modes.
    KeyError
        For an unknown side set.
    NotImplementedError
        For curved tetrahedra (``"tetra10"``), ports with identified
        (periodic) vertices, more than ``max_dense`` free transverse unknowns,
        under :func:`torch.func.vmap` (``k0``, ``eps``, ``mu`` or
        ``mesh.points`` batched), and for forward mode over forward mode
        (``jacfwd(jacfwd(f))``, ``jvp`` of ``jvp``; see *Derivatives*).
    RuntimeError
        If the 2-D DOFs are not the port's trace DOFs (an internal check).

    Notes
    -----
    *Modes.* ``e_t,k = x_k`` (physical scaling: the transverse field is the
    eigenvector itself), ``e_z,k = iβ_k y_k`` with ``y_k = λ_k⁻¹ X_z x_k``,
    ``r_k = iβ_k (B_tt x_k + B_tz y_k)``, ``N_k = x_kᵀ r_k``. A mode is real
    when ``|Im β²| <= 1e-10 max(|β²|, k0²)``; for real materials given in a
    real dtype such a mode has a real ``x_k`` (a simple mode of a complex
    dtype is not snapped to real). ``β`` takes the branch ``Im β <= 0``
    (decay away from the port), and for a real ``β² > 0`` (to ``1e-10``)
    the sign for which the mode carries power into the domain, ``Im x_kᴴ
    r_k > 0`` (``Im N_k > 0`` for a real mode; the Hermitian form does not
    change with a complex scaling of ``x_k``): a backward wave has ``β <
    0``. Every mode is scaled so that its largest transverse DOF is ``1``.

    *Clusters.* Modes within ``1e-8`` (relative, ``max(|β²|, k0²)``) form a
    cluster, never cut by ``n_modes``; for real materials only modes on the
    same side of the real axis (a conjugate pair near the real axis stays a
    pair). A cluster of real modes
    of real materials (the real basis also replaces a conjugate pair that
    LAPACK splits off a double eigenvalue; in a complex dtype, a real basis
    of the span of the real and imaginary parts of its eigenvectors) is
    diagonalised by the real symmetric pencil ``sym(Uᵀ W_U) q = μ (Uᵀ T U)
    q``, which separates a degenerate ``TE``/``TM`` pair and keeps the modes
    real, hence power-normalised; other clusters by an Autonne–Takagi
    factorisation. The transform acts on ``x``, ``y`` and ``r`` alike, and the
    cluster's modes share its mean ``β²``. The basis inside a cluster is
    arbitrary (see :class:`PortModes`). For real materials given in a real
    dtype the conjugate of a complex mode (or cluster) is listed with it and
    takes the conjugate fields; in a complex dtype the complex modes of a
    lossless guide are not paired (nothing of a complex dtype is snapped
    but a cluster of real modes), so ``n_modes`` may cut such a pair.

    *Nearly degenerate modes.* The eigenvectors of ``X_t`` err by about
    ``ε ‖X_t‖ / (|λ| gap)`` inside the span of nearly degenerate modes
    (``ε`` the machine epsilon), so the listed modes are refined by a
    Rayleigh–Ritz step on the symmetric pencil in their span, which leaves
    an error of about ``ε / gap``. The port uses the whole biorthogonality
    matrix ``H = sym(Xᵀ R)`` (port term ``R H⁻¹ Rᵀ``), exact whatever the
    remaining defect, which :attr:`PortModes.biorthogonality` reports; only a
    singular ``H`` raises.

    *Derivatives.* The modes are differentiable in ``k0``, the materials
    and the mesh points when every listed mode is simple, in reverse and in
    forward mode, and again (second and higher derivatives, in every
    composition but forward over forward, see below). The listed
    eigenpairs ``(λ_k, x_k)`` of ``X_t``, scaled so that ``x_k[i*] = 1``
    (``u_kᵀ x_k = 1``, ``u_k = e_{i*}``), carry a bordered solve per mode:
    the tangent system ``[[X_t − λ_k I, −x_k], [u_kᵀ, 0]] [ẋ_k; λ̇_k] =
    [−Ẋ_t x_k; 0]`` in forward mode and its transpose, the adjoint system,
    in reverse mode, so that the two modes agree; both are written in torch
    operations (and differentiate again) and never divide by a difference
    of eigenvalues, so degenerate *unlisted* modes do not matter. For the
    points, replace ``mesh.points`` by a tensor that requires grad (or
    carries a tangent); they act through the 2-D points ``(x − origin) @
    axes`` and, in :meth:`PortModes.profile` and
    :meth:`PortModes.admittance_profile`, through the ``axes`` that map the
    2-D fields to 3-D, with the frame computed from the live points
    (:attr:`PortModes.frame` is a detached copy).
    The derivatives are exact for deformations that keep the port planar,
    rotations and tilts of the port plane included; a deformation that bends
    the port is seen through its projection onto the mean plane. A listed
    degenerate cluster raises :class:`ValueError` when derivatives are
    requested, in either mode (compute such modes under
    ``torch.no_grad()``). At a lossless
    point given in a complex dtype (``εr = 4 + 0j``) the derivative with
    respect to ``Im εr`` is one-sided, from the passive side (``Im εr <
    0``): on the active side the decay branch takes the other root of a
    forward mode. The scale-dependent outputs (``vectors``, ``functionals``,
    ``norms``, the profiles) follow the index of the largest transverse DOF,
    chosen without gradient: where two DOFs tie for it (symmetric meshes) a
    mode changes by a factor of modulus 1 (a sign for a real mode), and the
    S-parameters between two different modes or ports may change sign,
    while ``β``, ``γ``, every ``|S|`` and the reflection of a mode into
    itself stay continuous (see :class:`PortModes`); with ``reference=`` no
    such jump remains (*Phase reference*).

    =======================================================  ======================================
    Derivative                                               Support
    =======================================================  ======================================
    reverse mode: ``backward``, ``torch.autograd.grad``      yes
    second and higher derivatives (``create_graph=True``)    yes
    forward mode: :mod:`torch.autograd.forward_ad`           yes
    :mod:`torch.func` (``grad``, ``jvp``, ``hessian``, ...)  yes, of the outputs of ``port_modes``
                                                             (see below)
    forward over forward (``jacfwd(jacfwd)``, ``jvp(jvp)``)  :class:`NotImplementedError`
                                                             (see below)
    :func:`torch.func.vmap`                                  :class:`NotImplementedError`
    a listed degenerate cluster                              :class:`ValueError`, in every mode
    =======================================================  ======================================

    ``port_modes`` reads its eigenproblem with NumPy below the transforms of
    :mod:`torch.func` (in the forward of an autograd function), so they apply
    to ``β``, ``γ``, the vectors, functionals, norms and profiles of the
    modes. :class:`~tensormesh.space.MultiModeWavePort`,
    :class:`~tensormesh.space.PortSystem` and the volume assemblers do not
    run under these transforms: differentiate the S-parameters with
    ``backward`` or :func:`torch.autograd.grad` (also twice) or with
    :mod:`torch.autograd.forward_ad`. :func:`torch.func.vmap` would batch
    eigenproblems whose listed modes (their count, order and normalisation)
    are chosen from their values: call ``port_modes`` per batch element.

    *Forward over forward.* A forward-mode transform over another
    (``torch.func.jvp`` of ``jvp``, ``jacfwd(jacfwd(f))``,
    ``jacfwd(hessian(f))``) raises :class:`NotImplementedError`: PyTorch
    runs the forward-mode rule of an autograd function with forward-mode AD
    switched off, so the outer transform would miss how the tangents of the
    eigenpairs depend on it, and the derivative would be wrong without
    notice. Every composition with reverse mode gives second and higher
    derivatives: ``create_graph=True``, :func:`torch.func.hessian`
    (``jacfwd`` over ``jacrev``), ``jacrev(jacfwd(f))``,
    ``jacrev(jacrev(f))``, ``jvp`` of ``grad``, and
    :mod:`torch.autograd.forward_ad` over ``backward``. The check counts the
    forward-mode transforms of :mod:`torch.func` that are active when the
    forward-mode rule runs, so it also refuses a nest whose outer transform
    does not reach ``port_modes``; where a PyTorch version does not expose
    that count, every forward-mode derivative through ``port_modes`` raises
    rather than risk a wrong one.

    *Phase reference.* No normalisation computed from the modes at one point
    alone is continuous everywhere: a real eigenvector carried around a
    degeneracy of two modes in a plane of parameters comes back with the
    opposite sign (G. Herzberg and H. C. Longuet-Higgins, Discuss. Faraday
    Soc. 35, 77–82, 1963), so a continuous sign belongs to a path, and
    ``reference=`` follows one. The listed modes are matched to the
    reference's by ``cos²`` of the angle between them in the inner product
    of the port operator ``T``, ``|x_jᴴ T x_k|² / (x_jᴴ T x_j · x_kᴴ T
    x_k)``, in the assignment of largest total (a clear match has at least
    ``1/2``), and take the reference's order, so that modes that cross in
    ``Re β²`` keep their places. A simple mode matched to a simple mode is
    scaled to ``|N_k| = 1``: ``N_k = 1`` for a complex mode, while a real
    mode stays real (``N_k = i`` when propagating, where the branch of
    forward power makes ``Im N_k > 0``, and ``±1`` when evanescent), with
    the sign that makes ``Re ê_jᴴ T ê_k > 0``, ``ê = x / sqrt(N)`` the
    vectors of the S-parameters. The reference is a constant: it chooses
    the order and the signs, its values are read without their graph, and
    no derivative flows into it, while the scaling to ``|N_k| = 1`` is
    differentiated with the modes. Passing each step's modes on as the next
    step's reference, the S-parameters of these modes are continuous along
    the sweep, also through ties and where a lossy norm crosses the negative
    real axis, and differentiable; their moduli and the symmetry of a
    reciprocal structure are those of the default modes (the two differ by
    signs and the order only). The modes of a degenerate cluster, in the
    reference or here, have no identity of their own: they are matched as a
    subspace (``cos²`` of the angle between a mode and the cluster's span,
    and between two clusters the mean ``cos²`` of the principal angles
    between their spans, which depend on the spans only, not on their
    bases), take the places of their counterparts in the listed order and
    keep the default normalisation, ``False`` in
    :attr:`PortModes.aligned`; across such a step only invariants of the
    cluster (its summed power) compare. A simple
    mode of the reference without a clear counterpart (``cos²`` below
    ``1/2``, or a phase that does not follow by a sign: a step too large,
    nearly degenerate modes that mix, a crossing at the truncation boundary)
    warns (:class:`UserWarning`); the listed modes left take the remaining
    places, unaligned. Another number of modes raises :class:`ValueError`.

    *Sweeps.* :meth:`~tensormesh.space.MultiModeWavePort.set_modes` replaces
    the modes of a port for another ``k0`` with the same count; when a
    crossing at the truncation boundary changes the count, choose another
    ``n_modes``.

    Examples
    --------
    .. code-block:: python

        # a WR-90 guide whose lower half (0 < y < b/2) is filled with εr = 4
        eps_r = torch.where(centroids[:, 1] < b / 2, 4.0, 1.0).double()
        modes = port_modes(mesh, "port1", k0, eps=eps_r, n_modes=4)
        modes.beta, modes.kinds                  # the fundamental mode is hybrid: e_z != 0
        port = MultiModeWavePort(vol, "port1", modes)
    """
    _check_mesh(mesh)
    n_modes = _check_int(n_modes, "n_modes", 1)
    degree = _check_int(degree, "degree", 1, 4)
    max_dense = _check_int(max_dense, "max_dense", 1)
    quadrature_order = 2 * degree if quadrature_order is None else _check_int(quadrature_order, "quadrature_order", 1)
    points = mesh.points
    inputs = [value for value in (points, k0, eps, mu) if isinstance(value, torch.Tensor)]
    _bottom(lambda *values: None, *inputs)                     # torch.func.vmap: NotImplementedError, before any check
    k_value, k0_t, k0_eps = _check_k0(k0)
    n_cell = int(mesh.elements().shape[0])
    eps_t, eps_complex = _material(eps, "eps", n_cell)
    mu_t, mu_complex = _material(mu, "mu", n_cell)
    complex_ = eps_complex or mu_complex

    selectors = [facets, pec, natural]
    given = [i for i, selector in enumerate(selectors) if isinstance(selector, torch.Tensor)]

    def static(values: torch.Tensor, *plain: torch.Tensor) -> _Section:
        # what depends on the topology and the values of the points only, on plain tensors (the selectors given as
        # tensors among them): the port's facets, its cross-section (frame, 2-D mesh, spaces, DOF maps, essential
        # conditions) and the check of its trace DOFs
        chosen = list(selectors)
        for i, selector in zip(given, plain):
            chosen[i] = selector
        P = values.to(device=_CPU, dtype=torch.float64)
        with torch.inference_mode(False):
            ids = _select_facets(mesh, chosen[0], "boundary").numpy()
        if ids.size == 0:
            raise ValueError("the port selects no facets")
        ids = np.sort(ids).astype(np.int64)
        section = _Section(mesh, P, ids, degree, quadrature_order, chosen[1], chosen[2])
        if section.free_t.size == 0:
            raise ValueError("no transverse DOF of the port is free: every edge of its cross-section is PEC")
        if section.free_t.size > max_dense:
            raise NotImplementedError(f"the cross-section has {section.free_t.size} free transverse unknowns, more "
                                      f"than max_dense = {max_dense} of the dense eigenproblem: coarsen the port's mesh "
                                      f"or raise max_dense")
        if n_modes > section.free_t.size:
            raise ValueError(f"n_modes = {n_modes} exceeds the {section.free_t.size} free transverse unknowns")
        _trace_check(section, P)
        with torch.inference_mode(False):                  # the tables of both 2-D spaces, cached on them as plain
            section.space_t.evaluator(quadrature_order)    # tensors before the pencil uses them
            section.space_z.evaluator(quadrature_order)
        return section

    section = _bottom(static, points, *(selectors[i] for i in given))
    if reference is not None:
        _check_reference(reference, section, degree)

    # the live 2-D points, in the frame of the live points (differentiable in them), and the materials of the cells
    # behind the facets
    p3 = points[torch.from_numpy(section.verts).to(points.device)].to(device=_CPU, dtype=torch.float64)
    origin, axes, _ = section.frame_of(p3)
    p2 = (p3 - origin) @ axes
    cells = section.cells
    eps2 = eps_t if eps_t.dim() == 0 else eps_t[cells]
    mu2 = mu_t if mu_t.dim() == 0 else mu_t[cells]
    mu_inv2 = 1.0 / mu2
    # lossless: real materials, also when given in a complex dtype (then a cluster of real modes takes a real basis,
    # and a propagating mode needs a real β² > 0: the complex modes of a lossless guide carry no net power)
    lossless = not any(bool((t.detach().imag != 0).any()) for t in (eps2, mu2) if t.is_complex())
    epsmu = (eps2.detach() * mu2.detach()).abs()
    epsmu = float(epsmu.max()) if epsmu.dim() else float(epsmu)
    pencil = _Pencil(section, p2, k0_t, eps2, mu_inv2, complex_)
    Xt, Xz = pencil.reduced()
    k2 = k_value * k_value

    # the listed modes (in NumPy, below the transforms of torch.func), and their eigenpairs as tensors with the
    # derivatives of the simple ones (reverse and forward mode)
    job = _Sink(n_modes=n_modes, k0=k_value, lossless=lossless, epsmu=epsmu, derivative=_differentiated(Xt))
    lam, X = _ListedEigen.apply(Xt, Xz, pencil.Att, pencil.Btt, pencil.Btz, pencil.Bzz, pencil.T, job)
    listed = job.listed
    y_list, real_list, units = listed.y, listed.real, listed.units
    real_input = not Xt.is_complex()
    K = len(y_list)

    cdtype = torch.complex128
    Xz_c = Xz.to(cdtype)
    Y_simple = (Xz_c @ X) / lam[None, :]
    Y = torch.stack([Y_simple[:, k] if y_list[k] is None else torch.from_numpy(y_list[k]) for k in range(K)], 1)
    b2 = -lam
    real = torch.tensor(real_list, dtype=torch.bool)                     # real fields (real materials, real mode)
    scale_b2 = torch.maximum(b2.detach().abs(), torch.tensor(k2, dtype=torch.float64))
    nearly_real = real | (b2.detach().imag.abs() <= REAL_RTOL * scale_b2)
    forward_branch = nearly_real & (b2.detach().real > 0)                # the sign of beta follows the power
    beta = torch.where(forward_branch, torch.sqrt(b2 + 0j), -1j * torch.sqrt(-b2 + 0j))
    Btt_c, Btz_c = pencil.Btt.to(cdtype), pencil.Btz.to(cdtype)
    W = Btt_c @ X + Btz_c @ Y
    R = (1j * beta)[None, :] * W
    N = (X * R).sum(0)
    # the power into the domain, Im x_kᴴ r_k: invariant under the complex scaling of x_k (and under the complex
    # orthogonal mixing inside a Takagi cluster), unlike Im N_k = Im x_kᵀ r_k, which a column scaling rotates
    power = (X.detach().conj() * R.detach()).sum(0).imag
    flip = forward_branch & (power < 0)
    sign = torch.where(flip, -1.0, 1.0).to(cdtype)
    beta, R, N = beta * sign, R * sign[None, :], N * sign

    # the biorthogonality matrix H = sym(Xᵀ R) (§18.1: the port uses it whole), and the checks
    H = (X.T @ R + R.T @ X) / 2
    _check_modes(beta, X, R, H, k_value, epsmu)
    biorthogonality = _off_diagonal(H)

    aligned = torch.zeros(K, dtype=torch.bool)
    if reference is not None:
        # the reference's order, and the simple modes matched to simple ones scaled to |N_k| = 1 with the sign that
        # follows the reference (see the notes): the matching on the values, the scaling in the graph
        order, matched, signs, lost = _bottom(functools.partial(_match, reference.clusters, units), X, N, pencil.T,
                                              reference._X, reference._N)
        if lost:
            warnings.warn(f"port_modes: modes {', '.join(lost)} of the reference have no clear counterpart among the "
                          f"listed modes (cos² of the angle in the inner product of T below {MATCH_MIN}, or a phase "
                          f"that does not follow by a sign): they take the remaining places unaligned "
                          f"(PortModes.aligned), and their S-parameters need not be continuous. The modes changed too "
                          f"much between the reference and here (take a smaller step), nearly degenerate modes mix "
                          f"(compare the summed power of the group), or a mode crossed the truncation boundary (list "
                          f"more modes)", stacklevel=2)
        perm = torch.tensor(order)
        b2, scale_b2, real, beta = b2[perm], scale_b2[perm], real[perm], beta[perm]
        X, Y, R, N, H = X[:, perm], Y[:, perm], R[:, perm], N[perm], H[perm][:, perm]
        position = {k: j for j, k in enumerate(order)}
        units = sorted(tuple(sorted(position[k] for k in unit)) for unit in units)
        aligned = torch.tensor(matched, dtype=torch.bool)
        root = torch.where(real, N.abs().sqrt().to(cdtype), torch.sqrt(N + 0j))
        c = torch.where(aligned, torch.tensor(signs, dtype=cdtype) / root, torch.ones((), dtype=cdtype))
        X, Y, R, N, H = X * c[None, :], Y * c[None, :], R * c[None, :], N * c * c, H * c[:, None] * c[None, :]
    Ez = (1j * beta)[None, :] * Y                                        # the DOFs of e_z = iβ y, [n_z, K]

    # outputs: Rayleigh admittances, propagation, kinds, 2-D fields
    T = pencil.T.to(cdtype)
    TX = T @ X
    rayleigh = (X * TX).sum(0)
    with torch.no_grad():
        hermitian = (X.detach().conj() * TX.detach()).sum(0).real
        undefined = rayleigh.detach().abs() <= RAYLEIGH_RTOL * hermitian
    gamma = torch.where(undefined, torch.full_like(N, complex(math.nan, math.nan)), N / torch.where(
        undefined, torch.ones_like(rayleigh), rayleigh))
    with torch.no_grad():
        # §19.4: Re β² > 0, and for real materials also real (the complex modes of a lossless guide carry no net
        # power); for lossy materials Re β² > 0 alone, a classification only
        b2d = b2.detach()
        propagating = b2d.real > 0
        if lossless:
            propagating = propagating & (b2d.imag.abs() <= REAL_RTOL * scale_b2)
    free_t, free_z = torch.from_numpy(section.free_t), torch.from_numpy(section.free_z)
    et2 = torch.zeros(K, section.space_t.n_dofs, dtype=cdtype).index_copy(1, free_t, X.T)
    ez2 = torch.zeros(K, section.space_z.n_dofs, dtype=cdtype).index_copy(1, free_z, Ez.T)
    kinds = _bottom(functools.partial(_kinds, section, k_value), et2, ez2, beta, eps2, mu_inv2)

    # a copy of the coordinates of the port's vertices, which the ports compare their own points with: the modes hold
    # at these points, also after an in-place change of mesh.points (which `points` is)
    with torch.inference_mode(False), torch.no_grad():
        vertices = points[torch.from_numpy(section.verts).to(points.device)]
    device, dtype = mesh.points.device, mesh.points.dtype
    ctype = _complex_of(dtype)
    clusters = tuple(u for u in units if len(u) > 1)
    return PortModes(
        _k0=k_value, _k0_eps=k0_eps, _requested=n_modes, _degree=degree, _quadrature_order=quadrature_order,
        _section=section, _mesh=mesh, _points=points, _vertices=vertices, _p2=p2, _dtype=dtype, _device=device,
        _beta=beta.to(device=device, dtype=ctype), _beta2=beta, _gamma=gamma.to(device=device, dtype=ctype),
        _propagating=propagating.to(device), _kinds=kinds, _clusters=clusters,
        _N=N.to(device=device, dtype=ctype), _X=X.to(device=device, dtype=ctype), _R=R.to(device=device, dtype=ctype),
        _et=et2, _ez=ez2, _mu_inv2=mu_inv2, _eps2=eps2, _real=real & real_input, _b2_real=b2.detach().real,
        _biorthogonality=biorthogonality, _aligned=aligned.to(device),
        _axes=axes,
    )
