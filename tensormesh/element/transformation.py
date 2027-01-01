import torch
import torch.nn as nn
from types import MappingProxyType
from typing import Mapping, Optional, Tuple, Type, Union
from .types import Tensorx1, Tensorx2, Tensorx3, Tensorx4
from .element import Element, small_inverse
from .element_type import element_type2element, element_type2order


def _version_counter(tensor: torch.Tensor) -> Optional[int]:
    """In-place modification counter of ``tensor`` (None for inference tensors,
    which do not track one)."""
    try:
        return tensor._version
    except RuntimeError:
        return None


#: the probes of torch.func: whether a tensor is wrapped by a transform, whether any transform is active
_WRAPPED = getattr(getattr(torch._C, "_functorch", None), "is_functorch_wrapped_tensor", None)
_ACTIVE = getattr(torch._C, "_are_functorch_transforms_active", None)


def _wrapped(tensor: torch.Tensor) -> bool:
    """Whether ``tensor`` is wrapped by a :mod:`torch.func` transform (on a
    torch without the probe: whether any transform is active)."""
    return _WRAPPED(tensor) if _WRAPPED is not None else (_ACTIVE is not None and _ACTIVE())


def _mark(tensor: torch.Tensor):
    """What tells later whether ``tensor`` still has its values of now: its
    version counter; for an inference tensor, which has none, a copy of the
    values; ``None`` (it never tells) for a tensor wrapped by a
    :mod:`torch.func` transform, whose in-place changes need not move its
    counter (under ``vmap``)."""
    if _wrapped(tensor):
        return None
    version = _version_counter(tensor)
    return tensor.detach().clone() if version is None else version


def _unchanged(tensor: torch.Tensor, mark) -> bool:
    """Whether ``tensor`` has the values it had when ``mark`` was taken from it."""
    if isinstance(mark, int):
        return _version_counter(tensor) == mark
    try:
        return mark is not None and torch.equal(tensor, mark)
    except (RuntimeError, NotImplementedError):   # no comparison on this device (meta)
        return False


class Transformation(nn.Module):
    """Reference-to-physical mapping for one element-type block of a mesh.

    Holds the per-element Jacobian, shape-function values, shape-function
    gradients, quadrature points/weights, and their facet analogues — all the
    geometric ingredients an assembler needs to integrate a weak form.
    Subclass of :class:`torch.nn.Module`, so every cached tensor is a buffer
    and follows the module's ``.to()``/``.cuda()``/``.double()``.

    Geometric quantities (shape gradients, ``JxW``, facet Jacobians, ...) are
    computed on first use and cached. :meth:`update_points` drops them when
    the coordinates change. While the points require grad (and grad mode is
    on) nothing geometric is cached, so every call builds its own autograd
    graph.

    A cached quantity is served only if it is the very tensor computed from
    the points and connectivity held now: the same tensors (held, so compared
    as objects), not changed in place since (by their version counters). An
    inference tensor has none, so each cache hit compares every such input by
    value with a copy of it: build the points and the connectivity outside
    ``torch.inference_mode`` to avoid that cost. Otherwise the geometry is
    computed again on its next use, under the same buffer names (so the keys
    of ``state_dict()`` stay those of earlier versions): after an in-place
    change, after another tensor is put in the place of the points, of the
    connectivity or of a cached buffer (by an assignment or
    :func:`torch.func.functional_call`), and after a load
    (``load_state_dict``, whatever ``strict`` and ``assign``: loaded geometry
    is never served). The parts of one result (the triangular and the
    quadrilateral facets of a prism) are computed before either is kept, and
    served only together. A copy (``copy``, ``deepcopy``, pickling) serves
    what the original would have served at that moment; a cast or a move
    (``.to()``, ``.double()``, ...) converts it. The quadrature and the
    reference shape values are built again for points of another precision
    or device (put in place by a load or a call).

    Against earlier versions, which served whatever the buffers held, this
    changes two working cases. A module cast after its geometry was computed
    and then loaded builds the geometry again in the cast precision: in
    single precision the results are those of a single-precision build, and
    in half precision the build raises (no inverse in low precision); load
    in the precision the geometry was built in, read the geometry once (an
    assembly does), then cast. For points wrapped by a :mod:`torch.func`
    transform (whose in-place changes under ``vmap`` leave the version
    counter as it was) the geometry is computed on every use and geometry
    buffers given with them are not served; so ``vmap`` of
    ``functional_call`` over the stacked state of several modules
    (``torch.func.stack_module_state``) computes the geometry inside
    ``vmap``, where the singularity check of the inverse Jacobian (shape
    gradients, ``JxW``, normals) fails as data-dependent control flow: loop
    over the modules or the points for that geometry. A geometry result
    registered inside a transform, or while the points require grad, can
    keep its graph (and what the graph holds) until it is replaced.

    Examples
    --------
    .. code-block:: python

        import tensormesh as tm

        mesh = tm.Mesh.gen_rectangle(chara_length=0.1)        # triangle mesh
        transform = tm.Transformation(
            mesh.points,
            mesh.cells["triangle"],
            element_type="triangle",
            quadrature_order=2,
        )

        # Geometric quantities at quadrature points
        J   = transform.jacobian      # [n_elem, n_q, dim, dim]
        phi = transform.shape_val     # [n_q, n_basis]
        gphi= transform.shape_grad    # [n_elem, n_q, n_basis, dim]
        jxw = transform.JxW           # [n_elem, n_q]  (|det J| · w)

    Attributes
    ----------
    elements : torch.Tensor
        Element connectivity tensor of shape :math:`[N_e, N_b]` where:
        
        * :math:`N_e` = number of elements
        * :math:`N_b` = number of basis functions per element
        
    points : torch.Tensor 
        Point coordinates tensor of shape :math:`[N_p, D]` where:
        
        * :math:`N_p` = number of points
        * :math:`D` = spatial dimension
        
    element : Type[Element]
        Element type class (e.g. Triangle, Tetrahedron)
        
    basis_order : int
        Order of basis functions
        
    quadrature_order : int
        Order of quadrature rule
    """

    elements:torch.Tensor 
    """Element connectivity tensor of shape :math:`[N_e, N_b]` where:
    
    * :math:`N_e` = number of elements
    * :math:`N_b` = number of basis functions per element
    
    :no-index:
    """

    points:torch.Tensor
    """Point coordinates tensor of shape :math:`[N_p, D]` where:
    
    * :math:`N_p` = number of points
    * :math:`D` = spatial dimension
    
    :no-index:
    """

    element:Type[Element]
    """Element type class (e.g. Triangle, Tetrahedron)
    
    :no-index:
    """

    basis_order:int
    """Order of basis functions
    
    :no-index:
    """

    quadrature_order:int
    """Order of quadrature rule
    
    :no-index:
    """

    # Cached buffers that depend on the node coordinates; the reference
    # quadrature and shape values do not.
    _GEOMETRY_BUFFERS = (
        "_shape_grad", "_jacobian", "_jxw",
        "_facet_shape_grad", "_facet_shape_grad_tri", "_facet_shape_grad_quad",
        "_facet_cell_jacobian", "_facet_cell_jacobian_tri", "_facet_cell_jacobian_quad",
        "_facet_jacobian", "_facet_jacobian_tri", "_facet_jacobian_quad",
        "_nanson_scale", "_nanson_scale_tri", "_nanson_scale_quad",
        "_facet_normal", "_facet_normal_tri", "_facet_normal_quad",
        "_jxf", "_jxf_tri", "_jxf_quad",
    )

    # What the cached geometry is computed from: ``(points, mark, elements, mark)`` (see _label), or None; and the
    # geometry buffers computed from it, name -> tensor, each served while it is the buffer of its name (see
    # _is_cached). Neither is a buffer, so neither is saved; the defaults also serve modules pickled by earlier
    # versions, which compute their geometry again. ``_fresh`` is replaced, never changed in place.
    _computed_from: Optional[tuple] = None
    _fresh: Mapping[str, torch.Tensor] = MappingProxyType({})

    def __init__(self, 
                 points:torch.Tensor,
                 elements:torch.Tensor,
                 element_type:str, 
                 quadrature_order:int=2):
        """
        Initialize transformation.


        Examples
        --------
        .. code-block:: python

            # Single linear triangle
            points   = torch.tensor([[0., 0.], [1., 0.], [0., 1.]])
            elements = torch.tensor([[0, 1, 2]])
            transform = Transformation(points, elements, "triangle", quadrature_order=2)

        Parameters
        ----------
        points : torch.Tensor
            Point coordinates tensor of shape :math:`[N_p, D]`.
        elements : torch.Tensor
            Element connectivity tensor of shape :math:`[N_e, N_b]`.
        element_type : str
            Element type string (e.g. ``"triangle"``, ``"triangle6"``,
            ``"tetra"``, ``"hexahedron27"``). See
            :data:`tensormesh.element_types` for the full list.
        quadrature_order : int, optional
            Order of the quadrature rule, by default 2.
        """
        super().__init__()
        self.register_buffer("elements", elements)
        self.element:Type[Element] = element_type2element(element_type)
        self.basis_order:int = element_type2order[element_type]
        self.quadrature_order= quadrature_order
        
        self.update_points(points)

    def update_points(self, points:torch.Tensor):
        """Replace the cached node coordinates and reset derived buffers.

        Use this after deforming the mesh — e.g. in a moving-mesh or
        topology-optimization loop — when the connectivity does not change
        but the geometry does. The cached geometry (shape gradients, ``JxW``,
        facet quantities) is dropped unless ``points`` is the tensor already
        held and has not been modified in place since, so passing the same
        unchanged coordinates again keeps the cache.

        Examples
        --------
        .. code-block:: python

            new_points = transform.points + displacement
            transform.update_points(new_points)

        Parameters
        ----------
        points : torch.Tensor
            Point coordinates tensor of shape :math:`[N_p, D]` where
            :math:`N_p` is the number of points and :math:`D` the spatial
            dimension.
        """
        version = _version_counter(points)
        unchanged = (version is not None and points is self._buffers.get("points")
                     and version == getattr(self, "_points_version", None))
        self.register_buffer("points", points)
        self.n_points            = points.shape[0] 
        self._points_version     = version
        if not unchanged:
            for name in self._GEOMETRY_BUFFERS:
                self._buffers.pop(name, None)
            self._computed_from, self._fresh = self._label(*self._held()), {}
            # lets holders of geometry tensors (e.g. compiled assembly) notice
            self._geometry_version = getattr(self, "_geometry_version", -1) + 1

    def _is_cached(self, *names:str)->bool:
        """Whether the geometry buffers ``names`` (all the parts of one result)
        may be served from the cache.

        Each must be the very tensor computed from the points and connectivity
        held now, not changed since (see :meth:`_follow`): another tensor in
        its place (put there by ``functional_call``, a load or an assignment)
        is computed again, with the other parts. None is served while the
        points require grad with grad mode on: such a buffer belongs to an
        earlier autograd graph, so it is recomputed (and replaced) on every
        call.
        """
        if not self._fresh:
            return False
        points = self._follow()
        fresh, buffers = self._fresh, self._buffers
        for name in names:
            tensor = fresh.get(name)
            if tensor is None or buffers.get(name) is not tensor:
                return False
        return not (torch.is_grad_enabled() and points.requires_grad)

    def _held(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """The points and the connectivity held now."""
        points, elements = self._buffers.get("points"), self._buffers.get("elements")
        return (self.points if points is None else points,         # a parameter assigned in their place
                self.elements if elements is None else elements)

    @staticmethod
    def _label(points: torch.Tensor, elements: torch.Tensor) -> Optional[tuple]:
        """``(points, mark, elements, mark)`` (see :func:`_mark`); None for tensors
        wrapped by a :mod:`torch.func` transform, which are not held."""
        points_mark, elements_mark = _mark(points), _mark(elements)
        if points_mark is None or elements_mark is None:
            return None
        return points, points_mark, elements, elements_mark

    def _holds(self, points: torch.Tensor, elements: torch.Tensor) -> bool:
        """Whether the cached geometry is computed from ``points`` and ``elements`` as they are now."""
        label = self._computed_from
        return (label is not None and label[0] is points and label[2] is elements
                and _unchanged(points, label[1]) and _unchanged(elements, label[3]))

    def _follow(self) -> torch.Tensor:
        """Forget the cached geometry if the points or the connectivity changed
        since it was computed: other tensors in their place, or the same ones
        changed in place (or loaded, see :meth:`_load_from_state_dict`). The
        buffers stay registered (as their names in ``state_dict()``) until
        computed again. Returns the points held now."""
        points, elements = self._held()
        if not self._holds(points, elements):
            self._computed_from, self._fresh = self._label(points, elements), {}
            self._geometry_version = getattr(self, "_geometry_version", -1) + 1
        return points

    def _geometry_key(self) -> int:
        """A number that changes whenever the geometry may have: for holders of geometry tensors (compiled assembly)."""
        self._follow()
        return self._geometry_version

    def _building(self) -> Optional[tuple]:
        """The label of a result about to be computed: that of the tensors held
        now (see :meth:`_follow`), taken before the computation so that
        :meth:`_publish` can tell whether they changed during it."""
        self._follow()
        return self._computed_from

    def _publish(self, label: Optional[tuple], **results: torch.Tensor) -> None:
        """Register the geometry buffers ``results``, all computed before any of
        them is registered (none is if one of them fails), and cache them if
        ``label``, taken by :meth:`_building` before their computation, still
        holds for the tensors held now. Results wrapped by a :mod:`torch.func`
        transform are registered but not cached."""
        for name, tensor in results.items():
            self.register_buffer(name, tensor)
        if (label is not None and label is self._computed_from and self._holds(*self._held())
                and not any(map(_wrapped, results.values()))):
            self._fresh = {**self._fresh, **results}

    def _served(self) -> Tuple[str, ...]:
        """The geometry buffers a read would serve now (whatever the grad mode):
        computed from the tensors held now, not changed since, and in place."""
        fresh = self._fresh
        if not fresh or not self._holds(*self._held()):
            return ()
        buffers = self._buffers
        return tuple(name for name, tensor in fresh.items() if buffers.get(name) is tensor)

    def _table(self, name: str) -> Optional[torch.Tensor]:
        """The reference table ``name`` (quadrature, shape values) if it is
        built for the dtype and the device of the points held now; None if it
        is missing or built for others (after points of another precision or
        device were put in place by a load, an assignment or a call), so that
        it is built again."""
        table = self._buffers.get(name)
        if table is None:
            return None
        points = self._held()[0]
        return table if table.dtype == points.dtype and table.device == points.device else None

    def _load_from_state_dict(self, *args, **kwargs):
        # A load copies into the tensors held, or puts others in their place (``assign``; in swap mode the tensor
        # stays and its version counter can repeat): nothing loaded or kept is served, the geometry is computed
        # again on its next use, from the loaded points. Forgotten before the load and after it whatever the load
        # raises (what a hook or a subclass reads during the load is of a state half loaded). An override, not a
        # hook: nothing is added to the module state or its pickles.
        self._computed_from, self._fresh = None, {}
        try:
            super()._load_from_state_dict(*args, **kwargs)
        finally:
            self._computed_from, self._fresh = None, {}

    def __getstate__(self):
        # A copy (copy, deepcopy, pickling) holds copies of the tensors, whose version counters are their own: the
        # label is not copied, but the names of the geometry buffers that this module would serve now (see _served),
        # and the copy labels its own tensors on arrival (see __setstate__) and serves those buffers. What this
        # module would compute again (changed points, a buffer of another tensor in place), the copy computes
        # again too; so does a module pickled by an earlier version, which records nothing. A plain attribute of
        # the state, not a buffer: state_dict() is unchanged. A shallow copy gets a buffer dict of its own, so
        # that what it computes does not reach the original.
        state = super().__getstate__() if "__getstate__" in vars(nn.Module) else self.__dict__.copy()  # torch 2.0
        state["_buffers"] = type(state["_buffers"])(state["_buffers"])
        state.pop("_computed_from", None)
        state.pop("_fresh", None)
        served = self._served()
        if served:
            state["_served_geometry"] = served
        return state

    def __setstate__(self, state):
        state = dict(state)
        served = state.pop("_served_geometry", ())
        super().__setstate__(state)
        label = self._label(*self._held()) if served else None
        if label is not None:
            buffers = self._buffers
            self._computed_from = label
            self._fresh = {name: buffers[name] for name in served if buffers.get(name) is not None}
        # holders of geometry tensors (compiled assembly) build again, for the tensors of the copy
        self._geometry_version = getattr(self, "_geometry_version", -1) + 1

    def _volume_geometry(self)->Tuple[torch.Tensor, torch.Tensor]:
        """Shape gradients and ``JxW`` at the volume quadrature points.

        Both come from one evaluation of the cell Jacobians and are cached
        together. The Jacobians themselves are not kept: assembly does not
        need them, and :attr:`jacobian` rebuilds them without an inverse.
        """
        if not self._is_cached("_shape_grad", "_jxw"):
            label = self._building()
            w, q = self.quadrature
            shape_grad, jacobian = self.element.eval_shape_grad(
                self.element_coords, q, self.basis_order, self.quadrature_order)
            jxw = torch.einsum('q,eq->eq', w, torch.linalg.det(jacobian).abs())
            self._publish(label, _shape_grad=shape_grad, _jxw=jxw)
            return shape_grad, jxw
        return self._shape_grad, self._jxw # type:ignore


    @property
    def dim(self)->int:
        """Get the spatial dimension of the mesh.

        Returns
        -------
        int
            The spatial dimension :math:`D` (1, 2, or 3)
        """
        return self.points.shape[-1] # type:ignore

    @property 
    def device(self)->torch.device:
        """Get the device of the mesh tensors.

        Returns
        -------
        torch.device
            The device (CPU/GPU) where the mesh tensors are stored
        """
        return self.points.device
    
    @property
    def dtype(self)->torch.dtype:
        """Get the data type of the mesh tensors.

        Returns
        -------
        torch.dtype
            The data type (e.g. torch.float32) of the mesh tensors
        """
        return self.points.dtype

    def _apply(self, fn, recurse: bool = True):
        # Keep geometry buffers (points / jacobians / quadrature) real even
        # when the enclosing assembler is cast to a complex dtype. The
        # bilinear form's complex content enters through ``point_data`` /
        # ``element_data`` coefficients (multiplied in the assembler's
        # ``forward``), not through the mesh geometry itself — see
        # ROADMAP item 2.
        def _real_only(t):
            out = fn(t)
            if out.is_complex():
                real_dtype = (
                    torch.float32 if out.dtype == torch.complex64 else torch.float64
                )
                out = out.real.to(real_dtype)
            return out
        # The geometry served now is converted with the points and served for the converted tensors (the label
        # names the tensors before the cast); any other is computed again.
        points, elements = self._held()
        served = self._served()
        module = super()._apply(_real_only, recurse=recurse)
        if served:
            now = self._held()
            label = (self._computed_from if now[0] is points and now[1] is elements else self._label(*now))
            buffers = self._buffers
            self._computed_from = label
            self._fresh = ({name: buffers[name] for name in served if buffers.get(name) is not None}
                           if label is not None else {})
        return module
    
    @property
    def element_coords(self)->torch.Tensor:
        """Get the physical coordinates of element nodes.

        Examples
        --------
        .. code-block:: python

            transform = Transformation(points, elements, "triangle")
            coords = transform.element_coords
            # coords[e]    -> [n_basis, dim] coordinates of all nodes in element e
            # coords[e, b] -> [dim] coordinate of basis node b in element e

        Returns
        -------
        torch.Tensor
            Element node coordinates tensor of shape :math:`[N_e, N_b, D]` where:
            
            * :math:`N_e` = number of elements
            * :math:`N_b` = number of basis functions per element  
            * :math:`D` = spatial dimension
        """
        return self.points[self.elements] # type:ignore [n_element, n_basis, dim]
    
    @property
    def n_elements(self)->int:
        """Get the number of elements in the mesh.

        Returns
        -------
        int
            Number of elements :math:`N_e`
        """
        return self.elements.shape[0]

    @property
    def basis(self)->Tensorx1:
        """Get the basis function nodes in reference coordinates.

        Examples
        --------
        .. code-block:: python

            transform = Transformation(points, elements, "triangle", basis_order=2)
            basis = transform.basis  # Get quadratic basis nodes
            # For triangles: 6 nodes (3 vertices + 3 edge midpoints)

        Returns
        -------
        torch.Tensor
            Basis node coordinates tensor of shape :math:`[N_b, D]` where:
            
            * :math:`N_b` = number of basis functions
            * :math:`D` = spatial dimension
        """
        return self.element.get_basis(self.basis_order).type(self.dtype).to(self.device) # [n_basis, dim]
    
    @property
    def n_basis(self)->int:
        """Get the number of basis functions per element.

        Returns
        -------
        int
            Number of basis functions :math:`N_b`
        """
        return self.basis.shape[0]

    @property 
    def quadrature(self)->Tensorx2:
        """Get quadrature weights and points.

        Examples
        --------
        .. code-block:: python

            transform = Transformation(points, elements, "triangle", quadrature_order=2)
            weights, points = transform.quadrature
            # weights: quadrature weights for numerical integration
            # points: quadrature point coordinates in reference element

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor]
            - Quadrature weights tensor of shape :math:`[N_q]`
            - Quadrature points tensor of shape :math:`[N_q, D]`
            
            where:
            
            * :math:`N_q` = number of quadrature points
            * :math:`D` = spatial dimension
        """
        w, q = self._table("_quadrature_w"), self._table("_quadrature_q")
        if w is None or q is None:
            w, q =  self.element.get_quadrature(self.quadrature_order, self.dtype, self.device) # [n_quadrature], [n_quadrature, dim]
            self.register_buffer("_quadrature_w", w)
            self.register_buffer("_quadrature_q", q)
        return w, q # type: ignore [n_quadrature], [n_quadrature, dim]
    
    @property
    def n_quadrature(self)->int:
        """Get the number of quadrature points per element.

        Returns
        -------
        int
            Number of quadrature points :math:`N_q`
        """
        return self.quadrature[0].shape[0]

    @property 
    def shape_val(self)->Tensorx1:
        r"""Get shape function values at quadrature points.

        The shape functions :math:`N_i(\boldsymbol{\xi})` are evaluated at the quadrature points
        in the reference element.

        Examples
        --------
        .. code-block:: python

            transform = Transformation(points, elements, "triangle")
            N = transform.shape_val
            # N[i,j] is value of jth shape function at ith quadrature point

        Returns
        -------
        torch.Tensor
            Shape function values tensor of shape :math:`[N_q, N_b]` where:
            
            * :math:`N_q` = number of quadrature points
            * :math:`N_b` = number of basis functions
        """
        shape_val = self._table("_shape_val")
        if shape_val is None:
            _, p      = self.quadrature
            shape_val = self.element.eval_shape_val(p, self.basis_order, self.quadrature_order)
            self.register_buffer("_shape_val", shape_val)
        return shape_val  # type:ignore [n_quadrature, n_basis]

    @property 
    def shape_grad(self)->Tensorx1:
        r"""Get shape function gradients at quadrature points.

        The shape function gradients :math:`\nabla N_i(\mathbf{x})` are evaluated at the quadrature points
        in physical coordinates.

        Examples
        --------
        .. code-block:: python

            transform = Transformation(points, elements, "triangle")
            dN = transform.shape_grad
            # dN[e,q,i,d] is derivative of ith shape function w.r.t.
            # dth coordinate at qth quadrature point in eth element

        Returns
        -------
        torch.Tensor
            Shape function gradients tensor of shape :math:`[N_e, N_q, N_b, D]` where:
            
            * :math:`N_e` = number of elements
            * :math:`N_q` = number of quadrature points
            * :math:`N_b` = number of basis functions
            * :math:`D` = spatial dimension
        """
        return self._volume_geometry()[0]
    
    @property
    def jacobian(self)->Tensorx1:
        r"""Get Jacobian matrices at basis points,

        The Jacobian matrix :math:`\mathbf{J} = \frac{\partial\mathbf{x}}{\partial\boldsymbol{\xi}}`
        maps derivatives from reference to physical coordinates.

        The Jacobian matrix maps derivatives between reference and physical coordinates:

        .. math::
            \frac{\partial}{\partial x_i} = \sum_{j=1}^D J^{-1}_{ij} \frac{\partial}{\partial \xi_j}

        where :math:`J_{ij} = \frac{\partial x_i}{\partial \xi_j}` and :math:`D` is the spatial dimension.

        Examples
        --------
        .. code-block:: python

            transform = Transformation(points, elements, "triangle")
            J = transform.jacobian
            # J[e,q,:,:] is Jacobian matrix at qth quadrature point
            # in eth element

        Returns
        -------
        torch.Tensor
            Jacobian matrices tensor of shape :math:`[N_e, N_q, D, D]` where:
            
            * :math:`N_e` = number of elements
            * :math:`N_q` = number of quadrature points 
            * :math:`D` = spatial dimension
        """
        if not self._is_cached("_jacobian"):
            label = self._building()
            _, q = self.quadrature
            jacobian = self.element.eval_cell_jacobian(q, self.element_coords, self.basis_order)
            self._publish(label, _jacobian=jacobian)
            return jacobian
        return self._jacobian # type:ignore [n_element, n_quadrature, dim, dim]
    
    @property 
    def facets(self)->Union[Tensorx1,Tensorx2]:
        """Get element facet connectivity.

        For elements with uniform facets (e.g. all triangles or all quads), returns a single tensor.
        For elements with mixed facets (e.g. prism or pyramid), returns separate tensors for triangular 
        and quadrilateral facets.

        Examples
        --------
        .. code-block:: python

            # For a tetrahedral mesh (uniform triangular facets)
            transform = Transformation(points, elements, "tetra")
            facets = transform.facets  # Single tensor of triangular facets
            
            # For a prism mesh (mixed tri/quad facets)
            transform = Transformation(points, elements, "wedge") 
            tri_facets, quad_facets = transform.facets  # Separate tensors

        Returns
        -------
        If element has uniform facets:
            torch.Tensor
                Facet connectivity tensor of shape :math:`[N_f, N_b]` where:

                * :math:`N_f` = number of facets
                * :math:`N_b` = number of basis functions per facet

        If element has mixed facets:
            Tuple[torch.Tensor, torch.Tensor]
                * Triangular facet tensor of shape :math:`[N_{tf}, N_{tb}]`
                * Quadrilateral facet tensor of shape :math:`[N_{qf}, N_{qb}]`
                
                where:

                * :math:`N_{tf}` = number of triangular facets
                * :math:`N_{tb}` = number of basis functions per triangular facet
                * :math:`N_{qf}` = number of quadrilateral facets  
                * :math:`N_{qb}` = number of basis functions per quadrilateral facet
        """
        if self.element.is_mix_facet:
            tri_facets, quad_facets = self.element.element_to_facet(self.elements, self.basis_order) # type: ignore
            return (tri_facets, quad_facets)
        else:
            facets = self.element.element_to_facet(self.elements, self.basis_order) # type: ignore
            assert isinstance(facets, torch.Tensor)
            return facets

    @property
    def facet_quadrature(self)->Union[Tensorx2,Tensorx4]:
        """Get quadrature weights and points for element facets.

        Provides quadrature rules for numerical integration over element facets.
        For mixed facet elements, returns separate quadrature rules for triangular
        and quadrilateral facets.

        Examples
        --------
        .. code-block:: python

            # For tetrahedral mesh (triangular facets)
            transform = Transformation(points, elements, "tetra")
            weights, points = transform.facet_quadrature
            
            # For prism mesh (mixed facets)
            transform = Transformation(points, elements, "wedge")
            tri_w, tri_p, quad_w, quad_p = transform.facet_quadrature

        Returns
        -------
        If element has uniform facets:
            Tuple[torch.Tensor, torch.Tensor]
                * Weights tensor of shape :math:`[N_f, N_q]`
                * Points tensor of shape :math:`[N_f, N_q, D]`
                
                where:

                * :math:`N_f` = number of facets
                * :math:`N_q` = number of quadrature points per facet
                * :math:`D` = spatial dimension

        If element has mixed facets:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
                * Triangular facet weights of shape :math:`[N_{tf}, N_{tq}]`
                * Triangular facet points of shape :math:`[N_{tf}, N_{tq}, D]`
                * Quadrilateral facet weights of shape :math:`[N_{qf}, N_{qq}]`
                * Quadrilateral facet points of shape :math:`[N_{qf}, N_{qq}, D]`
                
                where:

                * :math:`N_{tf}` = number of triangular facets
                * :math:`N_{tq}` = quadrature points per triangular facet
                * :math:`N_{qf}` = number of quadrilateral facets
                * :math:`N_{qq}` = quadrature points per quadrilateral facet
                * :math:`D` = spatial dimension
        """
        if self.element.is_mix_facet:
            tri_m, tri_q, quad_m, quad_q = self.element.get_facet_quadrature(
                self.quadrature_order, transform=True, dtype=self.dtype, device=self.device) # type:ignore
            tri_m = tri_m.type(self.dtype).to(self.device)
            tri_q = tri_q.type(self.dtype).to(self.device)
            quad_m= quad_m.type(self.dtype).to(self.device)
            quad_q= quad_q.type(self.dtype).to(self.device)
            return (tri_m, tri_q, quad_m, quad_q)
        else:
            m, q = self.element.get_facet_quadrature(
                self.quadrature_order, transform=True, dtype=self.dtype, device=self.device) # type:ignore [n_facet, n_quadrature_per_facet], [n_facet, n_quadrature_per_facet, dim]
            m = m.type(self.dtype).to(self.device)
            q = q.type(self.dtype).to(self.device)
            return m, q
        
    @property 
    def facet_shape_val(self)->Union[Tensorx1,Tensorx2]:
        r"""Get shape function values at facet quadrature points.

        Evaluates the element shape functions at the quadrature points on each facet.
        For mixed facet elements, returns separate evaluations for triangular and
        quadrilateral facets.

        The shape functions :math:`\phi_i(\mathbf{x})` are evaluated at quadrature points on each facet:

        .. math::

            \phi_i(\mathbf{x}_q^f) = \phi_i(\mathbf{F}^f(\mathbf{r}_q))

        where:

        * :math:`\mathbf{x}_q^f` = physical coordinates of quadrature point :math:`q` on facet :math:`f`
        * :math:`\mathbf{F}^f` = mapping from reference to physical facet
        * :math:`\mathbf{r}_q` = reference coordinates of quadrature point :math:`q`

        Examples
        --------
        .. code-block:: python

            # For tetrahedral mesh (triangular facets)
            transform = Transformation(points, elements, "tetra")
            shape_vals = transform.facet_shape_val
            
            # For prism mesh (mixed facets)
            transform = Transformation(points, elements, "wedge")
            tri_vals, quad_vals = transform.facet_shape_val

        Returns
        -------
        If element has uniform facets:
            torch.Tensor
                Shape function values tensor of shape :math:`[N_f, N_q, N_b]` where:

                * :math:`N_f` = number of facets
                * :math:`N_q` = number of quadrature points per facet
                * :math:`N_b` = number of basis functions

        If element has mixed facets:
            Tuple[torch.Tensor, torch.Tensor]
                * Triangular facet values of shape :math:`[N_{tf}, N_{tq}, N_b]`
                * Quadrilateral facet values of shape :math:`[N_{qf}, N_{qq}, N_b]`
                
                where:

                * :math:`N_{tf}` = number of triangular facets
                * :math:`N_{tq}` = quadrature points per triangular facet
                * :math:`N_{qf}` = number of quadrilateral facets
                * :math:`N_{qq}` = quadrature points per quadrilateral facet
                * :math:`N_b` = number of basis functions
        """

        if self.element.is_mix_facet:
            tri_shape_val, quad_shape_val = self._table("_facet_shape_val_tri"), self._table("_facet_shape_val_quad")
            if tri_shape_val is None or quad_shape_val is None:
                tri_m, tri_p, quad_m, quad_p = self.facet_quadrature # type:ignore
                n_tri_facet, n_quadrature_per_tri_facet, _   = tri_p.shape
                n_quad_facet, n_quadrature_per_quad_facet, _ = quad_p.shape
                tri_shape_val = self.element.eval_shape_val(tri_p.reshape(-1, self.element.dim), self.basis_order, self.quadrature_order)
                quad_shape_val= self.element.eval_shape_val(quad_p.reshape(-1, self.element.dim), self.basis_order, self.quadrature_order)
                tri_shape_val = tri_shape_val.reshape(n_tri_facet, n_quadrature_per_tri_facet, self.n_basis)
                quad_shape_val= quad_shape_val.reshape(n_quad_facet, n_quadrature_per_quad_facet, self.n_basis)

                self.register_buffer("_facet_shape_val_tri", tri_shape_val)
                self.register_buffer("_facet_shape_val_quad", quad_shape_val)

            return tri_shape_val, quad_shape_val # type:ignore [n_tri_facet, n_quadrature_per_tri_facet, n_basis], [n_quad_facet, n_quadrature_per_quad_facet, n_basis]

        else:
            shape_val = self._table("_facet_shape_val")
            if shape_val is None:
                _, p = self.facet_quadrature # type:ignore [n_facet, n_quadrature_per_facet], [n_facet, n_quadrature_per_facet, dim]
                n_facet, n_quadrature_per_facet, dim = p.shape
                p = p.reshape(-1, dim)
                shape_val = self.element.eval_shape_val(p, self.basis_order, self.quadrature_order)
                shape_val = shape_val.reshape(n_facet, n_quadrature_per_facet, self.n_basis)
                self.register_buffer("_facet_shape_val", shape_val)

            return shape_val # type:ignore [n_facet, n_quadrature_per_facet, n_basis]
              
    @property 
    def facet_shape_grad(self)->Union[Tensorx1, Tensorx2]:
        r"""Get shape function gradients at facet quadrature points.

        Evaluates the gradients of element shape functions at quadrature points on each facet.
        For mixed facet elements, returns separate gradient evaluations for triangular and
        quadrilateral facets.

        The shape function gradients :math:`\nabla\phi_i` are evaluated at quadrature points on each facet.
        For a facet :math:`f`, the gradients are computed as:

        .. math::
            \nabla\phi_i(\mathbf{x}_q^f) = \mathbf{J}^{-T}(\mathbf{x}_q^f) \nabla\hat{\phi}_i(\boldsymbol{\xi}_q^f)

        where:

        * :math:`\mathbf{x}_q^f` is the physical coordinate of quadrature point :math:`q` on facet :math:`f`
        * :math:`\boldsymbol{\xi}_q^f` is the reference coordinate of the quadrature point
        * :math:`\mathbf{J}` is the Jacobian matrix
        * :math:`\hat{\phi}_i` is the reference element shape function

        Examples
        --------
        .. code-block:: python

            # For tetrahedral mesh (triangular facets)
            transform = Transformation(points, elements, "tetra")
            grads = transform.facet_shape_grad
            
            # For prism mesh (mixed facets)
            transform = Transformation(points, elements, "wedge")
            tri_grads, quad_grads = transform.facet_shape_grad

        Returns
        -------
        If element has uniform facets:
            torch.Tensor
                Shape function gradients tensor of shape :math:`[N_f, N_q, N_b, D]` where:

                * :math:`N_f` = number of facets
                * :math:`N_q` = number of quadrature points per facet
                * :math:`N_b` = number of basis functions
                * :math:`D` = spatial dimension

        If element has mixed facets:
            Tuple[torch.Tensor, torch.Tensor]
                * Triangular facet gradients of shape :math:`[N_{tf}, N_{tq}, N_b, D]`
                * Quadrilateral facet gradients of shape :math:`[N_{qf}, N_{qq}, N_b, D]`
                
                where:

                * :math:`N_{tf}` = number of triangular facets
                * :math:`N_{tq}` = quadrature points per triangular facet
                * :math:`N_{qf}` = number of quadrilateral facets
                * :math:`N_{qq}` = quadrature points per quadrilateral facet
                * :math:`N_b` = number of basis functions
                * :math:`D` = spatial dimension
        """
        if self.element.is_mix_facet:

            if not self._is_cached("_facet_shape_grad_tri", "_facet_shape_grad_quad"):
                label = self._building()
                tri_m, tri_q, quad_m, quad_q = self.facet_quadrature # type:ignore
                n_tri_facet, n_quadrature_per_tri_facet, _   = tri_q.shape
                n_quad_facet, n_quadrature_per_quad_facet, _ = quad_q.shape

                tri_q = tri_q.reshape(-1, self.element.dim)
                quad_q= quad_q.reshape(-1, self.element.dim)
                tri_shape_grad, tri_cell_jacobian = self.element.eval_shape_grad(
                    self.element_coords, tri_q, self.basis_order
                ) # [n_element, n_quadrature, n_basis, n_dim], [n_element, n_quadrature, dim, dim]
                quad_shape_grad, quad_cell_jacobian = self.element.eval_shape_grad(
                    self.element_coords, quad_q, self.basis_order
                )
                tri_shape_grad    = tri_shape_grad.reshape(
                    self.n_elements, n_tri_facet, n_quadrature_per_tri_facet, self.n_basis, self.element.dim)
                quad_shape_grad   = quad_shape_grad.reshape(
                    self.n_elements, n_quad_facet, n_quadrature_per_quad_facet, self.n_basis, self.element.dim)


                self._publish(label, _facet_shape_grad_tri=tri_shape_grad, _facet_shape_grad_quad=quad_shape_grad,
                              _facet_cell_jacobian_tri=tri_cell_jacobian,
                              _facet_cell_jacobian_quad=quad_cell_jacobian)
                return tri_shape_grad, quad_shape_grad

            return self._facet_shape_grad_tri, self._facet_shape_grad_quad # type:ignore [n_tri_facet, n_quadrature_per_tri_facet, n_basis, dim], [n_quad_facet, n_quadrature_per_quad_facet, n_basis, dim]

        else:

            if not self._is_cached("_facet_shape_grad"):
                label = self._building()
                w, q = self.facet_quadrature # type:ignore [n_facet, n_quadrature_per_facet], [n_facet, n_quadrature_per_facet, dim]
                n_facet, n_quadrature_per_facet, _ = q.shape
                
                q    = q.reshape(-1, self.element.dim)
                shape_grad, cell_jacobian = self.element.eval_shape_grad(
                    self.element_coords, q, self.basis_order
                ) # [n_element, n_quadrature, n_basis, n_dim], [n_element, n_quadrature, dim, dim]
                
                shape_grad    = shape_grad.reshape(
                    self.n_elements, n_facet, n_quadrature_per_facet, self.n_basis, self.element.dim)
                
                self._publish(label, _facet_shape_grad=shape_grad, _facet_cell_jacobian=cell_jacobian)
                return shape_grad

            return self._facet_shape_grad # type:ignore

    @property
    def facet_jacobian(self)->Union[Tensorx1,Tensorx2]:
        r"""Get Jacobian matrices at facet quadrature points.

        The facet Jacobian matrix maps derivatives from reference facet coordinates to physical coordinates.
        For mixed facet elements, returns separate Jacobians for triangular and quadrilateral facets.

        The Jacobian matrix :math:`\mathbf{J}_f = \frac{\partial\mathbf{x}}{\partial\boldsymbol{\xi}_f}`
        where :math:`\mathbf{x}` are physical coordinates and :math:`\boldsymbol{\xi}_f` are reference facet coordinates.

        Examples
        --------
        .. code-block:: python

            # For tetrahedral mesh (triangular facets)
            transform = Transformation(points, elements, "tetra")
            J = transform.facet_jacobian
            # J[e,f,q] is Jacobian at qth quadrature point
            # on fth facet of eth element
            
            # For prism mesh (mixed facets)
            transform = Transformation(points, elements, "wedge")
            J_tri, J_quad = transform.facet_jacobian

        Returns
        -------
        If element has uniform facets:
            torch.Tensor
                Facet Jacobian tensor of shape :math:`[N_e, N_f, N_q, D-1, D]` where:

                * :math:`N_e` = number of elements
                * :math:`N_f` = number of facets per element
                * :math:`N_q` = number of quadrature points per facet
                * :math:`D` = spatial dimension

        If element has mixed facets:
            Tuple[torch.Tensor, torch.Tensor]
                * Triangular facet Jacobians of shape :math:`[N_e, N_{tf}, N_{tq}, D-1, D]`
                * Quadrilateral facet Jacobians of shape :math:`[N_e, N_{qf}, N_{qq}, D-1, D]`
                
                where:

                * :math:`N_e` = number of elements
                * :math:`N_{tf}` = number of triangular facets per element
                * :math:`N_{tq}` = quadrature points per triangular facet
                * :math:`N_{qf}` = number of quadrilateral facets per element
                * :math:`N_{qq}` = quadrature points per quadrilateral facet
                * :math:`D` = spatial dimension
        """

        if self.element.is_mix_facet:

            if not self._is_cached("_facet_jacobian_tri", "_facet_jacobian_quad"):
                label = self._building()
                tri_facet_jacobian, quad_facet_jacobian = self.element.eval_facet_jacobian(
                    self.element_coords, self.basis_order, self.quadrature_order)

                self._publish(label, _facet_jacobian_tri=tri_facet_jacobian, _facet_jacobian_quad=quad_facet_jacobian)
                return tri_facet_jacobian, quad_facet_jacobian

            return self._facet_jacobian_tri, self._facet_jacobian_quad # type:ignore [n_element, n_tri_facet, n_quadrature_per_tri_facet, dim-1, dim], [n_element, n_quad_facet, n_quadrature_per_quad_facet, dim-1, dim]


        else:

            if not self._is_cached("_facet_jacobian"):
                label = self._building()
                facet_jacobian = self.element.eval_facet_jacobian(
                    self.element_coords, self.basis_order, self.quadrature_order)

                assert isinstance(facet_jacobian, torch.Tensor)
                self._publish(label, _facet_jacobian=facet_jacobian)
                return facet_jacobian

            return self._facet_jacobian # type:ignore [n_element, n_facet, n_quadrature_per_facet, dim-1, dim]
    @property 
    def nanson_scale(self)->Union[Tensorx1,Tensorx2]:
        r"""Get Nanson scale factors for element facets.

        The Nanson scale factor :math:`\mathbf{n}` is used to transform area elements from reference to physical space:

        .. math::

            \mathbf{n} = \det(\mathbf{J}) \mathbf{J}^{-T} \mathbf{N} w

        where:

        * :math:`\mathbf{J}` is the facet-to-cell Jacobian matrix
        * :math:`\mathbf{N}` is the outward unit normal in reference space
        * :math:`w` is the quadrature weight

        Examples
        --------
        .. code-block:: python

            # For elements with uniform facets (e.g. tetrahedra)
            transform = Transformation(points, elements, "tetra")
            n = transform.nanson_scale  # Single tensor for all facets
            
            # For elements with mixed facets (e.g. prisms)
            transform = Transformation(points, elements, "wedge")
            n_tri, n_quad = transform.nanson_scale  # Separate tensors for tri/quad facets

        Returns
        -------
        If element has uniform facets:
            torch.Tensor
                Nanson scale tensor of shape :math:`[N_e, N_f, N_q]` where:

                * :math:`N_e` = number of elements
                * :math:`N_f` = number of facets per element
                * :math:`N_q` = number of quadrature points per facet

        If element has mixed facets:
            Tuple[torch.Tensor, torch.Tensor]
                * Triangular facet scales of shape :math:`[N_e, N_{tf}, N_{tq}]`
                * Quadrilateral facet scales of shape :math:`[N_e, N_{qf}, N_{qq}]`

                where:

                * :math:`N_e` = number of elements
                * :math:`N_{tf}` = number of triangular facets per element
                * :math:`N_{tq}` = quadrature points per triangular facet
                * :math:`N_{qf}` = number of quadrilateral facets per element
                * :math:`N_{qq}` = quadrature points per quadrilateral facet

        References
        ----------
        Wikiversity, *Continuum mechanics — Volume change and area change*:
        https://en.wikiversity.org/wiki/Continuum_mechanics/Volume_change_and_area_change
        """
      
       
        if self.element.is_mix_facet:
            if not self._is_cached("_nanson_scale_tri", "_nanson_scale_quad"):
                label = self._building()
                tri_w, tri_q, quad_w, quad_q = self.facet_quadrature # type:ignore

                # compute the facet cell jacobian
                tri_j, quad_j = self.element.eval_facet_cell_jacobian(
                    self.element_coords, 
                    self.basis_order, 
                    self.quadrature_order)
            
                tri_inv_j = small_inverse(tri_j) # [n_element, n_tri_facet, n_quadrature_per_tri_facet, dim, dim]
                quad_inv_j= small_inverse(quad_j)# [n_element, n_quad_facet, n_quadrature_per_quad_facet, dim, dim]
                # compute the nanson scale
                normals = self.element.get_outwards_facet_normal() # [n_facet_per_element, dim]
                tri_normals = normals[self.element.get_tri_mask()] # [n_tri_facet, dim]
                quad_normals= normals[self.element.get_quad_mask()]# [n_quad_facet, dim]

                det_tri_j = torch.linalg.det(tri_j) # [n_element, n_tri_facet, n_quadrature_per_tri_facet]
                det_quad_j= torch.linalg.det(quad_j)# [n_element, n_quad_facet, n_quadrature_per_quad_facet]

                tri_nanson  = torch.linalg.norm(
                    torch.einsum('fi,efqji->efqj', tri_normals, tri_inv_j)  # [n_element, n_tri_facet, n_quadrature_per_tri_facet, dim]
                ) # [n_element, n_tri_facet, n_quadrature_per_tri_facet]
                quad_nanson = torch.linalg.norm(
                    torch.einsum('fi,efqji->efqj', quad_normals, quad_inv_j) # [n_element, n_quad_facet, n_quadrature_per_quad_facet, dim]
                ) # [n_element, n_quad_facet, n_quadrature_per_quad_facet]

                # TODO: check if the absoulte value should be added to the determinant
                tri_nanson = torch.einsum("efq,efq,fq->efq",tri_nanson , det_tri_j , tri_w)
                quad_nanson= torch.einsum("efq,efq,fq->efq",quad_nanson, det_quad_j, quad_w)

                self._publish(label, _nanson_scale_tri=tri_nanson, _nanson_scale_quad=quad_nanson)
                return tri_nanson, quad_nanson

            return self._nanson_scale_tri, self._nanson_scale_quad # type:ignore [n_element, n_tri_facet, n_quadrature_per_tri_facet], [n_element, n_quad_facet, n_quadrature_per_quad_facet]

        else: # single facet shape

            if not self._is_cached("_nanson_scale"):
                label = self._building()
                j = self.element.eval_facet_cell_jacobian(
                        self.element_coords, 
                        self.basis_order, 
                        self.quadrature_order)
                
                inv_j = small_inverse(j) # [n_element, n_facet, n_quadrature_per_facet, dim, dim]
                det_j = torch.linalg.det(j) # [n_element, n_facet, n_quadrature_per_facet]

                normals = self.element.get_outwards_facet_normal() # [n_facet, dim]

                nanson_scale = torch.linalg.norm(
                    torch.einsum('fi,efqji->efqj', normals, inv_j) # [n_element, n_facet, n_quadrature_per_facet, dim]
                ) # [n_element, n_facet, n_quadrature_per_facet]

                nanson_scale = torch.einsum("efq,efq,fq->efq", nanson_scale, det_j, self.facet_quadrature[0]) # [n_element, n_facet, n_quadrature_per_facet]

                self._publish(label, _nanson_scale=nanson_scale)
                return nanson_scale

            return self._nanson_scale # type:ignore [n_element, n_facet, n_quadrature_per_facet]

    @property
    def facet_normal(self)->Union[Tensorx1,Tensorx2]:
        r"""Get outward unit normals at facet quadrature points.

        The reference outward normal :math:`\hat{\mathbf{N}}` of a facet is
        mapped to physical space as a covector and normalised:

        .. math::

            \mathbf{n} = \frac{\mathbf{J}^{-T}\hat{\mathbf{N}}}{\lVert\mathbf{J}^{-T}\hat{\mathbf{N}}\rVert}

        where :math:`\mathbf{J} = \partial\mathbf{x}/\partial\boldsymbol{\xi}`
        is the cell Jacobian at the facet quadrature point. The result points
        out of the cell whatever the orientation of the cell, and follows
        curved (higher-order) facets point by point.

        Examples
        --------
        .. code-block:: python

            transform = Transformation(points, elements, "tetra")
            n = transform.facet_normal  # [n_element, 4, n_quadrature_per_facet, 3]

        Returns
        -------
        If element has uniform facets:
            torch.Tensor
                Normal tensor of shape :math:`[N_e, N_f, N_q, D]` where:

                * :math:`N_e` = number of elements
                * :math:`N_f` = number of facets per element
                * :math:`N_q` = number of quadrature points per facet
                * :math:`D` = spatial dimension

        If element has mixed facets:
            Tuple[torch.Tensor, torch.Tensor]
                * Triangular facet normals of shape :math:`[N_e, N_{tf}, N_{tq}, D]`
                * Quadrilateral facet normals of shape :math:`[N_e, N_{qf}, N_{qq}, D]`
        """
        def unit_covector(reference_normals, cell_jacobian):
            # the Jacobian is stored as d x_j / d xi_i, so its inverse is J^{-T}
            n = torch.einsum('fi,efqji->efqj', reference_normals, small_inverse(cell_jacobian))
            return n / torch.linalg.norm(n, dim=-1, keepdim=True)

        if self.element.is_mix_facet:
            if not self._is_cached("_facet_normal_tri", "_facet_normal_quad"):
                label = self._building()
                normals = self.element.get_outwards_facet_normal(self.dtype, self.device) # [n_facet, dim]
                tri_j, quad_j = self.element.eval_facet_cell_jacobian(
                    self.element_coords, self.basis_order, self.quadrature_order)
                tri_mask = self.element.get_tri_mask().to(normals.device)
                quad_mask = self.element.get_quad_mask().to(normals.device)
                tri_normal = unit_covector(normals[tri_mask], tri_j)
                quad_normal = unit_covector(normals[quad_mask], quad_j)
                self._publish(label, _facet_normal_tri=tri_normal, _facet_normal_quad=quad_normal)
                return tri_normal, quad_normal
            return self._facet_normal_tri, self._facet_normal_quad # type:ignore [n_element, n_tri_facet, n_quadrature_per_tri_facet, dim], [n_element, n_quad_facet, n_quadrature_per_quad_facet, dim]
        else:
            if not self._is_cached("_facet_normal"):
                label = self._building()
                normals = self.element.get_outwards_facet_normal(self.dtype, self.device) # [n_facet, dim]
                j = self.element.eval_facet_cell_jacobian(
                    self.element_coords, self.basis_order, self.quadrature_order)
                normal = unit_covector(normals, j)
                self._publish(label, _facet_normal=normal)
                return normal
            return self._facet_normal # type:ignore [n_element, n_facet, n_quadrature_per_facet, dim]


        
      



    ###############
    # Abbreviation
    ############### 


    # basis 
    phi     = shape_val
    gradphi = shape_grad
    J       = jacobian 
    
    @property 
    def detJ(self)->Tensorx1:
        r"""Get the determinant of the Jacobian matrix at quadrature points.

        The determinant :math:`\lvert J \rvert = \det\!\left(\frac{\partial\mathbf{x}}{\partial\boldsymbol{\xi}}\right)`
        is the local scaling factor between reference and physical coordinates.

        Examples
        --------
        .. code-block:: python

            transform = Transformation(points, elements, "triangle")
            detJ = transform.detJ
            # detJ[e,q] is Jacobian determinant at qth quadrature point
            # in eth element

        Returns
        -------
        torch.Tensor
            Jacobian determinant tensor of shape :math:`[N_e, N_q]` where:
            
            * :math:`N_e` = number of elements
            * :math:`N_q` = number of quadrature points
        """
        return torch.linalg.det(self.jacobian)
    
    @property 
    def JxW(self)->Tensorx1:
        r"""Get the Jacobian determinant times quadrature weights.

        The JxW term :math:`\vert J\vert w` combines the Jacobian determinant with quadrature weights
        for numerical integration over physical elements:

        .. math::
            \int_\Omega f(\mathbf{x}) d\mathbf{x} = \sum_{e=1}^{N_e} \sum_{q=1}^{N_q} f(\mathbf{x}_q^e) \vert J_q^e \vert w_q

        Examples
        --------
        .. code-block:: python

            transform = Transformation(points, elements, "triangle")
            jxw = transform.JxW
            # Integrate function over mesh:
            integral = torch.sum(f * jxw)  # f evaluated at quadrature points

        Returns
        -------
        torch.Tensor
            JxW tensor of shape :math:`[N_e, N_q]` where:
            
            * :math:`N_e` = number of elements
            * :math:`N_q` = number of quadrature points
        """
        return self._volume_geometry()[1] # [n_element, n_quadrature]

    G     = J 
    detG  = detJ 
    GxW   = JxW

    F     = facet_jacobian

    @property
    def detF(self)->Union[Tensorx1, Tensorx2]:
        r"""Get determinant of facet Jacobian matrices.

        For a facet with normal :math:`\mathbf{n}`, the facet Jacobian determinant is:

        .. math::
            |F| = \sqrt{\det(F^T F)}

        where :math:`F` is the facet Jacobian matrix mapping from reference to physical facets.

        Examples
        --------
        .. code-block:: python

            # For tetrahedral mesh (triangular facets)
            transform = Transformation(points, elements, "tetra")
            detF = transform.detF  # Single tensor for tri facets
            
            # For prism mesh (mixed tri/quad facets)
            transform = Transformation(points, elements, "wedge")
            tri_detF, quad_detF = transform.detF  # Separate tensors

        Returns
        -------
        If element has uniform facets:
            torch.Tensor
                Facet Jacobian determinant tensor of shape :math:`[N_e, N_f, N_q]` where:
                
                * :math:`N_e` = number of elements
                * :math:`N_f` = number of facets per element
                * :math:`N_q` = number of quadrature points per facet

        If element has mixed facets:
            Tuple[torch.Tensor, torch.Tensor]
                * Triangular facet determinants of shape :math:`[N_e, N_{tf}, N_{tq}]`
                * Quadrilateral facet determinants of shape :math:`[N_e, N_{qf}, N_{qq}]`
                
                where:

                * :math:`N_e` = number of elements
                * :math:`N_{tf}` = number of triangular facets
                * :math:`N_{tq}` = number of quadrature points per triangular facet
                * :math:`N_{qf}` = number of quadrilateral facets
                * :math:`N_{qq}` = number of quadrature points per quadrilateral facet
        """
        if self.element.is_mix_facet:
            tri_fj, quad_fj = self.facet_jacobian # type:ignore
            tri_jac_det = torch.sqrt(torch.linalg.det(tri_fj @ tri_fj.mT))
            quad_jac_det= torch.sqrt(torch.linalg.det(quad_fj @ quad_fj.mT))
            return tri_jac_det, quad_jac_det
        else:
            fj = self.facet_jacobian # type:ignore
           
            return torch.sqrt(torch.linalg.det(fj @ fj.mT))
   
    @property 
    def FxW(self)->Union[Tensorx1,Tensorx2]:
        r"""Get facet Jacobian determinant times quadrature weights.

        The FxW term :math:`|F|w` combines the facet Jacobian determinant with quadrature weights
        for numerical integration over physical facets:

        .. math::
            \int_{\Gamma} f(\mathbf{x}) d\Gamma = \sum_{e=1}^{N_e} \sum_{f=1}^{N_f} \sum_{q=1}^{N_q} f(\mathbf{x}_q^{ef}) |F_q^{ef}| w_q

        Examples
        --------
        .. code-block:: python

            # For tetrahedral mesh (triangular facets)
            transform = Transformation(points, elements, "tetra")
            fxw = transform.FxW  # Single tensor for tri facets
            
            # For prism mesh (mixed tri/quad facets) 
            transform = Transformation(points, elements, "wedge")
            tri_fxw, quad_fxw = transform.FxW  # Separate tensors
            
            # Integrate function over facets:
            integral = torch.sum(f * fxw)  # f evaluated at facet quadrature points

        Returns
        -------
        If element has uniform facets:
            torch.Tensor
                FxW tensor of shape :math:`[N_e, N_f, N_q]` where:
                
                * :math:`N_e` = number of elements
                * :math:`N_f` = number of facets per element
                * :math:`N_q` = number of quadrature points per facet

        If element has mixed facets:
            Tuple[torch.Tensor, torch.Tensor]
                * Triangular facet FxW of shape :math:`[N_e, N_{tf}, N_{tq}]`
                * Quadrilateral facet FxW of shape :math:`[N_e, N_{qf}, N_{qq}]`
                
                where:

                * :math:`N_e` = number of elements
                * :math:`N_{tf}` = number of triangular facets
                * :math:`N_{tq}` = number of quadrature points per triangular facet
                * :math:`N_{qf}` = number of quadrilateral facets
                * :math:`N_{qq}` = number of quadrature points per quadrilateral facet
        """
        if self.element.is_mix_facet:
            if not self._is_cached("_jxf_tri", "_jxf_quad"):
                label = self._building()
                tri_w, tri_q, quad_w, quad_q = self.facet_quadrature # type:ignore
                tri_detF, quad_detF = self.detF
                tri_jxf = torch.einsum('fq,efq->efq', tri_w, tri_detF.abs())
                quad_jxf= torch.einsum('fq,efq->efq', quad_w, quad_detF.abs())
                self._publish(label, _jxf_tri=tri_jxf, _jxf_quad=quad_jxf)
                return tri_jxf, quad_jxf
            return self._jxf_tri, self._jxf_quad # type:ignore [n_element, n_facet, n_quadrature_per_facet]
        else:
            if not self._is_cached("_jxf"):
                label = self._building()
                w, q = self.facet_quadrature # type:ignore
                detF = self.detF
                jxf  = torch.einsum('fq,efq->efq', w, detF.abs())
                self._publish(label, _jxf=jxf)
                return jxf
            return self._jxf # type:ignore [n_element, n_facet, n_quadrature_per_facet]
    # facet normal
    n = nanson_scale
    

    ######################
    # Efficient Methods
    ######################
    def batch_quadrature(self, start:int, batch:int)->Tensorx2:
        r"""Get a batch of quadrature points and weights.

        Examples
        --------
        .. code-block:: python

            transform = Transformation(points, elements, "triangle")
            
            # Get first 10 quadrature points
            w, q = transform.batch_quadrature(start=0, batch=10)
            
            # Get all quadrature points after index 5
            w, q = transform.batch_quadrature(start=5, batch=-1)

        Parameters
        ----------
        start : int
            The starting index of the batch
        batch : int
            The number of quadrature points in the batch.
            If -1, returns all points starting from `start`

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor]
            * Quadrature weights tensor of shape :math:`[N_b]`
            * Quadrature points tensor of shape :math:`[N_b, D]`
            
            where:

            * :math:`N_b` = batch size
            * :math:`D` = spatial dimension
        """
        if start < 0:
            start += self.n_quadrature  
        assert start >= 0 and start < self.n_quadrature
        if start == 0 and batch == -1:
            return self.quadrature
        w, q = self.quadrature # [n_quadrature], [n_quadrature, dim]
        return w[start:start+batch], q[start:start+batch] # [batch], [batch, dim]
    
    def batch_elements_coords(self, start:int, batch:int)->Tensorx1:
        r"""Get physical coordinates for a batch of elements.

        Examples
        --------
        .. code-block:: python

            transform = Transformation(points, elements, "triangle")
            
            # Get coordinates for first 5 elements
            coords = transform.batch_elements_coords(start=0, batch=5)
            
            # Get coordinates for all elements after index 10
            coords = transform.batch_elements_coords(start=10, batch=-1)

        Parameters
        ----------
        start : int
            The starting element index
        batch : int
            The number of elements in the batch.
            If -1, returns all elements starting from `start`

        Returns
        -------
        torch.Tensor
            Element coordinates tensor of shape :math:`[N_b, N_n, D]` where:

            * :math:`N_b` = batch size
            * :math:`N_n` = nodes per element
            * :math:`D` = spatial dimension
        """
        if start < 0:
            start += self.n_elements
        if start == 0 and batch == -1:
            return self.element_coords
        else:
            elements:torch.Tensor        = self.elements[start:start+batch] # type:ignore [batch, n_basis]
            elements_coords:torch.Tensor = self.points[elements] # type:ignore [batch, n_basis, dim]
            return elements_coords

    def batch_shape_val(self, start:int, batch:int)->Tensorx1:
        r"""Get shape function values for a batch of quadrature points.

        Examples
        --------
        .. code-block:: python

            transform = Transformation(points, elements, "triangle")
            
            # Get shape values at first 10 quadrature points
            vals = transform.batch_shape_val(start=0, batch=10)
            
            # Get shape values at all points after index 5
            vals = transform.batch_shape_val(start=5, batch=-1)

        Parameters
        ----------
        start : int
            The starting quadrature point index
        batch : int
            The number of quadrature points in the batch

        Returns
        -------
        torch.Tensor
            Shape function values tensor of shape :math:`[N_b, N_s]` where:

            * :math:`N_b` = batch size
            * :math:`N_s` = shape functions per element
        """
        return self.shape_val[start:start+batch] #  [batch, n_basis]

    def batch_shape_grad_jxw(self, 
                            element_start:int = 0,
                            element_batch:int = -1,
                            quadrature_start:int = 0, 
                            quadrature_batch:int = -1)->Tensorx2:
        r"""Get shape function gradients and Jacobian weights for batches of elements and quadrature points.

        Examples
        --------
        .. code-block:: python

            transform = Transformation(points, elements, "triangle")
            
            # Get values for first 5 elements and first 10 quadrature points
            grads, jxw = transform.batch_shape_grad_jxw(
                element_start=0, element_batch=5,
                quadrature_start=0, quadrature_batch=10
            )
            
            # Get values for all elements and quadrature points
            grads, jxw = transform.batch_shape_grad_jxw()

        Parameters
        ----------
        element_start : int, optional
            The starting element index, by default 0
        element_batch : int, optional
            The number of elements in the batch.
            If -1, uses all elements after start, by default -1
        quadrature_start : int, optional
            The starting quadrature point index, by default 0
        quadrature_batch : int, optional
            The number of quadrature points in the batch.
            If -1, uses all points after start, by default -1

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor]
            * Shape gradients tensor of shape :math:`[N_e, N_q, N_s, D]`
            * Jacobian weights tensor of shape :math:`[N_e, N_q]`
            
            where:

            * :math:`N_e` = number of elements in batch
            * :math:`N_q` = number of quadrature points in batch
            * :math:`N_s` = shape functions per element
            * :math:`D` = spatial dimension

        Notes
        -----
        A request for every element and every quadrature point (the default,
        and what an assembler called with ``batch_size=-1`` asks for) fills the
        cache behind :attr:`shape_grad` and :attr:`JxW`, so later calls skip
        the Jacobians altogether. A partial request is served from that cache
        when it exists and is otherwise computed for its batch alone, which
        keeps chunked assembly within its memory budget.
        """
        n_e, n_q = self.n_elements, self.n_quadrature
        e0 = element_start + n_e if element_start < 0 else element_start
        q0 = quadrature_start + n_q if quadrature_start < 0 else quadrature_start
        e1 = n_e if element_batch == -1 else min(e0 + element_batch, n_e)
        q1 = n_q if quadrature_batch == -1 else min(q0 + quadrature_batch, n_q)
        full = e0 == 0 and e1 == n_e and q0 == 0 and q1 == n_q
        if full or self._is_cached("_shape_grad", "_jxw"):
            shape_grad, jxw = self._volume_geometry()
            return shape_grad[e0:e1, q0:q1], jxw[e0:e1, q0:q1] # [n_element, n_batch, n_basis, dim], [n_element, n_batch]
        w, q = self.batch_quadrature(q0, q1 - q0)
        e    = self.batch_elements_coords(e0, e1 - e0)
        shape_grad, jacobian = self.element.eval_shape_grad(
            e, q, self.basis_order, self.quadrature_order)
        jxw  = torch.einsum('q,eq->eq', w, torch.linalg.det(jacobian).abs())
        return shape_grad, jxw # [n_element, n_batch, n_basis, dim], [n_element, n_batch]
        
