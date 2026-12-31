from typing import Optional, Union, Iterable, Dict, List, Mapping
import warnings
import numpy as np
import torch
import torch.nn as nn
import meshio
from collections import defaultdict
from .adjacency import node_adjacency, element_adjacency
from .coloring import graph_coloring
from .partition import graph_partition
from .entities import MeshEntities, _components
from . import _periodic
from ._node_ordering import interior_error, interior_violations
from .. import element as E
from .. import sparse
from ..nn import BufferDict

# Lazy import visualization to avoid matplotlib dependency issues
V = None

def _get_visualization():
    global V
    if V is None:
        from .. import visualization as _V
        V = _V
    return V


def local_facets(element_type:str)->List[torch.Tensor]:
    """Local node indices of every facet of an ``element_type`` cell.

    Facets are listed in :meth:`tensormesh.Element.get_facet` order —
    triangular facets first, then quadrilateral ones, for mixed-facet cells
    (prisms, pyramids). This is the numbering of the local facet index in
    :attr:`tensormesh.Mesh.side_sets`. The two facets of a line cell are its end nodes.
    """
    element = E.element_type2element(element_type)
    if element is E.Line:
        return [torch.tensor([0]), torch.tensor([1])]
    facets = element.get_facet(E.element_type2order[element_type])
    if element.is_mix_facet:
        return [f for group in facets for f in group]
    return list(facets)


class Mesh(nn.Module):
    r"""FEM mesh — interpolation-node coordinates, per-element-type
    connectivity, and point/cell/field data attached to either.
    Mixed-element meshes are supported via :attr:`cells` being a
    :class:`~tensormesh.nn.BufferDict` keyed by element type string
    (e.g. ``"triangle"``, ``"quad"``, ``"tetra"``).

    A "point" throughout the API means an interpolation node / degree of
    freedom — for ``order=1`` this is the corner vertex of an element,
    for ``order>=2`` it also includes mid-edge, mid-face, and interior
    nodes.

    Parameters
    ----------
    mesh : meshio.Mesh
        A meshio mesh object to wrap.
    reorder : bool, default=False
        Whether to convert connectivity from Gmsh/VTK ordering to TensorMesh
        internal ordering (delegates to
        :meth:`tensormesh.Element.reorder`).

    Attributes
    ----------
    points: torch.Tensor
        2D tensor of shape :math:`[|\mathcal V|, D]`, where :math:`|\mathcal V|`
        is the number of interpolation nodes and :math:`D` is the spatial
        dimension. Includes high-order nodes (mid-edge / mid-face /
        interior) when the mesh uses ``order >= 2`` elements.
    cells: BufferDict[str, torch.Tensor]
        Each key is an ``element_type`` string (see
        :mod:`tensormesh.element`); the value is a 2D tensor of shape
        :math:`[|\mathcal C|, B]`, where :math:`|\mathcal C|` is the number
        of elements and :math:`B` is the number of basis functions.
    point_data: BufferDict[str, torch.Tensor], optional
        Per-point fields, keyed by name.
    cell_data: ModuleDict[str, BufferDict[str, torch.Tensor]], optional
        Per-element fields. The outer key is an ``element_type``; the
        inner key is the field name.
    field_data: BufferDict[str, torch.Tensor], optional
        Global named fields.
    cell_sets: dict, optional
        Named subsets of cells, kept in meshio's native format.
    point_sets: BufferDict[str, torch.Tensor]
        Named sets of points (Exodus node sets, meshio ``point_sets``), each a
        1D long tensor of point indices. See :meth:`point_set_mask`.
    side_sets: ModuleDict[str, BufferDict[str, torch.Tensor]]
        Named sets of element facets (Exodus side sets). The outer key is the
        set name, the inner key an ``element_type``; the value is a long
        tensor of shape :math:`[n, 2]` of ``(cell index, local facet index)``
        pairs, where the local facet index follows
        :meth:`tensormesh.Element.get_facet` (triangular facets first, then
        quadrilateral ones, for prisms and pyramids). See
        :meth:`side_set_mask` and
        :meth:`tensormesh.FacetAssembler.from_mesh`.
    dim2eletyp: Dict[int, List[str]]
        Each key is a spatial dimension, and the value is a list of element
        types of that dimension present in the mesh.
    default_eletyp: str or List[str]
        The default element type — a single string for homogeneous meshes,
        a list of strings for mixed-element meshes. Exposed publicly via the
        :attr:`default_element_type` property.

    """

    cells:BufferDict # str->torch.Tensor[n_element,n_basis]
    point_data:BufferDict # str->torch.Tensor[n_point,...]
    cell_data:nn.ModuleDict # str->Dict[str,torch.Tensor[n_element,...]]
    field_data:BufferDict # str->torch.Tensor[n_field,...]
    cell_sets:Dict
    point_sets:BufferDict # str->torch.Tensor[n_set_point]
    side_sets:nn.ModuleDict # str->Dict[str,torch.Tensor[n_set_facet,2]]
    points:torch.Tensor # [n_point, n_dim]
    dim2eletyp:Dict[int, List[str]] 
    default_eletyp:Union[str,List[str]]

    def __init__(self, mesh:meshio.Mesh, reorder:bool=False):
    
        super().__init__()

        
    
        for i, cell in enumerate(mesh.cells):
            if reorder:
                # Centralized reorder implementation lives in tensormesh.Element.reorder
                # Convert from Gmsh/VTK ordering -> TensorMesh internal ordering.
                elem_cls = E.element_type2element(cell.type)
                data_t = torch.from_numpy(cell.data)
                data_t = elem_cls.reorder(data_t, to_gmsh=False)
                cell.data = data_t.numpy()

            
           

        # turn is_... or ..._mask to bool
        for key in list(mesh.point_data.keys()):
            if key.startswith("is_") or key.endswith("_mask"):
                mesh.point_data[key] = mesh.point_data[key].astype(bool)
        for key in list(mesh.cell_data.keys()):
            for i, _v in enumerate(mesh.cell_data[key]):
                if key.startswith("is_") or key.endswith("_mask"):
                    mesh.cell_data[key][i] = _v.astype(bool)
        for key in list(mesh.field_data.keys()):
            if key.startswith("is_") or key.endswith("_mask"):
                mesh.field_data[key] = mesh.field_data[key].astype(bool)
        
        # cells
        self.cells  = BufferDict({k:torch.from_numpy(v).long() for k,v in mesh.cells_dict.items()})
        
        # point data
        self.point_data = BufferDict({k:torch.from_numpy(v) for k,v in mesh.point_data.items()})

        # cell data
        self.cell_data  = nn.ModuleDict({
            k:BufferDict({i:torch.from_numpy(_v) for i,_v in v.items()}) for k,v in mesh.cell_data_dict.items()
        })
   
        # field data
        self.field_data = BufferDict({k:torch.from_numpy(v) for k,v in mesh.field_data.items()})

        # cell setes useless
        self.cell_sets = mesh.cell_sets

        # named point sets (e.g. Exodus node sets); side sets are registered
        # afterwards by readers that carry them (see register_side_set)
        self.point_sets = BufferDict({
            k: torch.from_numpy(np.asarray(v, dtype=np.int64).reshape(-1)) for k, v in mesh.point_sets.items()
        })
        self.side_sets = nn.ModuleDict()

        self.dim2eletyp = defaultdict(list) # Dict[int, List[str]]
        for element_type in self.cells.keys():
            self.dim2eletyp[E.element_type2dimension[element_type]].append(element_type)
        self.default_eletyp = self.dim2eletyp[max(self.dim2eletyp.keys())] 
        if len(self.default_eletyp) == 1: # if only one element type, use it as default
            self.default_eletyp = self.default_eletyp[0]

        dimension = max(self.dim2eletyp.keys())

        self.register_buffer(
            "points",
            torch.from_numpy(mesh.points[:, :dimension])
        )

        # A Gmsh/VTK mesh loaded without ``reorder=True`` is *valid-looking*
        # but its higher-order geometry map is wrong; fail here, loudly.
        self.check_node_ordering()

    def register_point_data(self, key:str, value:torch.Tensor):
        """Register a per-point field on :attr:`point_data`.

        :attr:`point_data` is a :class:`tensormesh.nn.BufferDict`, so prefer
        this method over ``__setitem__`` to make sure the tensor is tracked
        as a buffer of the underlying :class:`torch.nn.Module`.

        Parameters
        ----------
        key: str
            the key of the value
        value: torch.Tensor
            tensor of shape :math:`[|\\mathcal V|, ...]`, where :math:`|\\mathcal V|` is the number of interpolation nodes (``mesh.n_points``)

        Returns
        -------
        tensormesh.Mesh
            self will be returned
        """
        assert key not in self.point_data.keys(), f"the key {key} already exists in point_data"
        assert value.shape[0] == self.points.shape[0], f"the first dimension of value should be {self.points.shape[0]}, but got {value.shape[0]}"
        self.point_data.register_buffer(key, value)

        return self
      
    def register_element_data(self, key:str, value:Union[Dict[str,torch.Tensor],torch.Tensor]):
        """Register a per-element field on :attr:`cell_data`.

        For homogeneous meshes ``value`` may be a single tensor; for
        mixed-element meshes pass a dict keyed by element type with one
        tensor per type.
        """
        if isinstance(value, torch.Tensor):
            assert isinstance(self.elements(), torch.Tensor), f"Only for homogenous elements, value can be passed as torch.Tensor, else it should be Dict[element_type,torch.Tensor]"
            assert value.shape[0] == self.elements().shape[0], f"the first dimension of value should be {self.elements().shape[0]}, but got {value.shape[0]}"
            self.cell_data[self.default_element_type][key] =  value    
        else:
            assert isinstance(value, dict), f"The value should be either torch.Tensor or Dict[element_type, torch.Tensor]"
            assert len(set(self.default_element_type).difference(value.keys())) == 0, f"The keys of value should be exactly the same as default_element_type, but got {value.keys()}"

            for element_type, _value in value.items():
                assert _value.shape[0] == self.elements(element_type).shape[0], f"the first dimension of value should be {self.elements(element_type).shape[0]}, but got {_value.shape[0]}"
                self.cell_data[element_type][key] = _value  

        return self

    def register_point_set(self, name:str, points:torch.Tensor):
        """Register a named set of points on :attr:`point_sets`.

        Parameters
        ----------
        name: str
            the name of the set
        points: torch.Tensor
            1D integer tensor of point indices

        Returns
        -------
        tensormesh.Mesh
            self will be returned
        """
        assert name not in self.point_sets, f"the point set {name} already exists"
        points = torch.as_tensor(points).long().reshape(-1).to(self.device)
        assert points.numel() == 0 or (0 <= int(points.min()) and int(points.max()) < self.n_points), \
            f"point set {name} indexes outside [0, {self.n_points})"
        self.point_sets[name] = points
        return self

    def register_side_set(self, name:str, facets:Mapping[str, torch.Tensor]):
        """Register a named set of element facets on :attr:`side_sets`.

        Parameters
        ----------
        name: str
            the name of the set
        facets: Mapping[str, torch.Tensor]
            ``element_type`` -> long tensor of shape :math:`[n, 2]` holding
            ``(cell index, local facet index)`` pairs, the local facet index
            following :meth:`tensormesh.Element.get_facet`

        Returns
        -------
        tensormesh.Mesh
            self will be returned
        """
        assert name not in self.side_sets, f"the side set {name} already exists"
        checked = {}
        for element_type, pairs in facets.items():
            assert element_type in self.cells.keys(), f"side set {name}: no '{element_type}' cells in the mesh"
            pairs = torch.as_tensor(pairs).long().reshape(-1, 2).to(self.device)
            n_cell, n_facet = self.cells[element_type].shape[0], len(local_facets(element_type))
            assert pairs.numel() == 0 or (
                0 <= int(pairs.min()) and int(pairs[:, 0].max()) < n_cell and int(pairs[:, 1].max()) < n_facet
            ), f"side set {name}: '{element_type}' (cell, facet) pairs out of range"
            checked[element_type] = pairs
        self.side_sets[name] = BufferDict(checked)
        return self

    def point_set_mask(self, name:str)->torch.Tensor:
        r"""Boolean mask of the points in the point set ``name``.

        Parameters
        ----------
        name: str
            a key of :attr:`point_sets`

        Returns
        -------
        torch.Tensor
            1D bool tensor of shape :math:`[|\mathcal V|]`
        """
        mask = torch.zeros(self.n_points, dtype=torch.bool, device=self.device)
        mask[self.point_sets[name].to(self.device)] = True
        return mask

    def side_set_mask(self, name:str)->torch.Tensor:
        r"""Boolean mask of every point on the facets of the side set ``name``.

        Includes the edge/face nodes of higher-order facets, so the mask can
        be handed to :class:`~tensormesh.Condenser` as a Dirichlet mask.

        Parameters
        ----------
        name: str
            a key of :attr:`side_sets`

        Returns
        -------
        torch.Tensor
            1D bool tensor of shape :math:`[|\mathcal V|]`
        """
        mask = torch.zeros(self.n_points, dtype=torch.bool, device=self.device)
        for element_type, pairs in self.side_sets[name].items():
            cells = self.cells[element_type]
            for f, nodes in enumerate(local_facets(element_type)):
                sel = pairs[pairs[:, 1] == f, 0]
                mask[cells[sel][:, nodes.to(cells.device)].reshape(-1)] = True
        return mask

    def __str__(self):
        return self.__repr__()
        # return f"Mesh(n_points={self.points.shape[0]}, cells=({','.join(f'{k}:{v.shape}' for k,v in self.cells.items())}))"

    def __repr__(self):
        # Build cell_data string safely (handle empty nested dicts)
        cell_data_strs = []
        for k, v in self.cell_data.items():
            if len(v) > 0:
                first_val = next(iter(v.values()))
                cell_data_strs.append(f'{k}({first_val.dtype}):{first_val.shape[-1] if first_val.dim() > 0 else 1}')
        cell_data_str = ','.join(cell_data_strs) if cell_data_strs else ''
        
        # Build point_data and field_data strings safely
        point_data_str = ','.join(
            f'{k}({v.dtype}):{v.shape[-1] if v.dim() > 0 else 1}' 
            for k, v in self.point_data.items()
        ) if self.point_data else ''
        
        field_data_str = ','.join(
            f'{k}({v.dtype}):{v.shape[-1] if v.dim() > 0 else 1}' 
            for k, v in self.field_data.items()
        ) if self.field_data else ''
        
        return (
            f"Mesh(\n"
            f"    points: {self.points.shape}\n"
            f"    cells: {','.join(f'{k}:{v.shape}' for k,v in self.cells.items())}\n"
            f"    point_data: {point_data_str}\n"
            f"    cell_data: {cell_data_str}\n"
            f"    field_data: {field_data_str}\n"
            + (f"    point_sets: {','.join(self.point_sets.keys())}\n" if len(self.point_sets) else "")
            + (f"    side_sets: {','.join(self.side_sets.keys())}\n" if len(self.side_sets) else "")
            + f")"
        )

    def to_meshio(self, reorder: bool = False)->meshio.Mesh:
        """Export this mesh as an in-memory ``meshio.Mesh``.

        Parameters
        ----------
        reorder : bool, default=False
            If :obj:`True`, convert connectivity from the internal ordering
            back to Gmsh/VTK ordering before returning (delegates to
            :meth:`tensormesh.Element.reorder`).

        Returns
        -------
        meshio.Mesh
            The meshio mesh object. The point identification of a periodic
            mesh (:attr:`periodic_image`) is not part of it.
        """
        
        # Build cells (optionally reorder to Gmsh/VTK for export)
        cells_out = {}
        for k, v in self.cells.items():
            conn = v.detach().cpu()
            if reorder:
                elem_cls = E.element_type2element(k)
                conn = elem_cls.reorder(conn, to_gmsh=True)
            cells_out[k] = conn.numpy()

        mesh = meshio.Mesh(
            points = self.points.detach().cpu().numpy(),
            cells  = cells_out,
            point_data = {k:v.detach().cpu().numpy() for k,v in self.point_data.items()},
            cell_data  = {k:[_v.detach().cpu().numpy() for _v in v.values()] for k,v in self.cell_data.items()},
            field_data = {k:v.detach().cpu().numpy() for k,v in self.field_data.items()},
            cell_sets = self.cell_sets,
            point_sets = {k:v.detach().cpu().numpy() for k,v in self.point_sets.items()},
        )  
        return mesh

    @property
    def dim(self)->int:
        """Spatial dimension of the mesh (``2`` for surface meshes, ``3`` for volume meshes)."""
        return self.points.shape[1]

    def save(self, file_name:str, file_format:Optional[str]=None):
        """Write this mesh to disk via ``meshio.write``.

        Boolean point/cell/field arrays are cast to ``float`` before writing
        (meshio does not support ``bool``). For ``.vtk`` / ``.vtu`` outputs
        2-D meshes are padded to 3-D and connectivity is reordered to the
        Gmsh/VTK convention.

        Exodus II files (``.e``, ``.exo``, … or ``file_format="exodus"``)
        are written by :func:`tensormesh.mesh.exodus.write_exodus` instead,
        with :attr:`point_sets` as node sets and :attr:`side_sets` as side
        sets; point/cell/field data are not written to them.

        VTKHDF files (``.vtkhdf`` or ``file_format="vtkhdf"``) are written by
        :func:`tensormesh.mesh.vtkhdf.write_vtkhdf`, with the point/cell/field
        data in their own shapes and dtypes and with :attr:`point_sets`,
        :attr:`side_sets` and :attr:`cell_sets`. This path needs the ``h5py``
        package. For a time series see
        :class:`tensormesh.mesh.vtkhdf.VTKHDFWriter`.

        The point identification of a periodic mesh (:attr:`periodic_image`)
        is not written to any format: save the mesh object with
        ``torch.save(mesh)`` to keep it, or call :meth:`make_periodic` (or
        :meth:`identify_points`) again after reading the file.

        Parameters
        ----------
        file_name: str
            the name of the file
        file_format: str
            the format of the file, e.g., 'msh', 'vtk', 'obj', 'exodus',
            'vtkhdf'; default is the file extension

        Returns
        -------
        tensormesh.Mesh
            self will be returned
        """
        from .exodus import is_exodus, write_exodus
        if is_exodus(file_name, file_format):
            write_exodus(self, file_name)
            return self
        from .vtkhdf import is_vtkhdf, write_vtkhdf
        if is_vtkhdf(file_name, file_format):
            write_vtkhdf(self, file_name)
            return self
        do_reorder = file_name.endswith((".vtk", ".vtu"))
        mesh = self.to_meshio(reorder=do_reorder)
        # turn is_... or ..._mask to float
        for key in list(mesh.point_data.keys()):
            if key.startswith("is_") or key.endswith("_mask"):
                mesh.point_data[key] = mesh.point_data[key].astype(float)
        for key in list(mesh.cell_data.keys()):
            for i, _v in enumerate(mesh.cell_data[key]):
                if key.startswith("is_") or key.endswith("_mask"):
                    mesh.cell_data[key][i] = _v.astype(float)
        for key in list(mesh.field_data.keys()):
            if key.startswith("is_") or key.endswith("_mask"):
                mesh.field_data[key] = mesh.field_data[key].astype(float)
        
        # assert no bool variables, since file cannot save bool
        for key in list(mesh.point_data.keys()):
            assert mesh.point_data[key].dtype != bool, f"PointData: bool is not supported in meshio, but got {key}"
        for key in list(mesh.cell_data.keys()):
            for i, _v in enumerate(mesh.cell_data[key]):
                assert _v.dtype != bool, f"CellData: bool is not supported in meshio, but got {key}"
        for key in list(mesh.field_data.keys()):
            assert mesh.field_data[key].dtype != bool, f"FieldData: bool is not supported in meshio, but got {key}"
        
        if file_name.endswith(".vtk") or file_name.endswith(".vtu"):
            # if vtk/vtu turn 2d to 3d 
            if mesh.points.shape[1] == 2:
                mesh.points = np.concatenate([mesh.points, np.zeros((mesh.points.shape[0], 1))], -1)
            if "u" not in mesh.point_data.keys():
                mesh.point_data["u"] = np.zeros((mesh.points.shape[0], )) 

            # they don't support cell_sets or point_sets either
            for key in mesh.cell_sets.copy().keys():
                mesh.cell_sets.pop(key)
            mesh.point_sets = {}
         
        meshio.write(file_name, mesh, file_format)
        return self

    to_file = save
    
    def node_adjacency(self, element_type:Optional[Union[str, Iterable[str]]]=None)->sparse.SparseMatrix:
        """get the node adjacency matrix, inside each element, the nodes are considered fully connected

        Parameters
        ----------
        element_type : str or Iterable[str] or None
            the type of the elements
            if :obj:`None` is the ``default_element_type``
            default : :obj:`None`

        Returns
        -------
        SparseMatrix 
            the adjacency matrix of points :math:`[|\\mathcal V|,|\\mathcal V|]`, where :math:`|\\mathcal V|` is the number of interpolation nodes
        """
        elements = self.elements(element_type)
        if isinstance(elements, dict):
            elements = elements.values()
        return node_adjacency(elements, self.n_points) # type:ignore

    def element_adjacency(self, element_type:Optional[str]=None)->sparse.SparseMatrix:
        """get the element adjacency matrix, the element are considered connected only if they share a boundary/facet
        
        Parameters
        ----------
        element_type : str or Iterable[str] or None
            the type of the elements, should be of same dimension
            if :obj:`None` is the ``default_element_type``
            default : :obj:`None`

        Returns
        -------
        SparseMatrix 
            the adjacency matrix of elements :math:`[|\\mathcal C|,|\\mathcal C|]`, where :math:`|\\mathcal C|` is the number of elements
        """
        elements = self.elements(element_type)
        if isinstance(elements, torch.Tensor):
            elements = {self.default_element_type:elements}
        return element_adjacency(elements) # type:ignore

    def partition(self, n_parts:int, method:str="spectral", element_type:Optional[str]=None)->torch.Tensor:
        """Partition the mesh into n_parts
        
        Parameters
        ----------
        n_parts : int
            Number of partitions
        method : str, optional
            Partition method: 'spectral' or 'metis'. Default is 'spectral'.
        element_type : str or Iterable[str] or None
            the type of the elements to partition based on connectivity.
            
        Returns
        -------
        torch.Tensor
            IntTensor of shape [n_elements] containing partition ID
        """
        adj = self.element_adjacency(element_type)
        return graph_partition(adj, n_parts, method=method)

    def color(self, element_type:Optional[str]=None)->torch.Tensor:
        """Color the mesh elements such that no adjacent elements share the same color.
        
        Parameters
        ----------
        element_type : str or Iterable[str] or None
            the type of the elements.
            
        Returns
        -------
        torch.Tensor
            IntTensor of shape [n_elements] containing color ID
        """
        adj = self.element_adjacency(element_type)
        return graph_coloring(adj)

    def elements(self, element_type:Optional[Union[int, str, Iterable[str]]]=None
                 )->Union[torch.Tensor,Dict[str,torch.Tensor]]:
        """Get the element connectivity for specified element types.

        Examples
        --------
        1. Get elements of default type:

        .. code-block:: python

            import tensormesh
            mesh = tensormesh.Mesh.gen_rectangle()
            elements = mesh.elements() # Returns tensor of shape [n_elements, n_basis]

        2. Get elements of specific type:

        .. code-block:: python

            elements = mesh.elements("tri6") # Returns tensor for triangle elements
            
        3. Get elements of multiple types:

        .. code-block:: python

            elements = mesh.elements(["tri6", "quad9"]) # Returns dict of tensors
            
        4. Get all element types:

        .. code-block:: python

            elements = mesh.elements("all") # Returns dict of all element tensors

        5. Get elements of specific dimension:

        .. code-block:: python

            # Get all 2D elements (triangles, quads)
            elements = mesh.elements(2) # Returns dict of 2D element tensors
            
            # Get all elements matching mesh dimension
            elements = mesh.elements(-1) # Same as mesh.elements(mesh.dim)
            
        Parameters
        ----------
        element_type: str or Iterable[str] or int or None 
            the type of the elements:

            - if :obj:`all`, return dict of all elements
            - if :obj:`int`, return dict of elements of that dimension
            - if :obj:`str`, return elements of that type
            - if ``Iterable[str]``, return elements of those types
            - if :obj:`None`, use :obj:`default_eletyp` (default)

        Returns
        -------
        torch.Tensor or Dict[str, torch.Tensor] 

            - if ``element_type`` is :obj:`str`, return the corresponding elements connections of shape :math:`[|\\mathcal C|, B]`, where :math:`|\\mathcal C|` is the number of elements and :math:`B` is the number of basis functions
            - if ``element_type`` is :obj:`int`, return dict of elements of that dimension
            - if ``element_type`` is ``Iterable[str]``, return the mapping of corresponding elements connections of shape :math:`[|\\mathcal C|, B]`, where :math:`|\\mathcal C|` is the number of elements and :math:`B` is the number of basis functions
            - if ``element_type`` is :obj:`None`, the ``element_type`` will be the ``default_element_type`` and do as above
            - if ``element_type`` is ``"all"``, return all elements as a dictionary

        """

        if element_type == "all":
            return self.cells
        elif element_type is None:
            if isinstance(self.default_eletyp, str):
                return self.cells[self.default_eletyp]
            elif isinstance(self.default_eletyp, list):
                return {k:self.cells[k] for k in self.default_element_type}
            else:
                raise Exception(f"default_eletyp must be str or list, but got {type(self.default_eletyp)}")
        elif isinstance(element_type, int):
            if element_type == -1:
                element_type = self.dim
            return {k:self.cells[k] for k in self.dim2eletyp[element_type]}
        elif isinstance(element_type, str):
            return self.cells[element_type]
        elif isinstance(element_type, Iterable):
            return {k:self.cells[k] for k in element_type}
        else:
            raise Exception(f"element_type must be str or Iterable[str], but got {element_type}")
    
    def clone(self)->'Mesh':
        """Return a deep copy of the mesh that preserves the autograd graph.

        Calling :obj:`torch.Tensor.clone` on the underlying buffers detaches
        them from the computation graph, so gradients flowing through
        ``points`` / ``cell_data`` would vanish. This method round-trips
        through ``meshio`` to reconstruct the mesh while keeping the
        connectivity and metadata intact. The side sets and the point
        identification (:attr:`periodic_image`) are copied as well; the
        entities are rebuilt on first use.

        Returns
        -------
        tensormesh.Mesh
            The cloned mesh.
        """
        mesh = Mesh(self.to_meshio())
        for name, facets in self.side_sets.items():
            mesh.register_side_set(name, {k: v.clone() for k, v in facets.items()})
        image = self.periodic_image
        if image is not None:
            mesh._set_periodic_image(image)              # a copy on the device of the new mesh
        return mesh

    def plot(self, values:Optional[Dict[str,torch.Tensor] | Dict[str,Iterable[torch.Tensor]]]= None, 
                   save_path:Optional[str] = None, 
                   dt:Optional[float] = None, 
                   show_mesh:bool = False, 
                   fix_clim:bool =False,
                   show:bool = False,
                   **kwargs):
        """Plot the mesh, optionally overlaying scalar fields or animations.

        With no ``values`` only the mesh wireframe is drawn. Passing
        ``Dict[str, torch.Tensor]`` produces a static multi-panel figure;
        passing ``Dict[str, List[torch.Tensor]]`` produces an mp4/gif
        animation (one frame per list element).

        Parameters
        ----------
        values: None or Dict[str, torch.Tensor] or Dict[str, List[torch.Tensor]]
            the values to plot, if None, only plot the mesh
            if ``Dict[str, torch.Tensor]``, a static subplots will be plotted, the key is the name of the subplot, the value is of shape :math:`[|\\mathcal V|]`, where :math:`|\\mathcal V|` is the number of interpolation nodes
            if ``Dict[str, List[torch.Tensor]]``, a mp4/gif will be plotted, the key is the name of the subplot, each item in the list is of shape :math:`[|\\mathcal V|]`, where :math:`|\\mathcal V|` is the number of interpolation nodes
            default: None
        save_path: str or None
            the path to save the plot, if None, it will not be saved
            if the ``values`` is passed in as ``Dict[str, List[torch.Tensor]]``, the ``save_path`` must endswith '.mp4' or '.gif'
            default: None
        dt: float or None
            the time interval between each frame, only used when ``values`` is passed in as ``Dict[str, List[torch.Tensor]]``
            default: None
        show_mesh: bool
            whether to overlay the mesh wireframe (and, at ``order >= 2``,
            the interpolation nodes) on top of the colour-filled field.
            Only takes effect when ``values`` is given.
            default: False
        fix_clim: bool
            whether to fix the color limits across all frames, only used when ``values`` is passed in as ``Dict[str, List[torch.Tensor]]``.
            If True, the color limits are determined by the global min and max across all frames, ensuring a consistent colorbar throughout the animation.
            default: False
        show: bool
            whether to display the plot interactively (e.g., via :func:`matplotlib.pyplot.show`)
            default: False
        **kwargs
            additional keyword arguments passed to the underlying visualization functions
        """
        points:torch.Tensor = self.points # type:ignore
        elements = self.elements()
        if isinstance(elements,torch.Tensor):
            elements = {self.default_element_type:elements}
        assert isinstance(elements, dict)

        if values is None:
            import matplotlib.pyplot as plt
            ax = _get_visualization().draw_mesh(self, **kwargs)
            save_path = "tmp.jpg" if save_path is None else save_path
            if "ax" not in kwargs:
                plt.savefig(save_path)

            if show:
                plt.show()
            return ax

        elif isinstance(values, (tuple,list,torch.Tensor,np.ndarray)):
            if isinstance(values,(tuple,list)) or (isinstance(values, (torch.Tensor,np.ndarray))  and len(values.shape) == 2):
                save_path = "tmp.mp4"  if save_path is None else save_path 
                _get_visualization().draw_mesh_2d_stream(points, elements, values, dt,  # type:ignore
                                    fix_colorbar=fix_clim,
                                    show_mesh   =show_mesh,
                                    filename =  save_path,
                                    **kwargs)
            elif len(values.shape) == 1:
                save_path = "tmp.jpg" if save_path is None else save_path
                _get_visualization().draw_mesh_2d_static(points, elements, values, # type:ignore
                                    show_mesh = show_mesh,
                                    filename=save_path,
                                    **kwargs)
            else:
                raise NotImplementedError(f"{type(values)} is not implemented for plot")
        
        elif isinstance(values,dict):
            v = next(iter(values.values()))
            if isinstance(v,(tuple,list)) or (isinstance(v, (torch.Tensor,np.ndarray))  and len(v.shape) == 2):
                save_path = "tmp.mp4"  if save_path is None else save_path 
                _get_visualization().draw_mesh_2d_stream(points, elements, values, dt,  # type:ignore
                                    fix_colorbar=fix_clim,
                                    show_mesh   =show_mesh,
                                    filename =  save_path,
                                    **kwargs)
            elif isinstance(v, (torch.Tensor,np.ndarray)) and len(v.shape) == 1:
                save_path = "tmp.jpg" if save_path is None else save_path
                _get_visualization().draw_mesh_2d_static(points, elements, values, # type:ignore
                                    show_mesh = show_mesh,
                                    filename=save_path,
                                    **kwargs)
            else:
                raise NotImplementedError(f"{type(values)} is not implemented for plot")
        else:
            raise NotImplementedError(f"{type(values)} is not implemented for plot")

    @property
    def n_points(self)->int:
        """Number of interpolation nodes :math:`|\\mathcal V|` in the mesh.

        Equals ``mesh.points.shape[0]``. For ``order >= 2`` this counts
        high-order nodes (mid-edge, mid-face, interior) as well, not
        only corner vertices.

        Returns
        -------
        int
            the number of interpolation nodes :math:`|\\mathcal V|`
        """
        return self.points.shape[0]

    @property
    def n_elements(self)->int:
        """Number of elements :math:`|\\mathcal C|` of the :attr:`default_element_type`.

        For mixed-element meshes this sums element counts across every
        type in ``default_element_type``.

        Returns
        -------
        int
            the number of elements :math:`|\\mathcal C|`
        """
        if isinstance(self.default_element_type, str):
            return self.cells[self.default_element_type].shape[0]
        else:
            return sum([self.cells[k].shape[0] for k in self.default_element_type])

    @property
    def entities(self):
        r"""Vertices, edges, faces and facets of the mesh, with their incidence (experimental).

        A ``tensormesh.mesh.MeshEntities``, built on first access from the
        corner vertices of :meth:`elements` (no coordinates are read) and
        cached. It is held as a submodule whose buffers are non-persistent,
        so it follows :meth:`~torch.nn.Module.to` and leaves
        :meth:`~torch.nn.Module.state_dict` unchanged.

        Only meshes whose top-dimensional cells are triangles or tetrahedra
        of a single type, of any order, are supported; other meshes raise
        :class:`NotImplementedError` here.

        On a mesh with a point identification (:attr:`periodic_image`, set by
        :meth:`identify_points` or :meth:`make_periodic`) these are the
        entities of the quotient: the corner points of a class are one
        vertex, and a facet whose two copies are glued is an interior facet
        with a cell on either side.

        The entities refer back to the mesh through a weak reference only. A
        mesh whose entities are built still pickles, saves with
        ``torch.save``, passes to spawned worker processes and deep-copies.
        The entities of the copy, of the unpickled mesh or of :meth:`clone`
        refer to that mesh and its side sets, however they are reached. The
        connectivity is treated as frozen from the first access on: nothing
        in the library edits the cells of a mesh in place, and code that does
        must build a new mesh, since the entities are not rebuilt. The
        interface is experimental and may still change.
        """
        entities = self._modules.get("_entities")
        if entities is None:
            entities = MeshEntities(self)
            self._entities = entities   # registered as a submodule
        else:
            entities._bind(self)
        return entities

    def __setstate__(self, state):
        super().__setstate__(state)
        # Re-attach the cached entities to this mesh. Pickling drops their weak
        # reference, and a deep copy that reaches them before the mesh points it at
        # the original; pickle.loads, torch.load and copy.deepcopy call this method
        # once the state is in place, whatever the order of a container's items.
        # Entities still attached to a live mesh that holds them, as after a
        # shallow copy, which shares the submodules, are left alone.
        entities = self.__dict__.get("_modules", {}).get("_entities")
        if entities is not None:
            owner = entities._mesh_ref() if entities._mesh_ref is not None else None
            if owner is None or owner._modules.get("_entities") is not entities:
                entities._bind(self)

    # ------------------------------------------------------------------ #
    # periodic meshes: point identifications
    # ------------------------------------------------------------------ #
    @property
    def periodic_image(self) -> Optional[torch.Tensor]:
        r"""The point identification of a periodic mesh, or :obj:`None` (read-only).

        A long tensor of shape :math:`[|\mathcal V|]` on the device of the
        mesh, set by :meth:`identify_points` or :meth:`make_periodic`:
        ``periodic_image[i]`` is the representative of the class of point
        ``i``, the smallest point id of the class, so that
        ``periodic_image[periodic_image] == periodic_image`` and
        ``periodic_image[i] <= i``. :obj:`None` for a mesh without
        identification, also for meshes pickled before identifications
        existed.

        It is kept in a non-persistent buffer: :meth:`~torch.nn.Module.to`,
        :func:`copy.deepcopy`, pickling, ``torch.save(mesh)`` and
        :meth:`clone` carry it, but it is not part of
        :meth:`~torch.nn.Module.state_dict`, so ``load_state_dict`` neither
        writes nor needs it, and ``torch.save(mesh.state_dict())``, like the
        mesh files written by :meth:`save`, loses it.
        """
        return self._buffers.get("_periodic_image")

    def _set_periodic_image(self, image: torch.Tensor) -> None:
        """Store ``image`` (a map of every point to the smallest point of its class) on the device of the mesh."""
        with torch.inference_mode(False):            # a normal tensor, also when called under inference mode
            value = image.detach().to(device=self.device, dtype=torch.long).clone()
            self.register_buffer("_periodic_image", value, persistent=False)

    def _check_not_frozen(self, method: str) -> None:
        if self._modules.get("_entities") is not None:
            raise RuntimeError(
                f"{method}: the entities of this mesh are already built (by mesh.entities or a function space), "
                f"and its connectivity is frozen from their first use on; identify the points before, or on a "
                f"new mesh"
            )

    def identify_points(self, image) -> 'Mesh':
        r"""Identify points of the mesh with each other: the topology of a periodic mesh.

        The coordinate-free form of :meth:`make_periodic`. ``image[i]``
        names a point that point ``i`` is identified with (``image[i] == i``
        states nothing). The classes are the connected components of the
        graph with the edges ``i — image[i]``, merged with the classes
        already stored, so calls accumulate. Only the map is stored
        (:attr:`periodic_image`); :attr:`entities` is built from it on first
        use and numbers the entities of the quotient: the corner points of a
        class are one vertex, and a facet whose two copies have their
        corners identified is glued into one interior facet, with a cell on
        either side.

        Parameters
        ----------
        image : torch.Tensor, numpy.ndarray or sequence of int
            Point ids of shape :math:`[|\mathcal V|]`; the entries of a Python
            sequence may also be 0-d integer tensors, on any device.

        Returns
        -------
        tensormesh.Mesh
            ``self``.

        Raises
        ------
        RuntimeError
            If :attr:`entities` was already built (by itself or by a function
            space): the connectivity is frozen from then on, so identify the
            points before.
        TypeError
            For floating, boolean or complex data (also one boolean among the
            integers of a Python sequence).
        ValueError
            For another shape than :math:`[|\mathcal V|]` (an empty Python
            list is accepted when the mesh has no points), and if the
            cumulative identification is not a gluing of facets (see the
            notes); that message starts with ``invalid point
            identification:`` and names the first offending point, cell, edge
            or facet.
        IndexError
            For point ids outside :math:`[0, |\mathcal V|)`, integers beyond
            the range of int64 included.
        NotImplementedError
            For meshes whose cells are not triangles or tetrahedra of one
            type, unless ``image`` is the identity on a mesh without
            identification, which changes nothing.

        Notes
        -----
        The candidate classes are checked on the entities of the quotient,
        built on the side, and stored only if every check passes; a failed
        call changes nothing. Each call's cumulative identification must pass
        them, so identify one whole periodic direction per call, not single
        pairs of points. The checks, in this order: no class holds both a
        corner point and a point that is not a corner of any cell; no cell
        has two corners in one class; the points that share a cell with a
        corner point lie in pairwise different classes (a periodic direction
        needs at least three cells across); no facet has more than two
        cells; no two cells have the same classes of corners; every class of
        corner points, and in 3-D every edge of the quotient, is connected by
        a chain of glued facets.

        No coordinate is read: whether the glued facets are geometric images
        of each other is the caller's responsibility (:meth:`make_periodic`
        checks it for translations). The identification is used by
        :attr:`entities` and what is numbered through it (the ``"DG"``,
        ``"N1curl"`` and ``"RT"`` function spaces of ``tensormesh.space``, the
        conservation laws of ``tensormesh.dg``); a ``"Lagrange"`` function
        space on an identified mesh raises :class:`NotImplementedError`. The
        rest of the library ignores it: :meth:`save`, :meth:`to_meshio` and
        :func:`~tensormesh.mesh.exodus.write_exodus` do not write it (save the
        mesh object with ``torch.save(mesh)``, or identify again after
        reading), and :attr:`boundary_mask`, :meth:`topological_boundary_mask`,
        :meth:`side_set_mask`, :meth:`node_adjacency`,
        :meth:`element_adjacency`, :meth:`color`, :meth:`partition`, the
        classical assemblers (``ElementAssembler`` and the others), the
        ``Condenser`` and ``DistributedMesh`` work on the mesh without
        identification. ``torch.save(mesh.state_dict())`` does not carry it
        (:attr:`periodic_image`).

        Examples
        --------
        .. code-block:: python

            # an n x n grid of points on a square, periodic in x: point (n, j) is point (0, j)
            image = torch.arange(mesh.n_points)
            image[right] = left              # right[j], left[j]: the point ids of (n, j) and (0, j)
            mesh.identify_points(image)
        """
        self._check_not_frozen("identify_points")
        n = self.n_points
        with torch.inference_mode(False):            # normal tensors, also under inference mode
            image = _periodic.point_map(image, n, self.device)
            current = self.periodic_image
            ids = torch.arange(n, dtype=torch.long, device=self.device)
            if current is None:
                if torch.equal(image, ids):
                    return self                      # the identity on a mesh without identification
                merged = _components(n, ids, image)
            else:
                current = current.to(self.device)
                merged = _components(n, torch.cat([ids, ids]), torch.cat([image, current]))
                if torch.equal(merged, current):
                    return self                      # nothing new
            MeshEntities(self, _image=merged)       # NotImplementedError, or the checks of a gluing
            self._set_periodic_image(merged)
        return self

    def make_periodic(self, *translations, tol=None) -> 'Mesh':
        r"""Make the mesh periodic: identify the points of its sides that the translations map onto each other.

        Every corner point ``x_i`` of a boundary facet is matched with the
        corner points ``x_j`` with :math:`\max_d |x_{j,d} - x_{i,d} - a_d| \le`
        ``tol``, for every translation ``a``; the matched points are identified
        (:meth:`identify_points`), the facets whose corners are all matched
        are glued into interior facets, and :attr:`entities` is built and
        cached. Pass every translation in one call: for a box periodic in all
        directions, ``mesh.make_periodic([Lx, 0, 0], [0, Ly, 0], [0, 0, Lz])``;
        its corner points then fall into one class.

        Parameters
        ----------
        *translations : sequence of float, numpy.ndarray or torch.Tensor
            One or more vectors of shape :math:`[D]`, the periods. Python
            sequences and NumPy arrays are read in float64 (a period such as
            ``0.3`` or ``2 * math.pi`` is kept exactly as given); a tensor, also
            a 0-d tensor in a sequence (a length computed from the points, on
            any device, with or without grad), keeps the value of its own real
            dtype.
        tol : float or torch.Tensor, optional
            A positive real number (or a 0-d real tensor), the largest
            componentwise mismatch of two matched points. Default
            :math:`\varepsilon^{3/4}` times the larger of the diagonal of the
            bounding box of the points and their largest absolute coordinate,
            :math:`\varepsilon` the machine epsilon of the dtype of the
            points (about :math:`1.8 \cdot 10^{-12}` times that size in
            float64 and :math:`6.4 \cdot 10^{-6}` in float32).

        Returns
        -------
        tensormesh.Mesh
            ``self``.

        Raises
        ------
        RuntimeError
            If the mesh already has an identification or built entities (pass
            every translation in one call, on a mesh without them).
        NotImplementedError
            For meshes whose cells are not triangles or tetrahedra of one
            type, and for tetrahedra of order 5 and above (``"tetra56"`` to
            ``"tetra286"``), whose reference nodes the translation check of the
            glued facets would read (``Tetrahedron.get_basis`` gives none for
            them); :meth:`identify_points` works on those meshes. Checked
            before the arguments.
        TypeError
            For boolean (also one boolean among numbers), complex or
            non-numeric translations, and a ``tol`` that is not a real number
            or a 0-d real tensor.
        ValueError
            For no translation, a translation of another shape than
            :math:`[D]` (with a hint when one :math:`[k, D]` matrix is
            passed), a zero, NaN or infinite one, a ``tol`` that is not
            positive and finite, and a translation not longer than
            ``2 tol`` (:math:`|a|_\infty \le 2\,` ``tol``); when the mesh has
            no boundary facet or a translation pairs no two points
            ("translation without any pair"), when a point has two partners
            under one translation in the same direction (``tol`` too large) or
            one in each direction (the translation is a fraction of the
            period); when the identification is not a gluing of facets (the
            checks of :meth:`identify_points`), and when the two copies of a
            glued facet are not translates of each other, coincide or face the
            same way. The message names the first offending point or facet.
            Every error of this method starts with ``make_periodic:``, except
            those of the checks of :meth:`identify_points`, which start with
            ``invalid point identification:``.

        Warns
        -----
        UserWarning
            When boundary facets lie entirely on a periodic side but were not
            glued (their corners all have partners on the opposite side, which
            holds such facets too): the triangulations of the two sides
            differ there.

        Notes
        -----
        The candidates are the corner points of the facets with one cell,
        extracted on the device of the mesh; their coordinates alone are
        copied to the CPU, in float64, where every translation is matched by
        nearest-neighbour queries of a KD-tree (``scipy.spatial.cKDTree``) in
        :math:`O(n \log n)` for :math:`n` candidates, whatever ``tol``. Only
        corner points are identified: higher-order nodes stay in classes of
        their own.

        Besides the checks of :meth:`identify_points`, every glued facet is
        checked geometrically: at the equispaced points of order :math:`m`
        of the facet (its vertices on straight meshes, its nodes on meshes of
        order :math:`m`, which also checks the position of the higher-order
        nodes), the points of the two copies must differ by one vector, up to
        ``2 tol`` and longer than ``2 tol``, and the outward normals of the
        two cells must point in opposite directions. Boundary facets whose
        corners all have partners but that were not glued are reported by a
        warning, not an error: unmatched subdivisions of a periodic side
        cannot be told apart from a cavity or an obstacle on it.

        Everything is stored only if every check passes: a failed call
        changes nothing. The identification is not written to files (see
        :meth:`identify_points`); call this method again after reading a
        mesh.

        Examples
        --------
        .. code-block:: python

            mesh.make_periodic([20.0, 0.0], [0.0, 20.0])   # the square [-10, 10]^2, periodic
            ent = mesh.entities                              # built and cached
            assert ent.boundary_facets.numel() == 0
            ent.periodic_facets                              # the glued facets, interior facets now
        """
        if self.periodic_image is not None:
            raise RuntimeError(
                "make_periodic: this mesh already has a point identification; pass every translation in one "
                "call of make_periodic, on a mesh without one"
            )
        self._check_not_frozen("make_periodic")
        cell, order = _periodic.simplex_cell(self, "make_periodic")
        vectors = _periodic.translation_vectors(translations, self.dim)
        tol = _periodic.tolerance(tol)
        with torch.inference_mode(False):            # the stored map and entities are normal tensors
            corners = self.elements().detach()[:, :cell.n_vertex].long()
            candidates = _periodic.boundary_corners(corners, self.n_points)
            if candidates.numel() == 0:
                raise ValueError("make_periodic: translation without any pair: the mesh has no boundary facet")
            if tol is None:
                tol = _periodic.default_tolerance(self.points)
            reach = vectors.abs().amax(1)
            if bool((reach <= 2 * tol).any()):
                k = int(torch.nonzero(reach <= 2 * tol)[0, 0])
                raise ValueError(
                    f"make_periodic: translation {k} {vectors[k].tolist()} is not longer than 2 tol = {2 * tol:.3g} "
                    f"in the max norm, so a point would be its own partner; pass a smaller tol"
                )
            x = self.points.detach()[candidates.to(self.points.device)].to(torch.float64).cpu().numpy()
            pairs = _periodic.match(x, candidates, vectors, tol)
            src = torch.cat([s for s, _ in pairs]).to(self.device)
            dst = torch.cat([d for _, d in pairs]).to(self.device)
            image = _components(self.n_points, src, dst)
            try:
                entities = MeshEntities(self, _image=image)      # the checks of identify_points
            except ValueError as error:                          # a defect of the mesh itself (degenerate cells)
                if str(error).startswith(("invalid point identification:", "make_periodic:")):
                    raise
                raise ValueError(f"make_periodic: {error}") from None
            _periodic.check_translates(self, entities, cell, order, tol)
            _periodic.warn_unglued(entities, corners, pairs, self.n_points)
            self._set_periodic_image(image)
            self._entities = entities                            # registered as a submodule
        return self

    @property
    def boundary_mask(self)->torch.Tensor:
        r"""Boolean mask flagging boundary points.

        Looked up from :attr:`point_data` under the key ``"is_boundary"``
        (preferred) or ``"boundary_mask"``. Mesh generators in
        :mod:`tensormesh.dataset` populate this automatically. If neither
        key exists the mask is computed once by
        :meth:`topological_boundary_mask` and cached under ``"is_boundary"``,
        so imported meshes work out of the box.

        Returns
        -------
        torch.Tensor
            1D bool tensor of shape :math:`[|\mathcal V|]`, where  :math:`|\mathcal V|` is the number of interpolation nodes
        """
        if "is_boundary" in self.point_data.keys():
            return self.point_data["is_boundary"]
        elif "boundary_mask" in self.point_data.keys():
            return self.point_data["boundary_mask"]
        else:
            mask = self.topological_boundary_mask()
            self.register_point_data("is_boundary", mask)
            return mask

    def topological_boundary_mask(self) -> torch.Tensor:
        r"""Boundary points detected from the mesh **topology** alone.

        A facet (edge in 2D, face in 3D) lies on the boundary iff exactly
        one top-dimensional cell references it, and every node on such a
        facet — including the edge/face nodes of higher-order cells — is a
        boundary point. This is exact for any geometry (curved boundaries,
        holes, …) and any element order, unlike coordinate tests such as
        ``x == 0`` or ``r == R``, which miss nodes that are one ulp off the
        boundary curve.

        Returns
        -------
        torch.Tensor
            1D bool tensor of shape :math:`[|\mathcal V|]` on the mesh device.
        """
        from ..assemble.topology import lagrange_boundary_mask   # lazy: assemble imports mesh
        top_dim = max(self.dim2eletyp.keys())
        elements = {k: self.cells[k].detach().cpu() for k in self.dim2eletyp[top_dim]}
        orders = {E.element_type2order[k] for k in elements}
        if len(orders) != 1:
            raise NotImplementedError(
                f"topological boundary detection needs a single element order, got "
                f"{ {k: E.element_type2order[k] for k in elements} }"
            )
        mask = lagrange_boundary_mask(elements, orders.pop(), self.n_points)
        return mask.to(self.points.device)

    def check_node_ordering(self, raise_on_error: bool = True) -> Dict[str, int]:
        r"""Verify that higher-order cells follow TensorMesh's node ordering.

        Gmsh / VTK number the edge nodes of ``triangle6``, ``quad9``,
        ``tetra10``, … differently from TensorMesh (see
        :meth:`tensormesh.Element.reorder`). Loading such a mesh without
        ``reorder=True`` yields a *valid-looking* connectivity whose
        geometry map is wrong: every cell is silently distorted, all
        downstream results are wrong, and nothing raises. This check —
        run automatically by the constructor — catches it: for every
        order-≥2 cell, each edge node must be closer to the chord position
        of *its own* edge than to that of any other edge. Correctly ordered
        cells satisfy this even on strongly curved geometry; a permuted
        connectivity violates it in essentially every cell. Linear cells
        carry no edge nodes and are not checked (a linear quad/hex in
        Gmsh/VTK order is a twisted cell that this check cannot see).

        The other nodes, on faces and inside cells (``"interior"`` in
        :meth:`tensormesh.Element.classify_nodes`), are checked in the same
        way in cells with two or more of them: each must be closer to its
        own expected position than to that of any other such node of its
        cell. The expected positions follow from the vertices and edge
        nodes of the cell (its vertex map, plus a quadratic fit of how far
        the edge nodes are from it), so that curved cells pass. Gmsh cells
        of the types whose Gmsh node order TensorMesh does not support yet,
        ``quad25`` to ``quad121`` and ``wedge126`` to ``wedge550``, fail
        here with a :class:`ValueError` that says so.

        Not checked: linear cells; serendipity cells (``quad8``,
        ``hexahedron20``); the interior nodes of cells with fewer than two of
        them (``triangle10``, ``quad9``, ``pyramid14``); and a mesh that does
        not go through the constructor, such as one restored with
        :func:`torch.load`. Constructing a mesh with ``reorder=False`` runs
        the check on the connectivity as given.

        Parameters
        ----------
        raise_on_error : bool, optional
            If :obj:`True` (default), raise :class:`ValueError` when at least
            half of the cells of some element type have their edge nodes, or
            their interior nodes, out of place (the signature of a wrong
            permutation) and emit a :class:`RuntimeWarning` when only a few
            do (badly distorted cells). If :obj:`False`, only return the
            counts.

        Returns
        -------
        Dict[str, int]
            Number of violating cells per checked element type.
        """
        violations: Dict[str, int] = {}
        points = self.points.detach().cpu()
        for element_type, cells in self.cells.items():
            order = E.element_type2order.get(element_type, 1)
            if order < 2 or E.element_type2dimension[element_type] < 2:
                continue
            elem_cls = E.element_type2element(element_type)
            try:
                slots, _ = elem_cls.classify_nodes(order)
            except (NotImplementedError, AssertionError):
                continue
            if cells.shape[1] != len(slots):       # serendipity cells (quad8, hexahedron20)
                continue
            edge_slots = [(i, a, j) for i, (kind, a, j) in enumerate(slots) if kind == "edge"]
            if len(edge_slots) < 2:
                continue
            cells = cells.detach().cpu()
            verts = points[cells[:, :elem_cls.n_vertex]]                        # [E, nv, D]
            ea = elem_cls.edge[[a for _, a, _ in edge_slots]]                   # [n_es, 2]
            frac = torch.tensor([j / order for _, _, j in edge_slots], dtype=points.dtype)
            expected = verts[:, ea[:, 0]] + frac[None, :, None] * (verts[:, ea[:, 1]] - verts[:, ea[:, 0]])
            actual = points[cells[:, [i for i, _, _ in edge_slots]]]           # [E, n_es, D]
            dist = torch.cdist(actual, expected)                                # [E, n_es, n_es]
            own = dist.argmin(dim=2) == torch.arange(len(edge_slots))
            edge_bad = (~own).any(dim=1)
            inner_bad = interior_violations(points, cells, elem_cls, order)   # None: < 2 interior nodes
            n_edge = int(edge_bad.sum())
            n_inner = 0 if inner_bad is None else int(inner_bad.sum())
            n_bad = n_edge if inner_bad is None else int((edge_bad | inner_bad).sum())
            violations[element_type] = n_bad
            if n_bad == 0 or not raise_on_error:
                continue
            n = cells.shape[0]
            if 2 * n_edge >= n:
                raise ValueError(
                    f"'{element_type}' connectivity does not follow TensorMesh's node "
                    f"ordering: in {n_edge}/{n} cells the edge nodes sit at other edges' "
                    f"positions. This is what a Gmsh/VTK mesh looks like when it is "
                    f"loaded without reordering — pass reorder=True to Mesh.read / "
                    f"Mesh.from_meshio / Mesh(...), or convert the connectivity with "
                    f"{elem_cls.__name__}.reorder(cells, to_gmsh=False)."
                )
            if 2 * n_inner >= n:
                raise ValueError(interior_error(element_type, elem_cls, order, n_inner, n))
            warnings.warn(
                f"{n_bad}/{n} '{element_type}' cells have an edge node closer to "
                f"another edge's chord than to its own, or an interior node closer to "
                f"another interior node's expected position than to its own — badly "
                f"distorted cells or a partially mis-ordered connectivity; inspect the mesh.",
                RuntimeWarning, stacklevel=2,
            )
        return violations

    @property
    def default_element_type(self)->str:
        """Element type(s) of the highest-dimensional cells in the mesh.

        Methods like :meth:`elements`, :meth:`n_elements`, and the FEM
        assemblers fall back to this when no ``element_type`` is given.

        Returns
        -------
        str or List[str]
            the default element type, if the mesh is composed of mixed elements, it will return List[str],
            otherwise it will return str

        :noindex:
        """
        return self.default_eletyp

    @property
    def dtype(self)->torch.dtype:
        """Floating-point dtype of :attr:`points` (and, by convention, of every buffer in the mesh).

        Returns
        -------
        torch.dtype
            the data type of the points, e.g., torch.float32, torch.float64
        """
        return self.points.dtype

    @property
    def device(self)->torch.device:
        """Device on which the mesh tensors live.

        Returns
        -------
        torch.device
            the device of the points, e.g., torch.device("cpu"), torch.device("cuda:0")
        """
        return self.points.device

    @classmethod
    def from_meshio(cls,
                    mesh:meshio.Mesh,
                    reorder:bool=False):
        """Build a :class:`Mesh` from an in-memory ``meshio.Mesh``.

        Parameters
        ----------
        mesh: meshio.Mesh
            a meshio mesh object
        reorder: bool
            whether to convert connectivity from Gmsh/VTK ordering to
            TensorMesh internal ordering (delegates to
            :meth:`tensormesh.Element.reorder`).

        Returns
        -------
        tensormesh.Mesh
            the mesh object
        """
        return cls(mesh, reorder)
    
    @classmethod
    def read(cls, file_name:str,
             file_format:Optional[str] = None,
             reorder:bool = False):
        """Read a mesh from disk via ``meshio.read``.

        Exodus II files (``.e``, ``.exo``, ``.ex2``, ``.exii``, ``.gen``,
        ``.g`` or ``file_format="exodus"``) are read by
        :func:`tensormesh.mesh.exodus.read_exodus` instead, which keeps the
        element blocks, node sets (:attr:`point_sets`) and side sets
        (:attr:`side_sets`) and always converts the connectivity to
        TensorMesh ordering, so ``reorder`` is ignored for them. This path
        needs the ``netCDF4`` package.

        VTKHDF files (``.vtkhdf`` or ``file_format="vtkhdf"``) are read by
        :func:`tensormesh.mesh.vtkhdf.read_vtkhdf`, which gives the mesh with
        the data of the last time step and, for files written by TensorMesh,
        its sets. The connectivity is always converted to TensorMesh
        ordering, so ``reorder`` is ignored for them as well. This path needs
        the ``h5py`` package.

        Parameters
        ----------
        file_name: str
            the name of the file
        file_format: str
            the format of the file, e.g., 'msh', 'vtk', 'obj', 'exodus',
            'vtkhdf'; default is the file extension
        reorder: bool
            whether to convert connectivity from Gmsh/VTK ordering to
            TensorMesh internal ordering (delegates to
            :meth:`tensormesh.Element.reorder`).

        Returns
        -------
        tensormesh.Mesh
            the mesh object
        """
        from .exodus import is_exodus, read_exodus
        if is_exodus(file_name, file_format):
            return read_exodus(file_name)
        from .vtkhdf import is_vtkhdf, read_vtkhdf
        if is_vtkhdf(file_name, file_format):
            return read_vtkhdf(file_name)
        return cls(meshio.read(file_name, file_format), reorder)
    
    from_file = read

    @staticmethod
    def gen_rectangle(
             chara_length:float=0.1,
             order:int         = 1,
             element_type:str  ="tri",
             left:float        = 0.0, right:float  =  1.0, 
             bottom:float      = 0.0, top:float    =  1.0,
             visualize:bool=False,
             cache_path:Optional[str]=None)->'Mesh':
        """Generate a 2-D mesh of an axis-aligned rectangle.

        Delegates to :func:`~tensormesh.dataset.gen_rectangle`, which calls
        Gmsh under the hood and caches the result if ``cache_path`` is
        given.

        Parameters
        ----------
        chara_length: float, optional
            the characteristic length of the mesh,
            default: ``0.1``
        order: int, optional
            the order of the basis function,
            default: ``1``
        element_type: str, optional
            the type of the element,
            default: ``"tri"``
        left: float, optional
            the left boundary of the rectangle,
            default: ``0.0``
        right: float, optional
            the right boundary of the rectangle,
            default: ``1.0``
        bottom: float, optional
            the bottom boundary of the rectangle,
            default: ``0.0``
        top: float, optional
            the top boundary of the rectangle,
            default: ``1.0``
        visualize: bool, optional
            whether to visualize the mesh,
            default: :obj:`False`
        cache_path: str, optional
            the path to save the mesh, if :obj:`None`, it will be decided by :func:`~tensormesh.dataset.gen_rectangle`,
            default: :obj:`None`

        Returns
        -------
        tensormesh.Mesh
            the mesh object
        """
        from ..dataset import gen_rectangle
        return gen_rectangle(chara_length, order, element_type, left, right, bottom, top, visualize, cache_path)

    @staticmethod
    def gen_hollow_rectangle(
        chara_length:float=0.1,
        order:int=1,
        element_type:str="quad",
        outer_left:float=0.0, outer_right:float=1.0,
        outer_bottom:float=0.0, outer_top:float=1.0,
        inner_left:float=0.25,  inner_right:float=0.75,
        inner_bottom:float=0.25, inner_top:float=0.75,
        visualize:bool=False,
        cache_path:Optional[str]=None,
    )->'Mesh':
        """Generate a 2-D mesh of a rectangle with a rectangular hole cut out.

        Delegates to :func:`~tensormesh.dataset.gen_hollow_rectangle`.

        Parameters
        ----------
        chara_length: float, optional
            the characteristic length of the mesh,
            default: ``0.1``
        order: int, optional
            the order of the basis function,
            default: ``1``
        element_type: str, optional
            the type of the element,
            default: ``"quad"``
        outer_left: float, optional
            the left boundary of the outer rectangle,
            default: ``0.0``
        outer_right: float, optional
            the right boundary of the outer rectangle,
            default: ``1.0``
        outer_bottom: float, optional
            the bottom boundary of the outer rectangle,
            default: ``0.0``
        outer_top: float, optional
            the top boundary of the outer rectangle,
            default: ``1.0``
        inner_left: float, optional
            the left boundary of the inner rectangle,
            default: ``0.25``
        inner_right: float, optional
            the right boundary of the inner rectangle,
            default: ``0.75``
        inner_bottom: float, optional
            the bottom boundary of the inner rectangle,
            default: ``0.25``
        inner_top: float, optional
            the top boundary of the inner rectangle,
            default: ``0.75``
        visualize: bool, optional
            whether to visualize the mesh,
            default: :obj:`False`
        cache_path: str, optional
            the path to save the mesh, if :obj:`None`, it will be decided by :func:`~tensormesh.dataset.gen_hollow_rectangle`,
            default: :obj:`None`
        Returns
        -------
        tensormesh.Mesh
            the mesh object
        """

        from ..dataset import gen_hollow_rectangle
        return gen_hollow_rectangle(chara_length,
             order,
             element_type,
             outer_left, outer_right, outer_bottom, outer_top,
             inner_left,  inner_right,
             inner_bottom, inner_top,
             visualize,
             cache_path)

    @staticmethod
    def gen_circle(chara_length:float=0.1,
            order:int=1,
            element_type:str="tri",
            cx:float=0.0, cy:float=0.0, r:float=1.0,
            visualize:bool=False,
            cache_path:Optional[str]=None)->'Mesh':
        """Generate a 2-D mesh of a disk (filled circle).

        Delegates to :func:`~tensormesh.dataset.gen_circle`.

        Parameters
        ----------
        chara_length: float, optional
            the characteristic length of the mesh,
            default: ``0.1``
        order: int, optional
            the order of the basis function,
            default: ``1``
        element_type: str, optional
            the type of the element,
            default: ``"tri"``
        cx: float, optional
            the x coordinate of the center of the circle,
            default: ``0.0``
        cy: float, optional
            the y coordinate of the center of the circle,
            default: ``0.0``
        r: float, optional
            the radius of the circle,
            default: ``1.0``
        visualize: bool, optional
            whether to visualize the mesh,
            default: :obj:`False`
        cache_path: str, optional
            the path to save the mesh, if :obj:`None`, it will be decided by :func:`~tensormesh.dataset.gen_circle`,
            default: :obj:`None`
        Returns
        -------
        tensormesh.Mesh
            the mesh object
        """
        from ..dataset import gen_circle
        return gen_circle(chara_length, order, element_type, cx, cy, r, visualize, cache_path)

    @staticmethod
    def gen_hollow_circle(chara_length:float=0.1,
             order:int=1,
             element_type:str="quad",
             cx:float=0.0, cy:float=0.0,
             r_inner:float=1.0, r_outer:float=2.0,
             visualize:bool=False,
             cache_path:Optional[str]=None)->'Mesh':
        """Generate a 2-D mesh of an annulus (disk with a circular hole).

        Delegates to :func:`~tensormesh.dataset.gen_hollow_circle`.

        Parameters
        ----------
        chara_length: float, optional
            the characteristic length of the mesh,
            default: ``0.1``
        order: int, optional
            the order of the basis function,
            default: ``1``
        element_type: str, optional
            the type of the element,
            default: ``"quad"``
        cx: float, optional
            the x coordinate of the center of the circle,
            default: ``0.0``
        cy: float, optional
            the y coordinate of the center of the circle,
            default: ``0.0``
        r_inner: float, optional
            the inner radius of the circle,
            default: ``1.0``
        r_outer: float, optional
            the outer radius of the circle,
            default: ``2.0``
        visualize: bool, optional
            whether to visualize the mesh,
            default: :obj:`False`
        cache_path: str, optional
            the path to save the mesh, if :obj:`None`, it will be decided by :func:`~tensormesh.dataset.gen_hollow_circle`,
            default: :obj:`None`
        Returns
        -------
        tensormesh.Mesh
            the mesh object
        """
        from ..dataset import gen_hollow_circle
        return gen_hollow_circle(chara_length,
             order,
             element_type,
             cx, cy, r_inner, r_outer,
             visualize,
             cache_path)

    @staticmethod
    def gen_L(chara_length:float=0.1,
             order:int=1,
             element_type:str="quad",
             left:float=0.0, right:float=1.0,
             bottom:float=0.0, top:float=1.0,
             top_inner:float=0.5,
             right_inner:float=0.5,
             visualize:bool=False,
             cache_path:Optional[str]=None)->'Mesh':
        """Generate a 2-D mesh of an L-shaped domain (re-entrant corner benchmark).

        Delegates to :func:`~tensormesh.dataset.gen_L`.

        Parameters
        ----------
        chara_length: float, optional
            the characteristic length of the mesh,
            default: ``0.1``
        order: int, optional
            the order of the basis function,
            default: ``1``
        element_type: str, optional
            the type of the element,
            default: ``"quad"``
        left: float, optional
            the left boundary of the rectangle,
            default: ``0.0``
        right: float, optional
            the right boundary of the rectangle,
            default: ``1.0``
        bottom: float, optional
            the bottom boundary of the rectangle,
            default: ``0.0``
        top: float, optional
            the top boundary of the rectangle,
            default: ``1.0``
        top_inner: float, optional
            the top inner boundary of the rectangle,
            default: ``0.5``
        right_inner: float, optional
            the right inner boundary of the rectangle,
            default: ``0.5``
        visualize: bool, optional
            whether to visualize the mesh,
            default: :obj:`False`
        cache_path: str, optional
            the path to save the mesh, if :obj:`None`, it will be decided by :func:`~tensormesh.dataset.gen_L`,
            default: :obj:`None`
        Returns
        -------
        tensormesh.Mesh
            the mesh object 
        """
        from ..dataset import gen_L
        return gen_L(chara_length, order, element_type, left, right, bottom, top, top_inner, right_inner, visualize, cache_path)

    @staticmethod
    def gen_cube(chara_length:float=0.1,
             order:int=1,
             left:float=0.0, right:float=1.0,
             bottom:float=0.0, top:float=1.0,
             front:float=0.0, back:float=1.0,
             visualize:bool=False,
             cache_path:Optional[str]=None)->'Mesh':
        """Generate a 3-D mesh of an axis-aligned cuboid.

        Delegates to :func:`~tensormesh.dataset.gen_cube`.

        Parameters
        ----------
        chara_length: float, optional
            the characteristic length of the mesh,
            default: ``0.1``
        order: int, optional
            the order of the basis function,
            default: ``1``
        left: float, optional
            the left boundary of the cube,
            default: ``0.0``
        right: float, optional
            the right boundary of the cube,
            default: ``1.0``
        bottom: float, optional
            the bottom boundary of the cube,
            default: ``0.0``
        top: float, optional
            the top boundary of the cube,
            default: ``1.0``
        front: float, optional
            the front boundary of the cube,
            default: ``0.0``
        back: float, optional
            the back boundary of the cube,
            default: ``1.0``
        visualize: bool, optional
            whether to visualize the mesh,
            default: :obj:`False`
        cache_path: str, optional
            the path to save the mesh, if :obj:`None`, it will be decided by :func:`~tensormesh.dataset.gen_cube`,
            default: :obj:`None`
        Returns
        -------
        tensormesh.Mesh
            the mesh object
        """
        from ..dataset import gen_cube
        return gen_cube(chara_length, order, left, right, bottom, top, front, back, visualize, cache_path)
    
    @staticmethod
    def gen_hollow_cube(chara_length:float=0.1,
             order:int=1,
             outer_left:float=0.0, outer_right:float=1.0,
             outer_bottom:float=0.0, outer_top:float=1.0,
             outer_front:float=0.0, outer_back:float=1.0,
             inner_left:float=0.25, inner_right:float=0.75,
             inner_bottom:float=0.25, inner_top:float=0.75,
             inner_front:float=0.25, inner_back:float=0.75,
             visualize:bool=False,
             cache_path:Optional[str]=None)->'Mesh':
        """Generate a 3-D mesh of a cuboid with a cuboidal hole.

        Delegates to :func:`~tensormesh.dataset.gen_hollow_cube`.

        Parameters
        ----------
        chara_length: float, optional
            the characteristic length of the mesh,
            default: ``0.1``
        order: int, optional
            the order of the basis function,
            default: ``1``
        outer_left: float, optional
            the left boundary of the outer cube,
            default: ``0.0``
        outer_right: float, optional
            the right boundary of the outer cube,
            default: ``1.0``
        outer_bottom: float, optional
            the bottom boundary of the outer cube,
            default: ``0.0``
        outer_top: float, optional
            the top boundary of the outer cube,
            default: ``1.0``
        outer_front: float, optional
            the front boundary of the outer cube,
            default: ``0.0``
        outer_back: float, optional
            the back boundary of the outer cube,
            default: ``1.0``
        inner_left: float, optional
            the left boundary of the inner cube,
            default: ``0.25``
        inner_right: float, optional
            the right boundary of the inner cube,
            default: ``0.75``
        inner_bottom: float, optional
            the bottom boundary of the inner cube,
            default: ``0.25``
        inner_top: float, optional
            the top boundary of the inner cube,
            default: ``0.75``
        inner_front: float, optional
            the front boundary of the inner cube,
            default: ``0.25``
        inner_back: float, optional
            the back boundary of the inner cube,
            default: ``0.75``
        visualize: bool, optional
            whether to visualize the mesh,
            default: :obj:`False`
        cache_path: str, optional
            the path to save the mesh, if :obj:`None`, it will be decided by :func:`~tensormesh.dataset.gen_hollow_cube`,
            default: :obj:`None`

        Returns
        -------
        tensormesh.Mesh
            the mesh object 
        """
        from ..dataset import gen_hollow_cube
        return gen_hollow_cube(chara_length,
             order,
             outer_left, outer_right, 
             outer_bottom, outer_top,
             outer_front, outer_back,
             inner_left, inner_right,
             inner_bottom, inner_top,
             inner_front, inner_back,
             visualize,
             cache_path)
    
    @staticmethod
    def gen_sphere(chara_length:float=0.1,
                order:int=1,
                cx:float=0.0, cy:float=0.0, cz:float=0.0, r:float=1.0,
                visualize:bool=False,
                cache_path:Optional[str]=None)->'Mesh':
        """Generate a 3-D mesh of a solid ball (filled sphere).

        Delegates to :func:`~tensormesh.dataset.gen_sphere`.

        Parameters
        ----------
        chara_length: float, optional
            the characteristic length of the mesh,
            default: ``0.1``
        order: int, optional
            the order of the basis function,
            default: ``1``
        cx: float, optional
            the x coordinate of the center of the sphere,
            default: ``0.0``
        cy: float, optional
            the y coordinate of the center of the sphere,
            default: ``0.0``
        cz: float, optional
            the z coordinate of the center of the sphere,
            default: ``0.0``
        r: float, optional
            the radius of the sphere,
            default: ``1.0``
        visualize: bool, optional
            whether to visualize the mesh,
            default: :obj:`False`
        cache_path: str, optional
            the path to save the mesh, if :obj:`None`, it will be decided by :func:`~tensormesh.dataset.gen_sphere`,
            default: :obj:`None`
        Returns
        -------
        tensormesh.Mesh
            the mesh object
        """
        from ..dataset import gen_sphere
        return gen_sphere(chara_length, order, cx, cy, cz, r, visualize, cache_path)

    @staticmethod
    def gen_hollow_sphere(chara_length:float=0.1,
             order:int=1,
             cx:float=0.0, cy:float=0.0, cz:float=0.0,
             r_inner:float=1.0, r_outer:float=2.0,
             visualize:bool=False,
             cache_path:Optional[str]=None)->'Mesh':
        """Generate a 3-D mesh of a spherical shell (ball with a concentric spherical cavity).

        Delegates to :func:`~tensormesh.dataset.gen_hollow_sphere`.

        Parameters
        ----------
        chara_length: float, optional
            the characteristic length of the mesh,
            default: ``0.1``
        order: int, optional
            the order of the basis function,
            default: ``1``
        cx: float, optional
            the x coordinate of the center of the sphere,
            default: ``0.0``
        cy: float, optional
            the y coordinate of the center of the sphere,
            default: ``0.0``
        cz: float, optional
            the z coordinate of the center of the sphere,
            default: ``0.0``
        r_inner: float, optional
            the inner radius of the sphere,
            default: ``1.0``
        r_outer: float, optional
            the outer radius of the sphere,
            default: ``2.0``
        visualize: bool, optional
            whether to visualize the mesh,
            default: :obj:`False`
        cache_path: str, optional
            the path to save the mesh, if :obj:`None`, it will be decided by :func:`~tensormesh.dataset.gen_hollow_sphere`,
            default: :obj:`None`
        Returns
        -------
        tensormesh.Mesh
            the mesh object
        """
        from ..dataset import gen_hollow_sphere
        return gen_hollow_sphere(chara_length, order, cx, cy, cz, r_inner, r_outer, visualize, cache_path)

def _partition(self, num_parts=None, method='coordinate', devices=None):
    """Partition this mesh into submeshes for distributed assembly.

    Thin syntactic-sugar wrapper around
    :class:`~tensormesh.distributed.DistributedMesh` --
    ``mesh.partition(num_parts=4)`` is equivalent to
    ``DistributedMesh(mesh, num_partitions=4)``.

    **Distributed-by-default convention**

    The returned object is meant to be paired with
    :func:`~tensormesh.distributed.distributed_element_assemble_per_rank`
    inside a ``torch.distributed`` context. Each rank's assembly only
    runs on its own submesh; cross-rank halo contributions are routed via
    ``all_to_all_single``. Total cluster compute matches single-process,
    instead of every rank duplicating the full work.

    For a single-process driver (no ``init_process_group``) the same
    object works with :func:`~tensormesh.distributed.distributed_element_assemble`
    (multi-threaded one-process pseudo-distributed assembly) -- mostly
    useful for tests and small examples.

    Parameters
    ----------
    num_parts : int, optional
        Number of partitions. Default: ``torch.cuda.device_count()``,
        or 2 if no CUDA devices are available.
    method : str, optional
        Partitioning method. ``'coordinate'`` (RCB, default),
        ``'metis'`` (requires pymetis), ``'spectral'``.
    devices : list of torch.device, optional
        Device per partition. Defaults to ``cuda:0..cuda:N`` or all CPU.

    Returns
    -------
    DistributedMesh

    Examples
    --------
    Single-process driver::

        mesh = tm.Mesh.gen_rectangle(chara_length=0.1)
        dmesh = mesh.partition(num_parts=4)
        K_dist = distributed_element_assemble(LaplaceElementAssembler, dmesh)

    Multi-rank distributed (each rank does only its own submesh)::

        dist.init_process_group(backend='nccl', rank=rank, world_size=N)
        mesh = tm.Mesh.gen_rectangle(chara_length=0.1)
        dmesh = mesh.partition(num_parts=N)
        K_dist = distributed_element_assemble_per_rank(
            LaplaceElementAssembler, dmesh, rank=rank,
        )
    """
    from ..distributed import DistributedMesh
    return DistributedMesh(self, num_partitions=num_parts,
                            method=method, devices=devices)


Mesh.partition = _partition

Mesh.__autodoc__ = [i for i in dir(Mesh) if not i.startswith("_")]
