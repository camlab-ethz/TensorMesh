r"""Names, cell-type tables and array encoding shared by the VTKHDF writer and reader."""
from functools import lru_cache
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

from ... import element as E

#: File extensions recognised as VTKHDF by :meth:`tensormesh.Mesh.read` /
#: :meth:`tensormesh.Mesh.save`.
VTKHDF_EXTENSIONS = (".vtkhdf",)

# VTKHDF version written to the file: the lowest one that covers what is
# emitted (temporal unstructured grids: 2.0, PartitionedDataSetCollection:
# 2.1, groups outside /VTKHDF: 2.2). Readers accept any 2.x.
VTKHDF_VERSION = (2, 2)
# Version of the /TensorMesh group.
TENSORMESH_VERSION = (1, 0)

ROOT = "VTKHDF"
META = "TensorMesh"
MESH_BLOCK = "Mesh"
QUADRATURE_BLOCK = "QuadraturePoints"

POINT, CELL, FIELD, QUADRATURE = "PointData", "CellData", "FieldData", "QuadratureData"

# Per-piece numbering of a partitioned file: the point / cell (per element
# type) index in the unpartitioned mesh. ``orig_nid`` is the name
# :func:`tensormesh.mesh.partition.partition_mesh` uses.
GLOBAL_POINT_ID = "orig_nid"
GLOBAL_CELL_ID = "orig_eid"

# Static point array of the quadrature-point cloud: the cell of every point.
QUADRATURE_CELL_ID = "cell_id"
#: Suffix of the cell-averaged copy of a quadrature field (``cell_average=True``).
CELL_AVERAGE_SUFFIX = "_avg"

VTK_VERTEX = 1

# TensorMesh element type string -> VTK cell type.
_TENSORMESH_TO_VTK = {
    "vertex": VTK_VERTEX,
    "line": 3, "line3": 21,
    "triangle": 5, "triangle6": 22,
    "quad": 9, "quad9": 28,
    "tetra": 10, "tetra10": 24,
    "hexahedron": 12, "hexahedron27": 29,
    "wedge": 13, "wedge18": 32,
    "pyramid": 14,
}
_VTK_TO_TENSORMESH = {v: k for k, v in _TENSORMESH_TO_VTK.items()}

# Higher-order VTK nodes, in VTK order after the corners, each given by the
# (0-based) VTK corners whose centroid it sits at. From the VTK cell
# documentation; checked against vtkCell::GetParametricCoords.
_VTK_EDGE_FACE_NODES = {
    "line3": [(0, 1)],
    "triangle6": [(0, 1), (1, 2), (2, 0)],
    "quad9": [(0, 1), (1, 2), (2, 3), (3, 0), (0, 1, 2, 3)],
    "tetra10": [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)],
    "hexahedron27": [
        (0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
        (0, 3, 7, 4), (1, 2, 6, 5), (0, 1, 5, 4),   # 20-22: x-, x+, y- faces
        (3, 2, 6, 7), (0, 1, 2, 3), (4, 5, 6, 7),   # 23-25: y+, z-, z+ faces
        (0, 1, 2, 3, 4, 5, 6, 7),                   # 26: volume centroid
    ],
    "wedge18": [
        (0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5),
        (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5),
    ],
}

_TOL = 1e-8


def require_h5py():
    try:
        import h5py
    except ImportError as err:
        raise ImportError(
            "VTKHDF I/O requires the h5py package: "
            "pip install h5py  (or pip install \"tensormesh-fem[vtkhdf]\")"
        ) from err
    return h5py


def is_vtkhdf(file_name: str, file_format: Optional[str] = None) -> bool:
    """Whether ``file_name`` / ``file_format`` designates a VTKHDF file."""
    if file_format is not None:
        return file_format.lower() in ("vtkhdf", "vtkhdf5")
    return str(file_name).lower().endswith(VTKHDF_EXTENSIONS)


def check_name(name: str, what: str = "array") -> str:
    """Raise if ``name`` cannot name a VTKHDF array (the format forbids ``/`` and ``.``)."""
    if not isinstance(name, str) or not name or "/" in name or "." in name:
        raise ValueError(
            f"{what} name {name!r} cannot be written to a VTKHDF file: "
            f"names must be non-empty strings without '/' or '.'"
        )
    return name


def vtk_cell_type(element_type: str) -> int:
    """VTK cell type of a TensorMesh element type."""
    if element_type not in _TENSORMESH_TO_VTK:
        order = E.element_type2order.get(element_type)
        reason = (
            "elements of order >= 3 (VTK Lagrange cells) are not supported yet"
            if order is not None and order >= 3 else "VTK has no cell type for it"
        )
        raise NotImplementedError(
            f"element type '{element_type}' cannot be written to a VTKHDF file: {reason}"
        )
    return _TENSORMESH_TO_VTK[element_type]


def tensormesh_element_type(vtk_type: int) -> str:
    """TensorMesh element type of a VTK cell type."""
    if vtk_type not in _VTK_TO_TENSORMESH:
        raise NotImplementedError(
            f"VTK cell type {vtk_type} is not supported (supported: "
            f"{sorted(_VTK_TO_TENSORMESH)}; polyhedra and Lagrange cells of order >= 3 are not)"
        )
    return _VTK_TO_TENSORMESH[vtk_type]


def _shape(element_type: str) -> str:
    """Linear element type string of the shape of ``element_type``."""
    return {
        E.Line: "line", E.Triangle: "triangle", E.Quadrilateral: "quad",
        E.Tetrahedron: "tetra", E.Hexahedron: "hexahedron", E.Prism: "wedge",
        E.Pyramid: "pyramid",
    }[E.element_type2element(element_type)]


@lru_cache(maxsize=None)
def _reference_nodes(element_type: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reference coordinates of the VTK nodes and of the TensorMesh nodes.

    Returns ``(vtk_ref [n, D], tensormesh_ref [n, D])``, both in float64.
    """
    if _shape(element_type) == "line":
        # TensorMesh's line ordering is the Gmsh one: both ends, then the
        # interior nodes — identical to VTK for order <= 2.
        n = E.element_type2order[element_type] + 1
        ref = torch.tensor([[0.0], [1.0]] + [[0.5]] * (n - 2), dtype=torch.float64)
        return ref, ref
    element = E.element_type2element(element_type)
    order = E.element_type2order[element_type]
    linear = element.get_basis(1, torch.float64)                   # [n_vertex, D]
    n_vertex = linear.shape[0]
    # VTK numbers the corners like Gmsh; reorder() maps them to TensorMesh.
    internal_to_vtk = element.get_gmsh_permutation(n_vertex)
    corners = torch.empty_like(linear)
    corners[internal_to_vtk] = linear
    extra = [corners[list(c)].mean(0) for c in _VTK_EDGE_FACE_NODES.get(element_type, [])]
    vtk_ref = torch.cat([corners] + [x[None] for x in extra]) if extra else corners
    return vtk_ref, element.get_basis(order, torch.float64)


@lru_cache(maxsize=None)
def vtk_permutation(element_type: str) -> torch.Tensor:
    """``perm`` such that ``vtk_conn = tensormesh_conn[:, perm]``.

    Found geometrically, by matching the VTK reference nodes to the
    TensorMesh ones, so it does not depend on TensorMesh's node numbering.
    """
    vtk_cell_type(element_type)
    if element_type == "vertex":
        return torch.zeros(1, dtype=torch.long)
    vtk_ref, tensormesh_ref = _reference_nodes(element_type)
    assert vtk_ref.shape == tensormesh_ref.shape, \
        f"VTK and TensorMesh reference elements of '{element_type}' differ in size"
    dist = torch.cdist(vtk_ref, tensormesh_ref)
    perm = dist.argmin(dim=1)
    assert bool((dist.min(dim=1).values < _TOL).all()) and perm.unique().numel() == perm.numel(), \
        f"VTK and TensorMesh reference nodes of '{element_type}' do not match"
    return perm


def set_string_attribute(obj, name: str, value: str) -> None:
    """Write ``value`` as the fixed-length ASCII string attribute VTK expects.

    ``vtkHDFReader`` rejects the variable-length UTF-8 strings h5py writes by
    default.
    """
    h5py = require_h5py()
    data = value.encode("ascii")
    # the type vtkHDFWriter itself uses: as long as the string, without a
    # terminator. Written with the same memory type, so that HDF5 does not
    # convert (and cut the last character off to make room for one).
    type_id = h5py.h5t.C_S1.copy()
    type_id.set_size(len(data))
    type_id.set_strpad(h5py.h5t.STR_NULLTERM)
    if name in obj.attrs:
        del obj.attrs[name]
    attribute = h5py.h5a.create(obj.id, name.encode("ascii"), type_id, h5py.h5s.create(h5py.h5s.SCALAR))
    attribute.write(np.array(data, dtype=f"S{len(data)}"), mtype=type_id)


def get_string_attribute(obj, name: str, default: Optional[str] = None) -> Optional[str]:
    """Read a string attribute, whatever its HDF5 string type."""
    if name not in obj.attrs:
        return default
    value = obj.attrs[name]
    if isinstance(value, np.ndarray):
        value = value.reshape(-1)[0] if value.size else b""
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    return str(value).rstrip("\x00")


# ---------------------------------------------------------------------------
# Arrays: a tensor [n, ...] <-> the [n] / [n, n_component] arrays of the file
# ---------------------------------------------------------------------------

def _padded_shape(shape: Tuple[int, ...], dim: int) -> Tuple[int, ...]:
    """Trailing shape as stored: 2-D vectors and 2x2 tensors are padded to 3-D,
    which is what ParaView needs to treat them as vectors and tensors."""
    if dim == 2 and shape in ((2,), (2, 2)):
        return (3,) * len(shape)
    return shape


def encode_array(value: torch.Tensor, dim: int, dtype: Optional[np.dtype] = None,
                 pad: bool = True) -> Tuple[Dict[str, np.ndarray], Dict[str, object]]:
    """Turn a tensor of shape ``[n, ...]`` into the arrays written to the file.

    Returns ``(arrays, meta)``: ``arrays`` maps a name suffix (``""``, or
    ``"_real"`` / ``"_imag"`` for a complex tensor) to an array of shape
    ``[n]`` or ``[n, n_component]``; ``meta`` holds what :func:`decode_array`
    needs to restore the tensor (its trailing shape and its kind).

    Boolean tensors are stored as ``uint8``. ``dtype`` casts floating-point
    data (e.g. to ``float32``); integers are kept.
    """
    value = value.detach().cpu()
    shape = tuple(value.shape[1:])
    meta = {"Shape": shape, "Kind": "real"}
    if value.is_complex():
        meta["Kind"] = "complex"
        parts = {"_real": value.real, "_imag": value.imag}
    elif value.dtype == torch.bool:
        meta["Kind"] = "bool"
        parts = {"": value.to(torch.uint8)}
    else:
        parts = {"": value}
    stored = _padded_shape(shape, dim) if pad else shape
    arrays = {}
    for suffix, part in parts.items():
        array = part.numpy()
        if stored != shape:
            padded = np.zeros((array.shape[0],) + stored, dtype=array.dtype)
            padded[(slice(None),) + tuple(slice(0, s) for s in shape)] = array
            array = padded
        if dtype is not None and np.issubdtype(array.dtype, np.floating):
            array = array.astype(dtype, copy=False)
        if len(stored) > 1:
            array = array.reshape(array.shape[0], -1)
        arrays[suffix] = np.ascontiguousarray(array)
    return arrays, meta


def stored_names(name: str, kind: str) -> List[str]:
    """Names of the file arrays that hold the tensor ``name`` of kind ``kind``."""
    return [name + "_real", name + "_imag"] if kind == "complex" else [name]


def decode_array(arrays: List[np.ndarray], shape: Optional[Tuple[int, ...]], kind: str,
                 dim: int, pad: bool = True) -> torch.Tensor:
    """Inverse of :func:`encode_array`; ``arrays`` follow :func:`stored_names`.

    ``shape=None`` (an array without TensorMesh metadata) keeps the stored shape.
    """
    out = []
    for array in arrays:
        tensor = torch.from_numpy(np.ascontiguousarray(array))
        if shape is not None:
            stored = _padded_shape(shape, dim) if pad else shape
            tensor = tensor.reshape((tensor.shape[0],) + stored)
            if stored != shape:
                tensor = tensor[(slice(None),) + tuple(slice(0, s) for s in shape)]
        out.append(tensor)
    if kind == "complex":
        return torch.complex(out[0], out[1])
    if kind == "bool":
        return out[0].bool()
    return out[0]
