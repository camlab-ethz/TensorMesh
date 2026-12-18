r"""VTKHDF writer — static meshes, time series, partitions, quadrature-point data."""
import os
import tempfile
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union
import numpy as np
import torch

from ..mesh import Mesh
from . import _layout as L

__all__ = ["VTKHDFWriter", "write_vtkhdf"]

# Target size of one HDF5 chunk of a time-dependent array.
_CHUNK_BYTES = 4 * 1024 * 1024
_STEP_CHUNK = 1024

TensorOrByType = Union[torch.Tensor, Mapping[str, torch.Tensor]]


def _numpy_dtype(dtype) -> Optional[np.dtype]:
    if dtype is None:
        return None
    if isinstance(dtype, torch.dtype):
        dtype = torch.empty(0, dtype=dtype).numpy().dtype
    dtype = np.dtype(dtype)
    if not np.issubdtype(dtype, np.floating):
        raise ValueError(f"dtype must be a floating-point type, got {dtype}")
    return dtype


# ---------------------------------------------------------------------------
# Pieces: the partitions of the mesh, each written as one VTKHDF partition
# ---------------------------------------------------------------------------

class _Piece:
    """One partition: which points and which cells of the mesh it holds.

    ``point_ids`` / ``cell_ids[element_type]`` index into the mesh; ``None``
    stands for "all of them, in order" (the single piece of an unpartitioned
    mesh), which avoids copying every array.
    """

    def __init__(self, mesh: Mesh, point_ids: Optional[torch.Tensor],
                 cell_ids: Dict[str, Optional[torch.Tensor]]):
        self.point_ids = point_ids
        self.cell_ids = cell_ids
        self.n_points = mesh.n_points if point_ids is None else int(point_ids.numel())
        self.n_cells_by_type = {
            t: (mesh.cells[t].shape[0] if ids is None else int(ids.numel()))
            for t, ids in cell_ids.items()
        }
        self.n_cells = sum(self.n_cells_by_type.values())

    def take_points(self, array: np.ndarray) -> np.ndarray:
        return array if self.point_ids is None else array[self.point_ids.numpy()]

    def take_cells(self, element_type: str, array: np.ndarray) -> np.ndarray:
        ids = self.cell_ids[element_type]
        return array if ids is None else array[ids.numpy()]

    def cell_offset(self, element_type: str) -> int:
        """Index of the first ``element_type`` cell in this piece's cell list."""
        offset = 0
        for t, n in self.n_cells_by_type.items():
            if t == element_type:
                return offset
            offset += n
        raise KeyError(element_type)


def _match_rows(rows: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """Index in ``table`` of every row of ``rows``."""
    _, inverse = torch.unique(torch.cat([table, rows]), dim=0, return_inverse=True)
    index = torch.full((int(inverse.max()) + 1,), -1, dtype=torch.long)
    index[inverse[:table.shape[0]]] = torch.arange(table.shape[0])
    found = index[inverse[table.shape[0]:]]
    if bool((found < 0).any()):
        raise ValueError("partition: a submesh holds cells that are not cells of the mesh")
    return found


def _cell_labels(mesh: Mesh, partition) -> Dict[str, torch.Tensor]:
    """Piece label of every cell, per element type, from the ``partition`` argument."""
    cells = {t: c.detach().cpu() for t, c in mesh.cells.items()}
    top = mesh.dim2eletyp[max(mesh.dim2eletyp.keys())]
    labels: Dict[str, torch.Tensor] = {}

    submeshes = getattr(partition, "submeshes", partition)
    if isinstance(submeshes, (list, tuple)):
        # the submeshes of partition_mesh / DistributedMesh
        for t in cells:
            labels[t] = torch.full((cells[t].shape[0],), -1, dtype=torch.long)
        for p, sub in enumerate(submeshes):
            if sub is None:
                continue
            if L.GLOBAL_POINT_ID not in sub.point_data:
                raise ValueError(f"partition: submesh {p} has no point_data['{L.GLOBAL_POINT_ID}']")
            global_id = sub.point_data[L.GLOBAL_POINT_ID].detach().cpu().long()
            for t, sub_cells in sub.cells.items():
                if t not in cells:
                    raise ValueError(f"partition: submesh {p} has '{t}' cells, the mesh has none")
                labels[t][_match_rows(global_id[sub_cells.detach().cpu()], cells[t])] = p
        labels = {t: v for t, v in labels.items() if bool((v >= 0).any())}
        for t, v in labels.items():
            if bool((v < 0).any()):
                raise ValueError(f"partition: some '{t}' cells belong to no submesh")
    elif isinstance(partition, torch.Tensor):
        # one label per cell of the highest dimension, element types concatenated
        flat = partition.detach().cpu().long().reshape(-1)
        if flat.numel() != sum(cells[t].shape[0] for t in top):
            raise ValueError(
                f"partition: expected {sum(cells[t].shape[0] for t in top)} cell labels "
                f"(element types {top}), got {flat.numel()}")
        start = 0
        for t in top:
            labels[t] = flat[start:start + cells[t].shape[0]]
            start += cells[t].shape[0]
    elif isinstance(partition, Mapping):
        for t, v in partition.items():
            if t not in cells:
                raise ValueError(f"partition: no '{t}' cells in the mesh")
            v = torch.as_tensor(v).detach().cpu().long().reshape(-1)
            if v.numel() != cells[t].shape[0]:
                raise ValueError(
                    f"partition: expected {cells[t].shape[0]} labels for '{t}', got {v.numel()}")
            labels[t] = v
    else:
        raise TypeError(
            "partition must be a tensor of cell labels, a mapping from element type to "
            "cell labels, a list of submeshes or a DistributedMesh")
    missing = [t for t in top if t not in labels]
    if missing:
        raise ValueError(f"partition: no labels for the cells of type {missing}")
    if any(bool((v < 0).any()) for v in labels.values()):
        raise ValueError("partition: cell labels must be non-negative")

    # number the pieces that hold cells 0, 1, 2, ...
    used = torch.unique(torch.cat(list(labels.values())))
    labels = {t: torch.searchsorted(used, v) for t, v in labels.items()}
    n_parts = int(used.numel())

    # the remaining (lower-dimensional) cells go to the first piece that holds all their nodes
    rest = [t for t in cells if t not in labels]
    if rest:
        holds = torch.zeros(mesh.n_points, n_parts, dtype=torch.bool)
        for t, v in labels.items():
            holds[cells[t].reshape(-1), v.repeat_interleave(cells[t].shape[1])] = True
        for t in rest:
            inside = holds[cells[t]].all(dim=1)                    # [n_cell, n_parts]
            if not bool(inside.any(dim=1).all()):
                raise ValueError(
                    f"partition: a '{t}' cell is not part of any cell of one piece; "
                    f"pass its labels explicitly")
            labels[t] = inside.to(torch.uint8).argmax(dim=1)
    return {t: labels[t] for t in cells}


def _build_pieces(mesh: Mesh, partition) -> List[_Piece]:
    if partition is None:
        return [_Piece(mesh, None, {t: None for t in mesh.cells.keys()})]
    labels = _cell_labels(mesh, partition)
    n_parts = int(max(int(v.max()) for v in labels.values() if v.numel())) + 1
    pieces = []
    for p in range(n_parts):
        cell_ids = {t: torch.nonzero(v == p).reshape(-1) for t, v in labels.items()}
        nodes = [mesh.cells[t].detach().cpu()[ids].reshape(-1) for t, ids in cell_ids.items()]
        if p == 0:
            # points that belong to no cell would be in no piece: the first one takes them
            used = torch.zeros(mesh.n_points, dtype=torch.bool)
            for cells in mesh.cells.values():
                used[cells.detach().cpu().reshape(-1)] = True
            nodes.append(torch.nonzero(~used).reshape(-1))
        pieces.append(_Piece(mesh, torch.unique(torch.cat(nodes)), cell_ids))
    return pieces


def _piece_geometry(mesh: Mesh, piece: _Piece, dtype: Optional[np.dtype]):
    """``(points [n, 3], connectivity, offsets, types)`` of one piece, as VTK stores them."""
    points = piece.take_points(mesh.points.detach().cpu().numpy())
    if dtype is not None:
        points = points.astype(dtype, copy=False)
    if points.shape[1] < 3:
        points = np.concatenate(
            [points, np.zeros((points.shape[0], 3 - points.shape[1]), dtype=points.dtype)], axis=1)
    connectivity, sizes, types = [], [], []
    for element_type, cells in mesh.cells.items():
        perm = L.vtk_permutation(element_type)
        cells = cells.detach().cpu()
        if piece.cell_ids[element_type] is not None:
            cells = cells[piece.cell_ids[element_type]]
        if piece.point_ids is not None:
            cells = torch.searchsorted(piece.point_ids, cells)
        cells = cells[:, perm]
        connectivity.append(cells.reshape(-1).numpy())
        sizes.append(np.full(cells.shape[0], cells.shape[1], dtype=np.int64))
        types.append(np.full(cells.shape[0], L.vtk_cell_type(element_type), dtype=np.uint8))
    offsets = np.concatenate([[0], np.cumsum(np.concatenate(sizes))]).astype(np.int64)
    return (np.ascontiguousarray(points), np.concatenate(connectivity).astype(np.int64),
            offsets, np.concatenate(types))


# ---------------------------------------------------------------------------
# One VTKHDF UnstructuredGrid, in the group it is given
# ---------------------------------------------------------------------------

class _BlockWriter:
    """Writes one ``UnstructuredGrid`` into an HDF5 group.

    The group is ``/VTKHDF`` itself in a plain file and a child of it
    (``/VTKHDF/Mesh``, ``/VTKHDF/QuadraturePoints``) in a composite one. The
    geometry is written once; time-dependent arrays are appended step by
    step, and the offsets of the ``Steps`` group point every step at the
    same geometry.
    """

    _DATA_GROUPS = {L.POINT: "PointDataOffsets", L.CELL: "CellDataOffsets", L.FIELD: "FieldDataOffsets"}

    def __init__(self, group, temporal: bool, compression: Optional[str], compression_opts):
        self.group = group
        self.temporal = temporal
        self._filters = {}
        if compression is not None:
            self._filters = dict(compression=compression, compression_opts=compression_opts, shuffle=True)
        self.n_steps = 0
        # time-independent field data of a time series: name -> (n_component, n_tuple)
        self.static_fields: Dict[str, Tuple[int, int]] = {}

    # ---- creation ----
    def create(self, geometry: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]) -> None:
        g = self.group
        g.attrs["Version"] = np.array(L.VTKHDF_VERSION, dtype=np.int64)
        L.set_string_attribute(g, "Type", "UnstructuredGrid")
        g.create_dataset("NumberOfPoints", data=np.array([p.shape[0] for p, _, _, _ in geometry], dtype=np.int64))
        g.create_dataset("NumberOfCells", data=np.array([t.shape[0] for _, _, _, t in geometry], dtype=np.int64))
        g.create_dataset("NumberOfConnectivityIds",
                         data=np.array([c.shape[0] for _, c, _, _ in geometry], dtype=np.int64))
        for i, name in enumerate(["Points", "Connectivity", "Offsets", "Types"]):
            data = np.concatenate([piece[i] for piece in geometry])
            g.create_dataset(name, data=data, **(self._filters if data.size else {}))
        for name in (L.POINT, L.CELL, L.FIELD):
            g.create_group(name)
        if self.temporal:
            steps = g.create_group("Steps")
            steps.attrs["NSteps"] = np.int64(0)
            steps.create_dataset("Values", shape=(0,), maxshape=(None,), dtype=np.float64, chunks=(_STEP_CHUNK,))
            for name in ("PartOffsets", "NumberOfParts", "PointOffsets", "CellOffsets", "ConnectivityIdOffsets"):
                steps.create_dataset(name, shape=(0,), maxshape=(None,), dtype=np.int64, chunks=(_STEP_CHUNK,))
            for name in self._DATA_GROUPS.values():
                steps.create_group(name)
            steps.create_group("FieldDataSizes")
        self._read_sizes()

    def open(self) -> None:
        """Attach to an existing block (append mode)."""
        if self.temporal != ("Steps" in self.group):
            raise ValueError("the file is not a time series written by VTKHDFWriter")
        self._read_sizes()
        self.n_steps = int(self.group["Steps"].attrs["NSteps"])

    def _read_sizes(self) -> None:
        self.n_parts = int(self.group["NumberOfPoints"].shape[0])
        self.n_points = int(self.group["NumberOfPoints"][()].sum())
        self.n_cells = int(self.group["NumberOfCells"][()].sum())

    # ---- arrays ----
    def transient_names(self, association: str) -> List[str]:
        if not self.temporal:
            return []
        return [k for k in self.group["Steps"][self._DATA_GROUPS[association]].keys()
                if k not in self.static_fields]

    def static_names(self, association: str) -> List[str]:
        transient = set(self.transient_names(association))
        return [k for k in self.group[association].keys() if k not in transient]

    def write_static(self, association: str, name: str, array: np.ndarray,
                     attribute: Optional[str] = None) -> None:
        dataset = self.group[association].create_dataset(
            name, data=array, **(self._filters if array.size else {}))
        if attribute is not None:
            L.set_string_attribute(dataset, "Attribute", attribute)
        if association == L.FIELD and self.temporal:
            # vtkHDFReader looks every field array up in the step tables, so a
            # time-independent one gets the same offset at every step
            steps = self.group["Steps"]
            steps["FieldDataOffsets"].create_dataset(
                name, shape=(0,), maxshape=(None,), dtype=np.int64, chunks=(_STEP_CHUNK,))
            steps["FieldDataSizes"].create_dataset(
                name, shape=(0, 2), maxshape=(None, 2), dtype=np.int64, chunks=(_STEP_CHUNK, 2))
            self.static_fields[name] = self.field_size(array)

    def field_size(self, array) -> Tuple[int, int]:
        """``(n_component, n_tuple)`` of a field array, which is kept once per partition."""
        return (array.shape[1] if len(array.shape) > 1 else 1, array.shape[0] // self.n_parts)

    def delete(self, association: str, name: str) -> None:
        parents = [self.group[association]]
        if self.temporal:
            parents += [self.group["Steps"][self._DATA_GROUPS[association]], self.group["Steps/FieldDataSizes"]]
        for parent in parents:
            if name in parent:
                del parent[name]
        self.static_fields.pop(name, None)

    def check(self, association: str, name: str, array: np.ndarray) -> None:
        """Raise if ``array`` cannot follow the previous steps of the array ``name``."""
        data = self.group[association]
        if name in data and (data[name].shape[1:] != array.shape[1:] or data[name].dtype != array.dtype):
            raise ValueError(
                f"{association} '{name}': shape {array.shape[1:]} and dtype {array.dtype} differ from "
                f"the {data[name].shape[1:]} and {data[name].dtype} of the previous steps")

    def append(self, association: str, name: str, array: np.ndarray) -> None:
        """Append one step of the time-dependent array ``name``."""
        data, steps = self.group[association], self.group["Steps"]
        offsets = steps[self._DATA_GROUPS[association]]
        if name not in data:
            row_bytes = max(1, array.dtype.itemsize * int(np.prod(array.shape[1:], dtype=np.int64)))
            rows = max(1, min(max(array.shape[0], 1), _CHUNK_BYTES // row_bytes))
            data.create_dataset(name, shape=(0,) + array.shape[1:], maxshape=(None,) + array.shape[1:],
                                dtype=array.dtype, chunks=(rows,) + array.shape[1:], **self._filters)
            offsets.create_dataset(name, shape=(0,), maxshape=(None,), dtype=np.int64, chunks=(_STEP_CHUNK,))
            if association == L.FIELD:
                steps["FieldDataSizes"].create_dataset(
                    name, shape=(0, 2), maxshape=(None, 2), dtype=np.int64, chunks=(_STEP_CHUNK, 2))
        dataset = data[name]
        start = dataset.shape[0]
        dataset.resize(start + array.shape[0], axis=0)
        dataset[start:] = array
        self._append_value(offsets[name], start)
        if association == L.FIELD:
            self._append_value(steps["FieldDataSizes"][name], self.field_size(array))

    def _append_value(self, dataset, value) -> None:
        dataset.resize(self.n_steps + 1, axis=0)
        dataset[self.n_steps] = value

    def end_step(self, time: float) -> None:
        """Close the step: only now does it count (``NSteps`` is written last)."""
        steps = self.group["Steps"]
        self._append_value(steps["NumberOfParts"], self.n_parts)
        for name in ("PartOffsets", "PointOffsets", "CellOffsets", "ConnectivityIdOffsets"):
            self._append_value(steps[name], 0)       # the geometry is the same at every step
        for name, size in self.static_fields.items():
            self._append_value(steps["FieldDataOffsets"][name], 0)
            self._append_value(steps["FieldDataSizes"][name], size)
        # vtkHDFReader does not survive more time values than NSteps: keep the two together
        self._append_value(steps["Values"], time)
        self.n_steps += 1
        steps.attrs["NSteps"] = np.int64(self.n_steps)

    def truncate(self, n_steps: int) -> None:
        """Drop everything after the first ``n_steps`` steps (e.g. a step cut short by a crash)."""
        steps = self.group["Steps"]
        for association, offsets_name in self._DATA_GROUPS.items():
            data, offsets = self.group[association], steps[offsets_name]
            for name in list(offsets.keys()):
                if name in self.static_fields:
                    offsets[name].resize(n_steps, axis=0)
                    steps["FieldDataSizes"][name].resize(n_steps, axis=0)
                    continue
                if n_steps == 0 or name not in data:
                    self.delete(association, name)
                    continue
                if offsets[name].shape[0] < n_steps:
                    raise ValueError(
                        f"{association} '{name}' has {offsets[name].shape[0]} steps, the file {n_steps}: "
                        f"the file is damaged and cannot be appended to")
                if offsets[name].shape[0] > n_steps:
                    # where the cut step began
                    stop = int(offsets[name][n_steps])
                else:
                    if association == L.FIELD:
                        per_step = int(steps["FieldDataSizes"][name][n_steps - 1][1]) * self.n_parts
                    else:
                        per_step = self.n_points if association == L.POINT else self.n_cells
                    stop = int(offsets[name][n_steps - 1]) + per_step
                data[name].resize(stop, axis=0)
                offsets[name].resize(n_steps, axis=0)
                if association == L.FIELD:
                    steps["FieldDataSizes"][name].resize(n_steps, axis=0)
        for name in ("Values", "NumberOfParts", "PartOffsets", "PointOffsets", "CellOffsets",
                     "ConnectivityIdOffsets"):
            steps[name].resize(n_steps, axis=0)
        self.n_steps = n_steps
        steps.attrs["NSteps"] = np.int64(n_steps)

    def last_time(self) -> Optional[float]:
        return float(self.group["Steps/Values"][self.n_steps - 1]) if self.n_steps else None


# ---------------------------------------------------------------------------
# The writer
# ---------------------------------------------------------------------------

class VTKHDFWriter:
    r"""Write a time series on a fixed mesh to one VTKHDF file.

    The mesh is written once; every :meth:`write_step` appends the fields of
    one time step. The file opens in ParaView (and any other VTK-based tool)
    as a time series, and :class:`~tensormesh.mesh.vtkhdf.VTKHDFReader` reads
    it back, one step and one array at a time if needed — which makes it both
    a result file and a checkpoint.

    The data registered on the mesh (``point_data``, ``cell_data``,
    ``field_data``) when the first step is written is stored once, as
    time-independent arrays, unless a step array has the same name. The
    ``point_sets``, ``side_sets`` and ``cell_sets`` of the mesh are kept as
    well; VTK has no notion of them, so they live in a ``/TensorMesh`` group
    next to the ``/VTKHDF`` one.

    The step is complete once :meth:`write_step` returns: the file is flushed,
    and a run that is killed afterwards, or while it computes or writes the
    next step, leaves a file that holds the steps up to that one.
    ``mode="a"`` continues such a file, with the same ``cell_average``; it
    also removes what a step that was cut short left behind. While the writer
    is open, HDF5 locks the file: other programs (ParaView included) can open
    it only after :meth:`close`, unless ``locking=False``.

    Parameters
    ----------
    file_name : str
        Output path, usually ending in ``.vtkhdf``.
    mesh : tensormesh.Mesh
        The mesh the fields live on.
    mode : str, default="w"
        ``"w"`` creates the file (an existing one is overwritten); ``"a"``
        appends steps to an existing file written with the same mesh,
        ``partition`` and ``quadrature`` (and creates it if it is missing).
    quadrature : optional
        Needed to write ``quadrature_data``: the assembler the data belongs
        to (or its ``transformation`` mapping), which fixes the quadrature
        rule. The file then holds a second dataset, the cloud of quadrature
        points, with the data attached to its points.
    partition : optional
        Write the mesh as several pieces (VTK partitions). Either one piece
        label per cell — a tensor for the cells of the highest dimension
        (element types concatenated in mesh order) or a mapping from element
        type to labels — or the submeshes of
        ``partition_mesh`` /
        :class:`~tensormesh.distributed.DistributedMesh`. Fields are always
        passed for the whole mesh.
    dtype : torch.dtype or numpy.dtype, optional
        Store floating-point data (coordinates included) in this type, e.g.
        ``torch.float32`` to halve the size of a dataset. Default: as given.
    compression : str, optional
        HDF5 filter for the arrays; ``"gzip"`` is the one every ParaView
        build can read. Default: none.
    compression_opts : optional
        Filter options (the level, 0-9, for ``"gzip"``).
    cell_average : bool, default=False
        Also write the average over each cell of every quadrature field as
        cell data ``<name>_avg`` on the mesh, for a quick look in ParaView.
    locking : bool, default=True
        ``False`` opens the file without the HDF5 file lock, so that other
        programs can open it while the run goes on and see the steps written
        so far (reload the file in ParaView to get new ones). Nothing then
        stops a second program from writing to the file, and a reader that
        opens it at the very moment a step is flushed may fail and has to
        open it again. The environment variable ``HDF5_USE_FILE_LOCKING``,
        if set, decides instead of this argument.

    Examples
    --------
    >>> with VTKHDFWriter("run.vtkhdf", mesh, quadrature=assembler) as writer:
    ...     for t in times:
    ...         ...
    ...         writer.write_step(t, point_data={"u": u},
    ...                           quadrature_data={"sigma": sigma, "alpha": alpha})
    """

    def __init__(self, file_name: str, mesh: Mesh, mode: str = "w", *,
                 quadrature=None, partition=None, dtype=None,
                 compression: Optional[str] = None, compression_opts=None,
                 cell_average: bool = False, locking: bool = True, _temporal: bool = True):
        h5py = L.require_h5py()
        if mode not in ("w", "a"):
            raise ValueError(f"mode must be 'w' or 'a', got {mode!r}")
        self.file_name = str(file_name)
        self.mesh = mesh
        self._dtype = _numpy_dtype(dtype)
        self._cell_average = cell_average
        self._temporal = _temporal
        self._options = (_temporal, compression, compression_opts)
        self._pieces = _build_pieces(mesh, partition)
        self._quadrature = self._quadrature_rule(quadrature)
        self._names: Optional[Dict[str, List[str]]] = None    # step arrays, fixed by the first step
        self._static_written = False

        # fail before touching the file if the mesh cannot be written
        geometry = [_piece_geometry(mesh, piece, self._dtype) for piece in self._pieces]
        for kind, sets in (("point set", mesh.point_sets), ("side set", mesh.side_sets),
                           ("cell set", mesh.cell_sets)):
            for name in sets.keys():
                L.check_name(name, kind)

        append = mode == "a" and os.path.exists(self.file_name)
        self._file = h5py.File(self.file_name, "r+" if append else "w", track_order=True,
                               **({} if locking else {"locking": False}))
        try:
            if append:
                self._open(geometry)
            else:
                self._create(geometry)
        except BaseException:
            self._file.close()
            raise

    # ---- context manager ----
    def __enter__(self) -> "VTKHDFWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        """Flush and close the file."""
        if self._file is not None and self._file.id.valid:
            try:
                # a time series without a step still holds the mesh and its data
                if self._temporal and not self._static_written:
                    self._write_static()
            finally:
                self._file.close()
        self._file = None

    @property
    def n_steps(self) -> int:
        """Number of steps in the file."""
        return self._mesh_block.n_steps

    # ---- quadrature rule ----
    @staticmethod
    def _transformations(quadrature) -> Optional[Mapping]:
        if quadrature is None:
            return None
        return getattr(quadrature, "transformation", quadrature)

    def _quadrature_rule(self, quadrature) -> Optional[Dict[str, dict]]:
        """Per element type: the rule, the integration weights and the quadrature points."""
        transformations = self._transformations(quadrature)
        if transformations is None:
            return None
        self._quadrature_source = transformations
        rule = {}
        for element_type, trans in transformations.items():
            if element_type not in self.mesh.cells.keys() or not torch.equal(
                    trans.elements.detach().cpu(), self.mesh.cells[element_type].detach().cpu()):
                raise ValueError(
                    f"quadrature: the '{element_type}' cells of the assembler are not those of the mesh")
            points = trans.points.detach().cpu()
            if points.shape != self.mesh.points.shape or not torch.allclose(
                    points, self.mesh.points.detach().cpu().to(points.dtype)):
                raise ValueError("quadrature: the points of the assembler are not those of the mesh")
            weights, points = trans.quadrature
            x = torch.einsum("qb,ebd->eqd", trans.shape_val, trans.element_coords)
            rule[element_type] = dict(
                n=int(trans.n_quadrature),
                weights=weights.detach().cpu().double().numpy(),
                points=points.detach().cpu().double().numpy(),
                x=x.detach().cpu().numpy(),                       # [n_element, n_quadrature, dim]
                jxw=trans.JxW.detach().cpu().numpy(),             # [n_element, n_quadrature]
            )
        return rule

    def _cloud_geometry(self, piece: _Piece):
        x = np.concatenate([
            piece.take_cells(t, rule["x"]).reshape(-1, rule["x"].shape[-1])
            for t, rule in self._quadrature.items()])
        if self._dtype is not None:
            x = x.astype(self._dtype, copy=False)
        if x.shape[1] < 3:
            x = np.concatenate([x, np.zeros((x.shape[0], 3 - x.shape[1]), dtype=x.dtype)], axis=1)
        n = x.shape[0]
        return (np.ascontiguousarray(x), np.arange(n, dtype=np.int64), np.arange(n + 1, dtype=np.int64),
                np.full(n, L.VTK_VERTEX, dtype=np.uint8))

    # ---- file creation ----
    def _block(self, group) -> _BlockWriter:
        return _BlockWriter(group, *self._options)

    def _create(self, geometry) -> None:
        h5py = L.require_h5py()
        f = self._file
        root = f.create_group(L.ROOT, track_order=True)
        if self._quadrature is None:
            self._mesh_block = self._block(root)
            self._mesh_block.create(geometry)
            self._cloud_block = None
        else:
            root.attrs["Version"] = np.array(L.VTKHDF_VERSION, dtype=np.int64)
            L.set_string_attribute(root, "Type", "PartitionedDataSetCollection")
            assembly = root.create_group("Assembly", track_order=True)
            blocks = []
            for index, (name, block_geometry) in enumerate([
                    (L.MESH_BLOCK, geometry),
                    (L.QUADRATURE_BLOCK, [self._cloud_geometry(piece) for piece in self._pieces])]):
                group = root.create_group(name, track_order=True)
                block = self._block(group)
                block.create(block_geometry)
                group.attrs["Index"] = np.int64(index)
                assembly.create_group(name, track_order=True)[name] = h5py.SoftLink(f"/{L.ROOT}/{name}")
                blocks.append(block)
            self._mesh_block, self._cloud_block = blocks
        self._write_meta()
        if len(self._pieces) > 1:
            self._write_global_ids()
        if self._cloud_block is not None:
            self._write_cloud_arrays()
        f.flush()

    def _write_meta(self) -> None:
        h5py = L.require_h5py()
        mesh = self.mesh
        meta = self._file.create_group(L.META, track_order=True)
        meta.attrs["Version"] = np.array(L.TENSORMESH_VERSION, dtype=np.int64)
        meta.attrs["Dimension"] = np.int64(mesh.dim)
        # what the pieces of a partitioned file do not tell: the size and the
        # order of the element types of the whole mesh
        meta.attrs["NumberOfPoints"] = np.int64(mesh.n_points)
        meta.attrs.create("ElementTypes", list(mesh.cells.keys()), dtype=h5py.string_dtype())
        for name in (L.POINT, L.CELL, L.FIELD, L.QUADRATURE):
            meta.create_group(name, track_order=True)

        group = meta.create_group("PointSets", track_order=True)
        for name, points in mesh.point_sets.items():
            group.create_dataset(name, data=points.detach().cpu().numpy().astype(np.int64))
        group = meta.create_group("SideSets", track_order=True)
        for name, facets in mesh.side_sets.items():
            side_set = group.create_group(name, track_order=True)
            for element_type, pairs in facets.items():
                side_set.create_dataset(element_type, data=pairs.detach().cpu().numpy().astype(np.int64))
        group = meta.create_group("CellSets", track_order=True)
        for name, blocks in (mesh.cell_sets or {}).items():
            cell_set = group.create_group(name, track_order=True)
            cell_set.attrs["NumberOfBlocks"] = np.int64(len(blocks))
            for i, ids in enumerate(blocks):
                if ids is not None:
                    cell_set.create_dataset(str(i), data=np.asarray(ids, dtype=np.int64))

        if self._quadrature is not None:
            group = meta.create_group("Quadrature", track_order=True)
            group.attrs.create("ElementTypes", list(self._quadrature.keys()), dtype=h5py.string_dtype())
            for element_type, rule in self._quadrature.items():
                g = group.create_group(element_type)
                g.create_dataset("Points", data=rule["points"])
                g.create_dataset("Weights", data=rule["weights"])

    def _write_global_ids(self) -> None:
        point_ids = np.concatenate([piece.point_ids.numpy() for piece in self._pieces])
        cell_ids = np.concatenate([
            ids.numpy() for piece in self._pieces for ids in piece.cell_ids.values()])
        self._mesh_block.write_static(L.POINT, L.GLOBAL_POINT_ID, point_ids.astype(np.int64), "GlobalIds")
        # (not GlobalIds for VTK: the index counts per element type)
        self._mesh_block.write_static(L.CELL, L.GLOBAL_CELL_ID, cell_ids.astype(np.int64))

    def _write_cloud_arrays(self) -> None:
        cell_id = []
        for piece in self._pieces:
            for element_type, rule in self._quadrature.items():
                n_cell, n = piece.n_cells_by_type[element_type], rule["n"]
                cell_id.append(np.repeat(piece.cell_offset(element_type) + np.arange(n_cell, dtype=np.int64), n))
        self._cloud_block.write_static(L.POINT, L.QUADRATURE_CELL_ID, np.concatenate(cell_id))

    # ---- append mode ----
    def _open(self, geometry) -> None:
        f = self._file
        if L.ROOT not in f or L.META not in f:
            raise ValueError(f"{self.file_name} was not written by VTKHDFWriter")
        root = f[L.ROOT]
        composite = L.get_string_attribute(root, "Type") == "PartitionedDataSetCollection"
        if composite != (self._quadrature is not None):
            raise ValueError(
                f"{self.file_name} was written {'with' if composite else 'without'} quadrature data; "
                f"pass the same `quadrature` to append to it")
        self._mesh_block = self._block(root[L.MESH_BLOCK] if composite else root)
        self._mesh_block.open()
        self._cloud_block = None
        stored = self._mesh_block.group
        same = (
            np.array_equal(stored["NumberOfPoints"][()], [p.shape[0] for p, _, _, _ in geometry])
            and np.array_equal(stored["Types"][()], np.concatenate([t for _, _, _, t in geometry]))
            and np.array_equal(stored["Connectivity"][()], np.concatenate([c for _, c, _, _ in geometry]))
        )
        if not same:
            raise ValueError(f"{self.file_name} holds a different mesh or partition; it cannot be appended to")
        blocks = [self._mesh_block]
        if composite:
            self._cloud_block = self._block(root[L.QUADRATURE_BLOCK])
            self._cloud_block.open()
            blocks.append(self._cloud_block)
            group = f[L.META]["Quadrature"]
            for element_type, rule in self._quadrature.items():
                if element_type not in group or group[element_type]["Weights"].shape != rule["weights"].shape \
                        or not np.allclose(group[element_type]["Points"][()], rule["points"]) \
                        or not np.allclose(group[element_type]["Weights"][()], rule["weights"]):
                    raise ValueError(
                        f"{self.file_name} was written with a different quadrature rule for '{element_type}'")
        for name, group in f[L.META][L.FIELD].items():
            if group.attrs.get("Static", 0):
                for stored_name in L.stored_names(name, L.get_string_attribute(group, "Kind", "real")):
                    self._mesh_block.static_fields[stored_name] = self._mesh_block.field_size(
                        stored[L.FIELD][stored_name])
        # a run killed in the middle of a step leaves arrays longer than NSteps says
        n_steps = min(block.n_steps for block in blocks)
        for block in blocks:
            block.truncate(n_steps)
        self._static_written = True
        if n_steps:
            self._names = {
                L.POINT: self._meta_names(L.POINT, self._mesh_block),
                L.CELL: self._meta_names(L.CELL, self._mesh_block, skip_derived=True),
                L.FIELD: self._meta_names(L.FIELD, self._mesh_block),
                L.QUADRATURE: self._meta_names(L.QUADRATURE, self._cloud_block) if composite else [],
            }
        else:
            # no complete step: start again from the mesh
            for association in (L.POINT, L.CELL, L.FIELD, L.QUADRATURE):
                for name in list(f[L.META][association].keys()):
                    del f[L.META][association][name]
            for block in blocks:
                for association in (L.POINT, L.CELL, L.FIELD):
                    for name in list(block.group[association].keys()):
                        if name not in (L.GLOBAL_POINT_ID, L.GLOBAL_CELL_ID, L.QUADRATURE_CELL_ID):
                            block.delete(association, name)
            self._static_written = False
        f.flush()

    def _meta_names(self, association: str, block: _BlockWriter, skip_derived: bool = False) -> List[str]:
        """Names of the step arrays of the file, as the user passed them."""
        file_association = L.POINT if association == L.QUADRATURE else association
        transient = set(block.transient_names(file_association))
        names = []
        for name, group in self._file[L.META][association].items():
            if group.attrs.get("Static", 0) or (skip_derived and group.attrs.get("Derived", 0)):
                continue
            kind = L.get_string_attribute(group, "Kind", "real")
            if all(n in transient for n in L.stored_names(name, kind)):
                names.append(name)
        return names

    # ---- encoding ----
    def _meta(self, association: str, name: str, meta: dict,
              element_types: Optional[List[str]] = None, derived: bool = False,
              static: bool = False) -> None:
        h5py = L.require_h5py()
        parent = self._file[L.META][association]
        if name in parent:
            return
        group = parent.create_group(name)
        group.attrs["Shape"] = np.array(meta["Shape"], dtype=np.int64)
        group.attrs.create("Kind", meta["Kind"], dtype=h5py.string_dtype())
        if element_types is not None:
            group.attrs.create("ElementTypes", list(element_types), dtype=h5py.string_dtype())
        if derived:
            group.attrs["Derived"] = np.int64(1)
        if static:
            group.attrs["Static"] = np.int64(1)

    def _encode_point(self, name: str, value: torch.Tensor):
        if value.shape[0] != self.mesh.n_points:
            raise ValueError(
                f"point_data['{name}']: expected {self.mesh.n_points} rows, got {value.shape[0]}")
        arrays, meta = L.encode_array(value, self.mesh.dim, self._dtype)
        arrays = {
            name + suffix: np.concatenate([piece.take_points(a) for piece in self._pieces])
            if len(self._pieces) > 1 else a
            for suffix, a in arrays.items()}
        return arrays, meta

    def _by_type(self, what: str, name: str, value: TensorOrByType, element_types: List[str]):
        if isinstance(value, torch.Tensor):
            if len(element_types) != 1:
                raise ValueError(
                    f"{what}['{name}']: the mesh has several element types {element_types}; "
                    f"pass a dict from element type to tensor")
            value = {element_types[0]: value}
        unknown = [t for t in value.keys() if t not in self.mesh.cells.keys()]
        if unknown or not len(value):
            raise ValueError(f"{what}['{name}']: no cells of type {unknown} in the mesh")
        return value

    def _encode_cell(self, name: str, value: TensorOrByType, what: str = "cell_data"):
        top = self.mesh.dim2eletyp[max(self.mesh.dim2eletyp.keys())]
        value = self._by_type(what, name, value, list(top))
        encoded, meta = {}, None
        for element_type, tensor in value.items():
            n_cell = self.mesh.cells[element_type].shape[0]
            if tensor.shape[0] != n_cell:
                raise ValueError(
                    f"{what}['{name}']['{element_type}']: expected {n_cell} rows, got {tensor.shape[0]}")
            encoded[element_type], m = L.encode_array(tensor, self.mesh.dim, self._dtype)
            if meta is not None and m != meta:
                raise ValueError(f"{what}['{name}']: shape or dtype differs between element types")
            meta = m
        arrays = {}
        first = next(iter(encoded.values()))
        for suffix, like in first.items():
            fill = np.nan if np.issubdtype(like.dtype, np.floating) else 0
            rows = []
            for piece in self._pieces:
                for element_type in self.mesh.cells.keys():
                    if element_type in encoded:
                        if encoded[element_type][suffix].dtype != like.dtype:
                            raise ValueError(f"{what}['{name}']: dtype differs between element types")
                        rows.append(piece.take_cells(element_type, encoded[element_type][suffix]))
                    else:
                        rows.append(np.full((piece.n_cells_by_type[element_type],) + like.shape[1:],
                                            fill, dtype=like.dtype))
            arrays[name + suffix] = np.concatenate(rows) if len(rows) > 1 else rows[0]
        return arrays, meta, list(value.keys())

    def _encode_field(self, name: str, value: torch.Tensor):
        value = torch.as_tensor(value)
        shape = tuple(value.shape)
        arrays, meta = L.encode_array(value.reshape((1,) if value.dim() == 0 else shape),
                                      self.mesh.dim, self._dtype, pad=False)
        meta["Shape"] = shape
        # VTK keeps one copy of the field data per partition
        arrays = {name + suffix: np.concatenate([a] * len(self._pieces)) if len(self._pieces) > 1 else a
                  for suffix, a in arrays.items()}
        return arrays, meta

    def _encode_quadrature(self, name: str, value: Dict[str, torch.Tensor]):
        encoded, meta = {}, None
        for element_type, rule in self._quadrature.items():
            tensor = value[element_type]
            flat = tensor.reshape((tensor.shape[0] * tensor.shape[1],) + tuple(tensor.shape[2:]))
            arrays, m = L.encode_array(flat, self.mesh.dim, self._dtype)
            if meta is not None and m != meta:
                raise ValueError(f"quadrature_data['{name}']: shape or dtype differs between element types")
            meta = m
            encoded[element_type] = {
                suffix: a.reshape((tensor.shape[0], rule["n"]) + a.shape[1:]) for suffix, a in arrays.items()}
        arrays = {}
        for suffix in next(iter(encoded.values())).keys():
            rows = [
                piece.take_cells(t, encoded[t][suffix]).reshape((-1,) + encoded[t][suffix].shape[2:])
                for piece in self._pieces for t in self._quadrature.keys()]
            arrays[name + suffix] = np.concatenate(rows) if len(rows) > 1 else rows[0]
        return arrays, meta

    def _cell_averages(self, value: Dict[str, torch.Tensor]) -> Optional[Dict[str, torch.Tensor]]:
        """Average over each cell, weighted with the integration weights."""
        averages = {}
        for element_type, rule in self._quadrature.items():
            tensor = value[element_type].detach().cpu()
            if tensor.dtype == torch.bool or not (tensor.is_floating_point() or tensor.is_complex()):
                return None
            jxw = torch.from_numpy(rule["jxw"]).to(tensor.real.dtype)
            weights = (jxw / jxw.sum(dim=1, keepdim=True)).reshape(jxw.shape + (1,) * (tensor.dim() - 2))
            averages[element_type] = (tensor * weights).sum(dim=1)
        return averages

    # ---- writing ----
    def _collect(self, point_data, cell_data, field_data, quadrature_data):
        """Encode the arrays of one step (or the static arrays): block -> association -> arrays."""
        if quadrature_data and self._quadrature is None:
            raise ValueError("quadrature_data needs the `quadrature` argument of the writer")
        out = {(self._mesh_block, L.POINT): {}, (self._mesh_block, L.CELL): {}, (self._mesh_block, L.FIELD): {}}
        metas = []

        def add(block, association, arrays):
            target = out[(block, association)]
            for stored_name, array in arrays.items():
                if stored_name in target:
                    raise ValueError(
                        f"two {association} arrays would be stored as '{stored_name}' (complex arrays "
                        f"take '<name>_real' / '<name>_imag', cell averages '<name>{L.CELL_AVERAGE_SUFFIX}')")
                target[stored_name] = array

        for name, value in (point_data or {}).items():
            arrays, meta = self._encode_point(L.check_name(name), value)
            add(self._mesh_block, L.POINT, arrays)
            metas.append((L.POINT, name, meta, None, False))
        for name, value in (cell_data or {}).items():
            arrays, meta, types = self._encode_cell(L.check_name(name), value)
            add(self._mesh_block, L.CELL, arrays)
            metas.append((L.CELL, name, meta, types, False))
        for name, value in (field_data or {}).items():
            arrays, meta = self._encode_field(L.check_name(name), value)
            add(self._mesh_block, L.FIELD, arrays)
            metas.append((L.FIELD, name, meta, None, False))
        if quadrature_data:
            from ...assemble.element_assembler import normalize_quadrature_data
            out[(self._cloud_block, L.POINT)] = {}
            for name in quadrature_data.keys():
                L.check_name(name)
            normalized = normalize_quadrature_data(quadrature_data, self._quadrature_source)
            for name, value in normalized.items():
                arrays, meta = self._encode_quadrature(name, value)
                add(self._cloud_block, L.POINT, arrays)
                metas.append((L.QUADRATURE, name, meta, list(self._quadrature.keys()), False))
                average = self._cell_averages(value) if self._cell_average else None
                if average is not None:
                    arrays, meta, types = self._encode_cell(
                        name + L.CELL_AVERAGE_SUFFIX, average, "quadrature_data")
                    add(self._mesh_block, L.CELL, arrays)
                    metas.append((L.CELL, name + L.CELL_AVERAGE_SUFFIX, meta, types, True))
        return out, metas

    def _check_free(self, out) -> None:
        for (block, association), arrays in out.items():
            taken = set(block.group[association].keys())
            for name in arrays:
                if name in taken:
                    raise ValueError(
                        f"{association} '{name}' is already in the file "
                        f"(written for the mesh, or for another array of that name)")

    def _write_static(self, skip=None, quadrature_data=None) -> None:
        """Write the data registered on the mesh as time-independent arrays."""
        skip = skip or {L.POINT: [], L.CELL: [], L.FIELD: []}
        mesh = self.mesh
        cell_data = {}
        for name, by_type in mesh.cell_data.items():
            if name not in skip[L.CELL]:
                cell_data[name] = {t: v for t, v in by_type.items()}
        out, metas = self._collect(
            {k: v for k, v in mesh.point_data.items() if k not in skip[L.POINT]},
            cell_data,
            {k: v for k, v in mesh.field_data.items() if k not in skip[L.FIELD]},
            quadrature_data)
        self._check_free(out)
        for (block, association), arrays in out.items():
            for name, array in arrays.items():
                block.write_static(association, name, array)
        for meta in metas:
            self._meta(*meta, static=True)
        self._static_written = True

    def write_step(self, time: float, point_data: Optional[Mapping[str, torch.Tensor]] = None,
                   cell_data: Optional[Mapping[str, TensorOrByType]] = None,
                   field_data: Optional[Mapping[str, torch.Tensor]] = None,
                   quadrature_data: Optional[Mapping[str, TensorOrByType]] = None) -> "VTKHDFWriter":
        r"""Append one time step.

        Every step must hold the same arrays (names, shapes and dtypes) as
        the first one. All arrays are given for the whole mesh, whatever the
        ``partition``.

        Parameters
        ----------
        time : float
            Time (or load step, epoch, …) of the step; must increase.
        point_data : Mapping[str, torch.Tensor], optional
            Per-point fields of shape :math:`[|\mathcal V|, ...]`.
        cell_data : Mapping[str, torch.Tensor or Mapping[str, torch.Tensor]], optional
            Per-cell fields: ``{name: tensor}`` (meshes with one element type
            of the highest dimension) or ``{name: {element_type: tensor}}``,
            every tensor of shape :math:`[|\mathcal C|, ...]`. Cells of the
            element types that are left out get ``nan`` (``0`` for integers).
        field_data : Mapping[str, torch.Tensor], optional
            Global values (an energy, a load factor, …) of any shape.
        quadrature_data : Mapping[str, torch.Tensor or Mapping[str, torch.Tensor]], optional
            Per-quadrature-point data, as the assemblers take it:
            ``{name: tensor}`` or ``{name: {element_type: tensor}}``, every
            tensor of shape ``[n_element, n_quadrature, ...]``. Needs the
            ``quadrature`` argument of the writer.

        Returns
        -------
        VTKHDFWriter
            self
        """
        if not self._temporal:
            raise ValueError("this file holds a single mesh, not a time series")
        if self._file is None:
            raise ValueError("the writer is closed")
        time = float(time)
        last = self._mesh_block.last_time()
        if last is not None and not time > last:
            raise ValueError(f"time must increase: got {time} after {last}")
        given = {L.POINT: point_data, L.CELL: cell_data, L.FIELD: field_data, L.QUADRATURE: quadrature_data}
        names = {k: list(v.keys()) if v else [] for k, v in given.items()}
        if self._names is not None:
            for association, expected in self._names.items():
                if set(expected) != set(names[association]):
                    raise ValueError(
                        f"every step must hold the same arrays: {association} of the previous "
                        f"steps is {sorted(expected)}, got {sorted(names[association])}")
        out, metas = self._collect(point_data, cell_data, field_data, quadrature_data)
        if self._names is None:
            if not self._static_written:
                self._write_static(skip=names)
            self._check_free(out)
        # nothing is appended unless the whole step can be
        for (block, association), arrays in out.items():
            if block.n_steps and set(arrays) != set(block.transient_names(association)):
                raise ValueError(
                    f"every step must hold the same arrays: the {association} arrays of the file are "
                    f"{sorted(block.transient_names(association))}, this step would write {sorted(arrays)} "
                    f"(was the file written with another `cell_average`?)")
            for name, array in arrays.items():
                block.check(association, name, array)
        for (block, association), arrays in out.items():
            for name, array in arrays.items():
                block.append(association, name, array)
        # the data is on disk before the step tables say that it is there
        self._file.flush()
        for meta in metas:
            self._meta(*meta)
        # the mesh block is closed last: the step counts once both blocks hold it
        if self._cloud_block is not None:
            self._cloud_block.end_step(time)
        self._mesh_block.end_step(time)
        self._names = names
        self._file.flush()
        return self


def write_vtkhdf(mesh: Mesh, file_name: str, *, quadrature=None,
                 quadrature_data: Optional[Mapping[str, TensorOrByType]] = None,
                 partition=None, dtype=None, compression: Optional[str] = None,
                 compression_opts=None, cell_average: bool = False) -> None:
    r"""Write ``mesh`` and the data registered on it as a VTKHDF file.

    The ``point_data``, ``cell_data`` and ``field_data`` of the mesh are
    written as arrays ParaView shows; the ``point_sets``, ``side_sets`` and
    ``cell_sets`` are kept in a ``/TensorMesh`` group, which
    :func:`read_vtkhdf` reads back. For a time series use
    :class:`VTKHDFWriter`.

    Parameters
    ----------
    mesh : tensormesh.Mesh
        The mesh to write.
    file_name : str
        Output path, usually ending in ``.vtkhdf``.
    quadrature, quadrature_data : optional
        Per-quadrature-point data and the assembler it belongs to; see
        :class:`VTKHDFWriter`.
    partition, dtype, compression, compression_opts, cell_average : optional
        See :class:`VTKHDFWriter`.
    """
    # written next to the target and moved onto it when complete, so that a
    # failure leaves neither a half-written file nor a file of that name destroyed
    file_name = str(file_name)
    handle, temporary = tempfile.mkstemp(
        prefix=os.path.basename(file_name) + ".", suffix=".tmp", dir=os.path.dirname(file_name) or ".")
    os.close(handle)
    try:
        writer = VTKHDFWriter(temporary, mesh, "w", quadrature=quadrature, partition=partition, dtype=dtype,
                              compression=compression, compression_opts=compression_opts,
                              cell_average=cell_average, _temporal=False)
        try:
            writer._write_static(quadrature_data=quadrature_data)
        finally:
            writer._file.close()
        umask = os.umask(0)                 # mkstemp makes the file private; give it the usual mode
        os.umask(umask)
        os.chmod(temporary, 0o666 & ~umask)
        os.replace(temporary, file_name)
    except BaseException:
        if os.path.exists(temporary):
            os.remove(temporary)
        raise
