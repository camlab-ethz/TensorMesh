r"""VTKHDF reader — the files of :mod:`~tensormesh.mesh.vtkhdf.writer` and plain VTK ones."""
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import torch
import meshio

from ...nn import BufferDict
from ..mesh import Mesh
from . import _layout as L

__all__ = ["VTKHDFReader", "read_vtkhdf"]

_INTERNAL = {L.POINT: (L.GLOBAL_POINT_ID,), L.CELL: (L.GLOBAL_CELL_ID,), L.FIELD: ()}


class _BlockReader:
    """Reads one ``UnstructuredGrid`` from the HDF5 group that holds it.

    Follows the offsets of the ``Steps`` group, so it reads files whose
    geometry is written once (ours) as well as files that repeat or change
    it from step to step (VTK's own writer).
    """

    _OFFSETS = {L.POINT: ("PointDataOffsets", "PointOffsets"), L.CELL: ("CellDataOffsets", "CellOffsets")}

    def __init__(self, group, name: str):
        kind = L.get_string_attribute(group, "Type")
        if kind != "UnstructuredGrid":
            raise NotImplementedError(
                f"{name}: VTKHDF data of type '{kind}' is not supported, only UnstructuredGrid")
        version = np.asarray(group.attrs.get("Version", (1, 0))).reshape(-1)
        if int(version[0]) > L.VTKHDF_VERSION[0]:
            raise NotImplementedError(f"{name}: VTKHDF version {tuple(int(v) for v in version)} is not supported")
        self.group = group
        self.steps = group["Steps"] if "Steps" in group else None
        self.n_steps = int(self.steps.attrs["NSteps"]) if self.steps is not None else 0

    @property
    def times(self) -> np.ndarray:
        if self.steps is None:
            return np.zeros(0)
        return np.asarray(self.steps["Values"][:self.n_steps], dtype=np.float64)

    def _step_value(self, name: str, step: Optional[int], default: int = 0) -> int:
        if self.steps is None or step is None or name not in self.steps:
            return default
        return int(np.asarray(self.steps[name][step]).reshape(-1)[0])

    def parts(self, step: Optional[int]) -> Tuple[int, int]:
        """``(first part, number of parts)`` of a step."""
        n_total = int(self.group["NumberOfPoints"].shape[0])
        if self.steps is None or step is None:
            return 0, n_total
        first = self._step_value("PartOffsets", step)
        if "NumberOfParts" in self.steps:
            return first, self._step_value("NumberOfParts", step)
        offsets = np.asarray(self.steps["PartOffsets"][:self.n_steps]) if "PartOffsets" in self.steps else [0]
        if len(set(int(o) for o in offsets)) == 1:
            return first, n_total - first
        return first, n_total // self.n_steps

    def sizes(self, step: Optional[int]) -> Tuple[np.ndarray, np.ndarray]:
        """Number of points and of cells of every part of a step."""
        first, n = self.parts(step)
        return (np.asarray(self.group["NumberOfPoints"][first:first + n], dtype=np.int64),
                np.asarray(self.group["NumberOfCells"][first:first + n], dtype=np.int64))

    def geometry_key(self, step: Optional[int]) -> tuple:
        return self.parts(step) + tuple(
            self._step_value(k, step) for k in ("PointOffsets", "CellOffsets", "ConnectivityIdOffsets"))

    def geometry(self, step: Optional[int]) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """``(points, connectivity, offsets, types)`` of every part of a step."""
        g = self.group
        first, n = self.parts(step)
        n_points, n_cells = self.sizes(step)
        n_conn = np.asarray(g["NumberOfConnectivityIds"][first:first + n], dtype=np.int64)
        point = self._step_value("PointOffsets", step)
        cell = self._step_value("CellOffsets", step)
        conn = self._step_value("ConnectivityIdOffsets", step)
        # every part holds one more offset than it has cells
        offset = cell + first
        out = []
        for j in range(n):
            out.append((
                np.asarray(g["Points"][point:point + n_points[j]]),
                np.asarray(g["Connectivity"][conn:conn + n_conn[j]], dtype=np.int64),
                np.asarray(g["Offsets"][offset:offset + n_cells[j] + 1], dtype=np.int64),
                np.asarray(g["Types"][cell:cell + n_cells[j]]),
            ))
            point, cell, conn, offset = point + n_points[j], cell + n_cells[j], conn + n_conn[j], offset + n_cells[j] + 1
        return out

    def names(self, association: str) -> List[str]:
        return list(self.group[association].keys()) if association in self.group else []

    def is_transient(self, association: str, name: str) -> bool:
        if self.steps is None:
            return False
        group = {L.POINT: "PointDataOffsets", L.CELL: "CellDataOffsets", L.FIELD: "FieldDataOffsets"}[association]
        return group in self.steps and name in self.steps[group]

    def read(self, association: str, name: str, step: Optional[int]) -> np.ndarray:
        """The rows of a point or cell array for all parts of a step."""
        dataset = self.group[association][name]
        specific, geometric = self._OFFSETS[association]
        n = int(self.sizes(step)[0 if association == L.POINT else 1].sum())
        if self.steps is not None and step is not None and specific in self.steps \
                and name in self.steps[specific]:
            start = int(self.steps[specific][name][step])
        else:
            start = self._step_value(geometric, step)
        return np.asarray(dataset[start:start + n])

    def read_field(self, name: str, step: Optional[int], n_rows: Optional[int] = None) -> np.ndarray:
        """A field-data array at a step (its first copy, if it is kept per partition)."""
        dataset = self.group[L.FIELD][name]
        start = 0
        if self.is_transient(L.FIELD, name) and step is not None:
            start = int(self.steps["FieldDataOffsets"][name][step])
            if n_rows is None and "FieldDataSizes" in self.steps and name in self.steps["FieldDataSizes"]:
                n_rows = int(self.steps["FieldDataSizes"][name][step][1])
        if n_rows is None:
            return np.asarray(dataset[start:])
        return np.asarray(dataset[start:start + n_rows])


class _Topology:
    """The mesh of a step, assembled from the parts of the file.

    Converts the VTK cells to TensorMesh element types and node ordering,
    merges the parts into one mesh, and keeps the maps that bring the rows of
    a file array into the order of that mesh.
    """

    def __init__(self, geometry, point_ids: Optional[List[np.ndarray]] = None,
                 cell_ids: Optional[List[np.ndarray]] = None,
                 element_types: Optional[List[str]] = None, n_points: Optional[int] = None):
        pieces = [self._convert(*g) for g in geometry]
        # in the order of the whole mesh if the file tells it, else as the types appear
        self.element_types: List[str] = []
        present = [t for _, cells in pieces for t in cells]
        for t in list(element_types or []) + present:
            if t in present and t not in self.element_types:
                self.element_types.append(t)
        self.n_cells_file = [int(g[3].shape[0]) for g in geometry]

        if point_ids is None:
            starts = np.concatenate([[0], np.cumsum([p.shape[0] for p, _ in pieces])])
            point_ids = [starts[j] + np.arange(p.shape[0], dtype=np.int64) for j, (p, _) in enumerate(pieces)]
            self.n_points = int(starts[-1])
        else:
            self.n_points = int(max((int(i.max()) for i in point_ids if i.size), default=-1)) + 1
            if n_points is not None:
                self.n_points = max(self.n_points, n_points)
        dtype = pieces[0][0].dtype if pieces else np.float64
        self.points = np.zeros((self.n_points, 3), dtype=dtype)
        for (points, _), ids in zip(pieces, point_ids):
            self.points[ids] = points
        self.point_map = np.concatenate(point_ids) if len(pieces) > 1 else None

        self.cells: Dict[str, np.ndarray] = {}
        self.cell_rows: Dict[str, np.ndarray] = {}      # element type -> rows of a file cell array
        self.cell_dest: Dict[str, np.ndarray] = {}      # element type -> where those rows go
        self.piece_dest: List[Dict[str, np.ndarray]] = [dict() for _ in pieces]
        row_start = np.concatenate([[0], np.cumsum(self.n_cells_file)])
        for t in self.element_types:
            rows, dest, conn, count = [], [], [], 0
            for j, (_, cells) in enumerate(pieces):
                if t not in cells:
                    continue
                index, local = cells[t]
                d = cell_ids[j][index] if cell_ids is not None else count + np.arange(index.shape[0], dtype=np.int64)
                count += index.shape[0]
                rows.append(row_start[j] + index)
                dest.append(d)
                conn.append(point_ids[j][local])
                self.piece_dest[j][t] = d
            dest = np.concatenate(dest)
            if cell_ids is not None and (dest.size and int(dest.max()) + 1 != dest.size):
                raise ValueError(f"the pieces of the file do not hold every '{t}' cell exactly once")
            merged = np.zeros((dest.size, conn[0].shape[1]), dtype=np.int64)
            merged[dest] = np.concatenate(conn)
            self.cells[t], self.cell_rows[t], self.cell_dest[t] = merged, np.concatenate(rows), dest

    @staticmethod
    def _convert(points, connectivity, offsets, types):
        """Cells of one part by TensorMesh element type: ``{type: (cell index, connectivity)}``."""
        cells = {}
        codes, first = np.unique(types, return_index=True)
        for code in codes[np.argsort(first)]:
            element_type = L.tensormesh_element_type(int(code))
            perm = L.vtk_permutation(element_type).numpy()
            index = np.nonzero(types == code)[0]
            if bool(((offsets[index + 1] - offsets[index]) != perm.shape[0]).any()):
                raise ValueError(f"VTK cells of type {int(code)} do not all have {perm.shape[0]} nodes")
            vtk = connectivity[offsets[index][:, None] + np.arange(perm.shape[0])]
            cells[element_type] = (index, vtk[:, np.argsort(perm)])
        return points, cells

    def point_rows(self, rows: np.ndarray) -> np.ndarray:
        if self.point_map is None:
            return rows
        out = np.zeros((self.n_points,) + rows.shape[1:], dtype=rows.dtype)
        out[self.point_map] = rows
        return out

    def cell_rows_of(self, element_type: str, rows: np.ndarray) -> np.ndarray:
        out = np.zeros((self.cell_dest[element_type].size,) + rows.shape[1:], dtype=rows.dtype)
        out[self.cell_dest[element_type]] = rows[self.cell_rows[element_type]]
        return out

    def quadrature_rows(self, rows: np.ndarray, n_quadrature: Dict[str, int]) -> Dict[str, np.ndarray]:
        """Rows of a quadrature-cloud array -> ``{element type: [n_element, n_quadrature, ...]}``."""
        out = {t: np.zeros((self.cells[t].shape[0], n) + rows.shape[1:], dtype=rows.dtype)
               for t, n in n_quadrature.items()}
        start = 0
        for piece in self.piece_dest:
            for t, n in n_quadrature.items():
                dest = piece.get(t, np.zeros(0, dtype=np.int64))
                stop = start + dest.size * n
                out[t][dest] = rows[start:stop].reshape((dest.size, n) + rows.shape[1:])
                start = stop
        if start != rows.shape[0]:
            raise ValueError("the quadrature data of the file does not match its mesh")
        return out


class VTKHDFReader:
    r"""Read a VTKHDF file: the mesh, and its arrays one step at a time.

    Reads the files of :class:`~tensormesh.mesh.vtkhdf.VTKHDFWriter` and
    :func:`~tensormesh.mesh.vtkhdf.write_vtkhdf` completely — time steps,
    partitions (merged back into one mesh), quadrature-point data and the
    sets of the mesh — and the ``UnstructuredGrid`` files of VTK and
    ParaView, as far as their cells are of a supported type.

    Nothing but the step table is read when the file is opened; every access
    reads just the rows it needs, so single steps and single arrays of a
    large time series are cheap to get, e.g. in a ``torch.utils.data.Dataset``.

    Steps are indexed like a list (``-1`` is the last one). A file without
    time steps has ``n_steps == 0`` and ignores the ``step`` arguments.

    Parameters
    ----------
    file_name : str
        Path of the file.
    merge : bool, default=True
        Merge the pieces of a partitioned file into one mesh. Files written
        by TensorMesh give back the original mesh and numbering; in other
        files the points on the piece interfaces stay duplicated.
    block : str, optional
        Name of the block to read from a composite file that was not written
        by TensorMesh.

    Examples
    --------
    >>> with VTKHDFReader("run.vtkhdf") as reader:
    ...     reader.times                              # tensor of the step times
    ...     u = reader.point_data("u", step=-1)       # one array of one step
    ...     state = reader.quadrature_data(step=-1)   # {name: {element_type: tensor}}
    ...     mesh = reader.read_step(-1)               # the mesh with all the data of a step
    """

    def __init__(self, file_name: str, merge: bool = True, block: Optional[str] = None):
        h5py = L.require_h5py()
        self.file_name = str(file_name)
        self._merge = merge
        self._file = h5py.File(self.file_name, "r")
        try:
            self._open(block)
        except BaseException:
            self._file.close()
            raise

    def _open(self, block: Optional[str]) -> None:
        f = self._file
        if L.ROOT not in f:
            raise ValueError(f"{self.file_name} is not a VTKHDF file (no /{L.ROOT} group)")
        root = f[L.ROOT]
        self._meta = f[L.META] if L.META in f else None
        kind = L.get_string_attribute(root, "Type")
        self._cloud: Optional[_BlockReader] = None
        if kind in ("PartitionedDataSetCollection", "MultiBlockDataSet"):
            blocks = [k for k in root.keys() if k != "Assembly" and "Type" in root[k].attrs]
            if block is None:
                if L.MESH_BLOCK in blocks and self._meta is not None:
                    block = L.MESH_BLOCK
                elif len(blocks) == 1:
                    block = blocks[0]
                else:
                    raise NotImplementedError(
                        f"{self.file_name} is a composite file with the blocks {blocks}; "
                        f"choose one with the `block` argument")
            if block not in blocks:
                raise ValueError(f"{self.file_name} has no block '{block}' (blocks: {blocks})")
            self._block = _BlockReader(root[block], f"{self.file_name}:{block}")
            if self._meta is not None and "Quadrature" in self._meta and L.QUADRATURE_BLOCK in blocks:
                self._cloud = _BlockReader(root[L.QUADRATURE_BLOCK], f"{self.file_name}:{L.QUADRATURE_BLOCK}")
        else:
            self._block = _BlockReader(root, self.file_name)
        self._n_steps = self._block.n_steps if self._cloud is None \
            else min(self._block.n_steps, self._cloud.n_steps)
        self._topology_cache: Optional[Tuple[tuple, _Topology]] = None
        self._static_mesh: Optional[Mesh] = None

    # ---- context manager ----
    def __enter__(self) -> "VTKHDFReader":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        """Close the file."""
        if self._file is not None and self._file.id.valid:
            self._file.close()
        self._file = None

    def __len__(self) -> int:
        return self._n_steps

    def _check_open(self) -> None:
        if self._file is None:
            raise ValueError("the reader is closed")

    # ---- steps ----
    @property
    def n_steps(self) -> int:
        """Number of time steps (``0`` for a file that holds a single mesh)."""
        return self._n_steps

    @property
    def times(self) -> torch.Tensor:
        """Times of the steps, a float64 tensor of shape ``[n_steps]``."""
        self._check_open()
        return torch.from_numpy(self._block.times[:self._n_steps].copy())

    @property
    def n_pieces(self) -> int:
        """Number of pieces (VTK partitions) the mesh is stored in."""
        return self._block.parts(self._step(0))[1]

    def _step(self, step: Optional[int]) -> Optional[int]:
        if self._file is None:
            raise ValueError("the reader is closed")
        if self._n_steps == 0:
            return None
        step = -1 if step is None else int(step)
        if not -self._n_steps <= step < self._n_steps:
            raise IndexError(f"step {step} is out of range for a file with {self._n_steps} steps")
        return step % self._n_steps

    # ---- catalog of the arrays ----
    def _catalog(self, association: str) -> Dict[str, dict]:
        """Arrays by the name they were written under: how they are stored."""
        if self._file is None:
            raise ValueError("the reader is closed")
        block = self._cloud if association == L.QUADRATURE else self._block
        file_association = L.POINT if association == L.QUADRATURE else association
        if block is None:
            return {}
        stored = block.names(file_association)
        catalog, covered = {}, set()
        if self._meta is not None and association in self._meta:
            for name, group in self._meta[association].items():
                kind = L.get_string_attribute(group, "Kind", "real")
                names = L.stored_names(name, kind)
                if not all(n in stored for n in names):
                    continue
                types = group.attrs.get("ElementTypes")
                catalog[name] = dict(
                    stored=names, kind=kind,
                    shape=tuple(int(s) for s in np.asarray(group.attrs["Shape"]).reshape(-1)),
                    element_types=None if types is None else [
                        t.decode() if isinstance(t, bytes) else str(t) for t in np.asarray(types).reshape(-1)],
                    derived=bool(group.attrs.get("Derived", 0)),
                    static=bool(group.attrs.get("Static", 0)),
                )
                covered.update(names)
        if association != L.QUADRATURE:
            for name in stored:
                if name in covered or name in _INTERNAL[association]:
                    continue
                # arrays without TensorMesh metadata: masks follow the naming rule of Mesh
                kind = "bool" if name.startswith("is_") or name.endswith("_mask") else "real"
                catalog[name] = dict(stored=[name], kind=kind, shape=None, element_types=None,
                                     derived=False, static=False)
        for entry in catalog.values():
            entry["transient"] = not entry["static"] and block.is_transient(file_association, entry["stored"][0])
        if block.steps is not None and self._n_steps == 0:
            # a time series without a complete step: what a cut first step left is not data
            catalog = {k: v for k, v in catalog.items() if not v["transient"]}
        return catalog

    @property
    def point_data_names(self) -> List[str]:
        """Names of the per-point arrays."""
        return list(self._catalog(L.POINT))

    @property
    def cell_data_names(self) -> List[str]:
        """Names of the per-cell arrays."""
        return list(self._catalog(L.CELL))

    @property
    def field_data_names(self) -> List[str]:
        """Names of the global arrays."""
        return list(self._catalog(L.FIELD))

    @property
    def quadrature_data_names(self) -> List[str]:
        """Names of the per-quadrature-point arrays."""
        return list(self._catalog(L.QUADRATURE))

    def _entry(self, association: str, name: str) -> dict:
        catalog = self._catalog(association)
        if name not in catalog:
            raise KeyError(f"{self.file_name} has no {association} '{name}' (it has {list(catalog)})")
        return catalog[name]

    # ---- geometry ----
    @property
    def _dim(self) -> int:
        if self._meta is not None and "Dimension" in self._meta.attrs:
            return int(self._meta.attrs["Dimension"])
        return self._topology(self._step(0)).dim

    def _element_types(self) -> Optional[List[str]]:
        """Element types in the order of the mesh that was written, if the file tells."""
        if self._meta is None or "ElementTypes" not in self._meta.attrs:
            return None
        return [t.decode() if isinstance(t, bytes) else str(t)
                for t in np.asarray(self._meta.attrs["ElementTypes"]).reshape(-1)]

    def _topology(self, step: Optional[int]) -> _Topology:
        key = self._block.geometry_key(step)
        if self._topology_cache is not None and self._topology_cache[0] == key:
            return self._topology_cache[1]
        geometry = self._block.geometry(step)
        point_ids = cell_ids = None
        if self._merge and len(geometry) > 1 and L.GLOBAL_POINT_ID in self._block.names(L.POINT) \
                and L.GLOBAL_CELL_ID in self._block.names(L.CELL):
            n_points, n_cells = self._block.sizes(step)
            ids = self._block.read(L.POINT, L.GLOBAL_POINT_ID, step).astype(np.int64)
            point_ids = np.split(ids, np.cumsum(n_points)[:-1])
            ids = self._block.read(L.CELL, L.GLOBAL_CELL_ID, step).astype(np.int64)
            cell_ids = np.split(ids, np.cumsum(n_cells)[:-1])
        n_points = None
        if self._meta is not None and point_ids is not None and "NumberOfPoints" in self._meta.attrs:
            n_points = int(self._meta.attrs["NumberOfPoints"])
        topology = _Topology(geometry, point_ids, cell_ids, self._element_types(), n_points)
        from ... import element as E
        topology.dim = max([E.element_type2dimension[t] for t in topology.element_types], default=0)
        self._topology_cache = (key, topology)
        return topology

    # ---- arrays ----
    def _decode(self, arrays: List[np.ndarray], entry: dict, pad: bool = True) -> torch.Tensor:
        return L.decode_array(arrays, entry["shape"], entry["kind"], self._dim, pad)

    def point_data(self, name: str, step: Optional[int] = -1) -> torch.Tensor:
        """A per-point array at a step, of shape ``[n_points, ...]``."""
        step = self._step(step)
        entry, topology = self._entry(L.POINT, name), self._topology(step)
        return self._decode([topology.point_rows(self._block.read(L.POINT, n, step)) for n in entry["stored"]], entry)

    def cell_data(self, name: str, step: Optional[int] = -1) -> Dict[str, torch.Tensor]:
        """A per-cell array at a step: ``{element_type: tensor [n_cells, ...]}``."""
        step = self._step(step)
        entry, topology = self._entry(L.CELL, name), self._topology(step)
        rows = [self._block.read(L.CELL, n, step) for n in entry["stored"]]
        types = entry["element_types"] or topology.element_types
        return {t: self._decode([topology.cell_rows_of(t, r) for r in rows], entry)
                for t in types if t in topology.cells}

    def field_data(self, name: str, step: Optional[int] = -1) -> torch.Tensor:
        """A global array at a step."""
        step = self._step(step)
        entry = self._entry(L.FIELD, name)
        shape = entry["shape"]
        n_rows = None if shape is None else (shape[0] if len(shape) else 1)
        arrays = [self._block.read_field(n, step, n_rows) for n in entry["stored"]]
        if shape is None:
            return self._decode(arrays, entry, pad=False)
        row_entry = dict(entry, shape=tuple(shape[1:]))
        return self._decode(arrays, row_entry, pad=False).reshape(shape)

    def _quadrature_sizes(self) -> Dict[str, int]:
        group = self._meta["Quadrature"]
        types = [t.decode() if isinstance(t, bytes) else str(t) for t in np.asarray(group.attrs["ElementTypes"]).reshape(-1)]
        return {t: int(group[t]["Weights"].shape[0]) for t in types}

    def quadrature_data(self, name: Optional[str] = None, step: Optional[int] = -1
                        ) -> Union[Dict[str, torch.Tensor], Dict[str, Dict[str, torch.Tensor]]]:
        """Per-quadrature-point data at a step.

        ``{element_type: tensor [n_element, n_quadrature, ...]}`` for the
        array ``name``; without a name, all of them as
        ``{name: {element_type: tensor}}`` — the form the assemblers take as
        ``quadrature_data``.
        """
        if name is None:
            return {n: self.quadrature_data(n, step) for n in self.quadrature_data_names}
        step = self._step(step)
        entry, topology = self._entry(L.QUADRATURE, name), self._topology(step)
        sizes = self._quadrature_sizes()
        parts = [topology.quadrature_rows(self._cloud.read(L.POINT, n, step), sizes) for n in entry["stored"]]
        out = {}
        for t, n in sizes.items():
            flat = self._decode([p[t].reshape((-1,) + p[t].shape[2:]) for p in parts], entry)
            out[t] = flat.reshape((topology.cells[t].shape[0], n) + tuple(flat.shape[1:]))
        return out

    @property
    def quadrature_rule(self) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        """The quadrature rule the quadrature data was written with:
        ``{element_type: (weights [n_quadrature], points [n_quadrature, dim])}``."""
        self._check_open()
        if self._cloud is None:
            return {}
        group = self._meta["Quadrature"]
        return {t: (torch.from_numpy(group[t]["Weights"][()]), torch.from_numpy(group[t]["Points"][()]))
                for t in self._quadrature_sizes()}

    def check_quadrature(self, quadrature, rtol: float = 1e-10, atol: float = 1e-12) -> None:
        """Raise if ``quadrature`` (an assembler, or its ``transformation``
        mapping) does not use the rule the quadrature data was written with.

        Call it before restarting from :meth:`quadrature_data`: history
        variables read into a different rule would be wrong without notice.
        """
        rule = self.quadrature_rule
        if not rule:
            raise ValueError(f"{self.file_name} holds no quadrature data")
        transformations = getattr(quadrature, "transformation", quadrature)
        if set(transformations.keys()) != set(rule.keys()):
            raise ValueError(
                f"quadrature rule mismatch: the file has element types {sorted(rule)}, "
                f"the assembler {sorted(transformations.keys())}")
        for element_type, (weights, points) in rule.items():
            w, p = transformations[element_type].quadrature
            w, p = w.detach().cpu().double(), p.detach().cpu().double()
            if w.shape != weights.shape or not torch.allclose(w, weights, rtol=rtol, atol=atol) \
                    or not torch.allclose(p, points, rtol=rtol, atol=atol):
                raise ValueError(
                    f"quadrature rule mismatch for '{element_type}': the file was written with "
                    f"{weights.shape[0]} quadrature points, the assembler has {w.shape[0]}"
                    + ("" if w.shape != weights.shape else " at other positions or with other weights"))

    # ---- meshes ----
    def _build(self, step: Optional[int], transient: bool) -> Mesh:
        topology = self._topology(step)
        mesh = Mesh(meshio.Mesh(points=topology.points, cells=[(t, topology.cells[t]) for t in topology.element_types]))
        for name, entry in self._catalog(L.POINT).items():
            if entry["transient"] <= transient:
                mesh.point_data[name] = self.point_data(name, step)
        for name, entry in self._catalog(L.CELL).items():
            if entry["transient"] <= transient and not entry["derived"]:
                mesh.cell_data[name] = BufferDict(self.cell_data(name, step))
        for name, entry in self._catalog(L.FIELD).items():
            if entry["transient"] <= transient:
                mesh.field_data[name] = self.field_data(name, step)
        if self._meta is not None and (self._merge or self.n_pieces == 1):
            for name, points in self._meta.get("PointSets", {}).items():
                mesh.register_point_set(name, torch.from_numpy(points[()]))
            for name, facets in self._meta.get("SideSets", {}).items():
                mesh.register_side_set(name, {t: torch.from_numpy(v[()]) for t, v in facets.items()})
            for name, blocks in self._meta.get("CellSets", {}).items():
                mesh.cell_sets[name] = [
                    np.asarray(blocks[str(i)][()]) if str(i) in blocks else None
                    for i in range(int(blocks.attrs["NumberOfBlocks"]))]
        return mesh

    @property
    def mesh(self) -> Mesh:
        """The mesh (of the first step) with its time-independent data and its sets."""
        if self._static_mesh is None:
            self._static_mesh = self._build(self._step(0), transient=False)
        return self._static_mesh

    def read_step(self, step: Optional[int] = -1) -> Mesh:
        """A new mesh that holds all the point, cell and field data of a step,
        the time-independent arrays included."""
        return self._build(self._step(step), transient=True)

    def read_pieces(self, step: Optional[int] = -1) -> List[Mesh]:
        """The pieces of a partitioned file as separate meshes, each with the
        point and cell data of the step (and its ``orig_nid`` /``orig_eid``
        numbering, if the file has it). The sets of the mesh are not split."""
        step = self._step(step)
        geometry = self._block.geometry(step)
        n_points, n_cells = self._block.sizes(step)
        point_stop, cell_stop = np.cumsum(n_points), np.cumsum(n_cells)
        dim = self._dim
        meshes = []
        read = {}                               # every array is read once, not once per piece

        def rows_of(association, name, rows):
            if (association, name) not in read:
                read[(association, name)] = self._block.read(association, name, step)
            return read[(association, name)][rows]

        for j, piece in enumerate(geometry):
            topology = _Topology([piece], element_types=self._element_types())
            mesh = Mesh(meshio.Mesh(points=topology.points,
                                    cells=[(t, topology.cells[t]) for t in topology.element_types]))
            rows = slice(point_stop[j] - n_points[j], point_stop[j])
            catalog = dict(self._catalog(L.POINT))
            if L.GLOBAL_POINT_ID in self._block.names(L.POINT):
                catalog[L.GLOBAL_POINT_ID] = dict(stored=[L.GLOBAL_POINT_ID], kind="real", shape=None)
            for name, entry in catalog.items():
                arrays = [rows_of(L.POINT, n, rows) for n in entry["stored"]]
                mesh.point_data[name] = L.decode_array(arrays, entry["shape"], entry["kind"], dim)
            rows = slice(cell_stop[j] - n_cells[j], cell_stop[j])
            catalog = {k: v for k, v in self._catalog(L.CELL).items() if not v["derived"]}
            if L.GLOBAL_CELL_ID in self._block.names(L.CELL):
                catalog[L.GLOBAL_CELL_ID] = dict(stored=[L.GLOBAL_CELL_ID], kind="real", shape=None, element_types=None)
            for name, entry in catalog.items():
                arrays = [rows_of(L.CELL, n, rows) for n in entry["stored"]]
                types = entry["element_types"] or topology.element_types
                mesh.cell_data[name] = BufferDict({
                    t: L.decode_array([topology.cell_rows_of(t, a) for a in arrays],
                                      entry["shape"], entry["kind"], dim)
                    for t in types if t in topology.cells})
            meshes.append(mesh)
        return meshes


def read_vtkhdf(file_name: str, step: Optional[int] = -1, merge: bool = True,
                block: Optional[str] = None) -> Mesh:
    r"""Read a mesh, with the data of one time step, from a VTKHDF file.

    Files written by :func:`write_vtkhdf` or :class:`VTKHDFWriter` come back
    as they were written (TensorMesh node ordering, sets, shapes and dtypes
    of the arrays); other ``UnstructuredGrid`` files are converted from VTK
    node ordering. For single arrays, other steps or quadrature-point data
    use :class:`VTKHDFReader`.

    Parameters
    ----------
    file_name : str
        Path of the file.
    step : int, default=-1
        Time step to read, indexed like a list; the last one by default.
        Ignored for a file without time steps.
    merge : bool, default=True
        Merge the pieces of a partitioned file into one mesh.
    block : str, optional
        Name of the block to read from a composite file that was not written
        by TensorMesh.

    Returns
    -------
    tensormesh.Mesh
        The mesh, in TensorMesh node ordering.
    """
    with VTKHDFReader(file_name, merge=merge, block=block) as reader:
        return reader.read_step(step)
