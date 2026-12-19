"""VTKHDF I/O — :mod:`tensormesh.mesh.vtkhdf`: ``Mesh.save`` / ``Mesh.read`` on
``.vtkhdf`` files, time series (:class:`VTKHDFWriter` / :class:`VTKHDFReader`),
partitions and quadrature-point data.

Three kinds of checks:

* round trips through our own writer and reader, on the meshes of
  ``data/exodus`` (every element type, with node sets and side sets);
* the layout of the files against the VTKHDF specification, and — where the
  ``vtk`` package is installed — our files read by ``vtkHDFReader`` itself,
  which is what catches a wrong node ordering (a round trip cannot);
* the fixtures of ``data/vtkhdf``, written by VTK's ``vtkHDFWriter``
  (``make_fixtures.py`` next to them), read by our reader.
"""
import os

import numpy as np
import pytest
import torch

h5py = pytest.importorskip("h5py")

from tensormesh import ElementAssembler, Mesh
from tensormesh.element import element_type2dimension
from tensormesh.nn import BufferDict
from tensormesh.mesh.partition import partition_mesh
from tensormesh.mesh.vtkhdf import VTKHDFReader, VTKHDFWriter, read_vtkhdf, write_vtkhdf

DATA = os.path.join(os.path.dirname(__file__), "data")
f64 = torch.float64

# exodus fixture -> TensorMesh element type; all on [0,2]x[0,1](x[0,1])
TYPES = {
    "tri3": "triangle", "tri6": "triangle6", "quad4": "quad", "quad9": "quad9",
    "tet4": "tetra", "tet10": "tetra10", "hex8": "hexahedron", "hex27": "hexahedron27",
    "prism6": "wedge", "prism18": "wedge18", "pyramid5": "pyramid",
}
MESHES = list(TYPES) + ["mixed", "interface"]


class Mass(ElementAssembler):
    def forward(self, u, v):
        return u * v


def _mesh(name):
    pytest.importorskip("netCDF4")
    return Mesh.read(os.path.join(DATA, "exodus", f"{name}.e")).double()


def _top(mesh):
    """Element types of the highest dimension."""
    return list(mesh.dim2eletyp[max(mesh.dim2eletyp.keys())])


def _labels(mesh, n_parts=2):
    """Piece label per cell of the highest dimension: slabs along x."""
    return {
        t: (mesh.points[mesh.cells[t]].mean(dim=1)[:, 0] * n_parts / 2.0).long().clamp(max=n_parts - 1)
        for t in _top(mesh)}


def _assert_same_mesh(back, mesh):
    assert back.points.dtype == mesh.points.dtype and torch.equal(back.points, mesh.points)
    assert list(back.cells.keys()) == list(mesh.cells.keys())
    for t in mesh.cells.keys():
        assert torch.equal(back.cells[t], mesh.cells[t])
    assert list(back.point_sets.keys()) == list(mesh.point_sets.keys())
    for k in mesh.point_sets.keys():
        assert torch.equal(back.point_sets[k], mesh.point_sets[k])
    assert list(back.side_sets.keys()) == list(mesh.side_sets.keys())
    for k in mesh.side_sets.keys():
        assert list(back.side_sets[k].keys()) == list(mesh.side_sets[k].keys())
        for t in mesh.side_sets[k].keys():
            assert torch.equal(back.side_sets[k][t], mesh.side_sets[k][t])


def _assert_same_data(back, mesh):
    assert list(back.point_data.keys()) == list(mesh.point_data.keys())
    for k, v in mesh.point_data.items():
        assert back.point_data[k].dtype == v.dtype and torch.equal(back.point_data[k], v), k
    assert list(back.cell_data.keys()) == list(mesh.cell_data.keys())
    for k, by_type in mesh.cell_data.items():
        assert list(back.cell_data[k].keys()) == list(by_type.keys())
        for t, v in by_type.items():
            assert back.cell_data[k][t].dtype == v.dtype and torch.equal(back.cell_data[k][t], v), (k, t)
    assert list(back.field_data.keys()) == list(mesh.field_data.keys())
    for k, v in mesh.field_data.items():
        assert back.field_data[k].shape == v.shape and torch.equal(back.field_data[k], v), k


def _fields(mesh, seed=0):
    """Point, cell and quadrature-free fields of every shape the format has to carry."""
    g = torch.Generator().manual_seed(seed)
    d, n = mesh.dim, mesh.n_points
    return dict(
        point_data={
            "p": torch.randn(n, generator=g, dtype=f64),
            "u": torch.randn(n, d, generator=g, dtype=f64),
            "grad_u": torch.randn(n, d, d, generator=g, dtype=f64),
            "phase": torch.randn(n, 2, generator=g, dtype=f64).to(torch.float32),
            "z": torch.complex(torch.randn(n, generator=g, dtype=f64), torch.randn(n, generator=g, dtype=f64)),
            "is_hot": torch.rand(n, generator=g) > 0.5,
            "node_id": torch.arange(n) * 3,
        },
        cell_data={
            "rho": {t: torch.rand(mesh.cells[t].shape[0], generator=g, dtype=f64) for t in _top(mesh)},
            "flux": {t: torch.randn(mesh.cells[t].shape[0], d, generator=g, dtype=f64) for t in _top(mesh)},
        },
        field_data={
            "energy": torch.randn((), generator=g, dtype=f64),
            "load": torch.randn(3, generator=g, dtype=f64),
            "table": torch.randn(4, 2, generator=g, dtype=f64),
            "count": torch.tensor([seed, 7]),
        },
    )


def _quadrature_fields(assembler, dim, seed=0):
    g = torch.Generator().manual_seed(100 + seed)
    shape = lambda t: (assembler.transformation[t].n_elements, assembler.transformation[t].n_quadrature)
    types = list(assembler.transformation.keys())
    return {
        "alpha": {t: torch.rand(*shape(t), generator=g, dtype=f64) for t in types},
        "sigma": {t: torch.randn(*shape(t), dim, dim, generator=g, dtype=f64) for t in types},
        "is_yielding": {t: torch.rand(*shape(t), generator=g) > 0.5 for t in types},
    }


def _assert_step(reader, step, fields, top):
    for k, v in fields["point_data"].items():
        got = reader.point_data(k, step)
        assert got.dtype == v.dtype and torch.equal(got, v), k
    for k, by_type in fields["cell_data"].items():
        got = reader.cell_data(k, step)
        assert list(got.keys()) == list(by_type.keys())
        for t in by_type:
            assert torch.equal(got[t], by_type[t]), (k, t)
    for k, v in fields["field_data"].items():
        got = reader.field_data(k, step)
        assert got.shape == v.shape and got.dtype == v.dtype and torch.equal(got, v), k


# ------------------------------------------------------------------ #
# a mesh and its data: Mesh.save / Mesh.read
# ------------------------------------------------------------------ #
@pytest.mark.parametrize("name", MESHES)
def test_vtkhdf_mesh_round_trip(name, tmp_path):
    mesh = _mesh(name)
    fields = _fields(mesh)
    for k, v in fields["point_data"].items():
        mesh.register_point_data(k, v)
    for k, v in fields["cell_data"].items():
        mesh.cell_data[k] = BufferDict(v)
    for k, v in fields["field_data"].items():
        mesh.field_data[k] = v
    path = str(tmp_path / f"{name}.vtkhdf")
    assert mesh.save(path) is mesh
    back = Mesh.read(path)
    _assert_same_mesh(back, mesh)
    _assert_same_data(back, mesh)        # block_id of the exodus reader included


def test_vtkhdf_file_format_argument(tmp_path):
    mesh = _mesh("tri3")
    path = str(tmp_path / "mesh.h5")
    mesh.save(path, file_format="vtkhdf")
    _assert_same_mesh(Mesh.read(path, file_format="vtkhdf"), mesh)


def test_vtkhdf_generated_mesh_keeps_masks_and_gmsh_data(tmp_path):
    # lower-dimensional (boundary) cells, cell data that only they carry, bool masks
    mesh = Mesh.gen_rectangle(0.5).double()
    path = str(tmp_path / "rectangle.vtkhdf")
    mesh.save(path)
    back = Mesh.read(path)
    _assert_same_mesh(back, mesh)
    _assert_same_data(back, mesh)
    assert back.point_data["is_boundary"].dtype == torch.bool


@pytest.mark.parametrize("make", [
    lambda: _mesh("pyramid14"),
    lambda: Mesh.gen_rectangle(0.5, order=3),
])
def test_vtkhdf_unsupported_element_type(make, tmp_path):
    path = str(tmp_path / "unsupported.vtkhdf")
    with pytest.raises(NotImplementedError, match="cannot be written to a VTKHDF file"):
        make().save(path)
    assert not os.path.exists(path)      # refused before the file is touched


def test_vtkhdf_rejects_names_vtk_cannot_hold(tmp_path):
    mesh = _mesh("tri3")
    zero = torch.zeros(mesh.n_points, dtype=f64)
    with VTKHDFWriter(str(tmp_path / "name.vtkhdf"), mesh) as writer:
        for name in ("u.x", "u/x", ""):
            with pytest.raises(ValueError, match="without '/' or '.'"):
                writer.write_step(0.0, point_data={name: zero})
        writer.write_step(0.0, point_data={"u:x": zero})


def test_vtkhdf_layout_follows_the_specification(tmp_path):
    mesh = _mesh("quad9")                # 2-D: coordinates and vectors are padded to 3-D
    path = str(tmp_path / "layout.vtkhdf")
    with VTKHDFWriter(path, mesh) as writer:
        for step in range(3):
            writer.write_step(0.5 * step, point_data={
                "u": torch.full((mesh.n_points, 2), float(step), dtype=f64),
                "stress": torch.ones(mesh.n_points, 2, 2, dtype=f64),
                "is_on": torch.ones(mesh.n_points, dtype=torch.bool),
                "z": torch.ones(mesh.n_points, dtype=torch.complex128)})
    n_point, n_cell = mesh.n_points, mesh.cells["quad9"].shape[0]
    with h5py.File(path, "r") as f:
        root = f["VTKHDF"]
        # vtkHDFReader needs a fixed-length ASCII string here, not h5py's default
        type_id = root.attrs.get_id("Type").get_type()
        assert not type_id.is_variable_str() and type_id.get_cset() == h5py.h5t.CSET_ASCII
        assert root.attrs["Type"] == b"UnstructuredGrid"
        assert root.attrs["Version"].tolist()[0] == 2
        assert root["NumberOfPoints"][()].tolist() == [n_point]
        assert root["NumberOfCells"][()].tolist() == [n_cell]
        assert root["NumberOfConnectivityIds"][()].tolist() == [9 * n_cell]
        assert root["Points"].shape == (n_point, 3) and not root["Points"][:, 2].any()
        assert root["Offsets"][()].tolist() == list(range(0, 9 * n_cell + 1, 9))
        assert root["Types"].dtype == np.uint8 and set(root["Types"][()].tolist()) == {28}
        # the mesh is written once: every step points at the same geometry ...
        steps = root["Steps"]
        assert steps.attrs["NSteps"] == 3 and steps["Values"][()].tolist() == [0.0, 0.5, 1.0]
        for name in ("PartOffsets", "PointOffsets", "CellOffsets", "ConnectivityIdOffsets"):
            assert steps[name][()].tolist() == [0, 0, 0]
        assert steps["NumberOfParts"][()].tolist() == [1, 1, 1]
        # ... and the fields of the steps follow one another
        assert root["PointData/u"].shape == (3 * n_point, 3) and not root["PointData/u"][:, 2].any()
        assert steps["PointDataOffsets/u"][()].tolist() == [0, n_point, 2 * n_point]
        assert root["PointData/stress"].shape == (3 * n_point, 9)
        assert root["PointData/is_on"].dtype == np.uint8
        assert "z_real" in root["PointData"] and "z_imag" in root["PointData"]
        assert f["TensorMesh/PointData/u"].attrs["Shape"].tolist() == [2]


# ------------------------------------------------------------------ #
# time series
# ------------------------------------------------------------------ #
@pytest.mark.parametrize("name", ["tri6", "hex27", "mixed", "interface"])
def test_vtkhdf_time_series_round_trip(name, tmp_path):
    mesh = _mesh(name)
    mesh.register_point_data("is_fixed", mesh.points[:, 0] < 1e-9)
    path = str(tmp_path / "series.vtkhdf")
    times = [0.0, 0.1, 0.25, 1.0]
    steps = [_fields(mesh, seed) for seed in range(len(times))]
    with VTKHDFWriter(path, mesh) as writer:
        for t, fields in zip(times, steps):
            assert writer.write_step(t, **fields) is writer
        assert writer.n_steps == len(times)
    with VTKHDFReader(path) as reader:
        assert reader.n_steps == len(reader) == len(times) and reader.n_pieces == 1
        assert reader.times.tolist() == times
        _assert_same_mesh(reader.mesh, mesh)
        # the data of the mesh is time-independent, the fields of the steps are not on reader.mesh
        assert torch.equal(reader.mesh.point_data["is_fixed"], mesh.point_data["is_fixed"])
        assert "u" not in reader.mesh.point_data
        assert set(steps[0]["point_data"]) < set(reader.point_data_names)
        for step, fields in enumerate(steps):
            _assert_step(reader, step, fields, _top(mesh))
        assert torch.equal(reader.point_data("u"), steps[-1]["point_data"]["u"])        # default: last step
        assert torch.equal(reader.point_data("u", -2), steps[-2]["point_data"]["u"])
        with pytest.raises(IndexError):
            reader.point_data("u", len(times))
        with pytest.raises(KeyError):
            reader.point_data("nope")
        at_1 = reader.read_step(1)
    _assert_same_mesh(at_1, mesh)
    assert torch.equal(at_1.point_data["u"], steps[1]["point_data"]["u"])
    assert torch.equal(at_1.point_data["is_fixed"], mesh.point_data["is_fixed"])
    assert torch.equal(at_1.field_data["table"], steps[1]["field_data"]["table"])
    # Mesh.read gives the last step
    assert torch.equal(Mesh.read(path).point_data["u"], steps[-1]["point_data"]["u"])
    assert torch.equal(read_vtkhdf(path, step=0).point_data["u"], steps[0]["point_data"]["u"])


def test_vtkhdf_step_array_replaces_mesh_data_of_the_same_name(tmp_path):
    mesh = _mesh("tri3")
    mesh.register_point_data("u", torch.zeros(mesh.n_points, dtype=f64))
    mesh.register_point_data("material", torch.arange(mesh.n_points))
    path = str(tmp_path / "same_name.vtkhdf")
    with VTKHDFWriter(path, mesh) as writer:
        writer.write_step(0.0, point_data={"u": torch.ones(mesh.n_points, dtype=f64)})
        writer.write_step(1.0, point_data={"u": torch.full((mesh.n_points,), 2.0, dtype=f64)})
    with VTKHDFReader(path) as reader:
        assert list(reader.mesh.point_data.keys()) == ["material"]
        assert reader.point_data("u", 0).tolist() == [1.0] * mesh.n_points
        assert reader.point_data("u", 1).tolist() == [2.0] * mesh.n_points
        assert torch.equal(reader.point_data("material", 1), mesh.point_data["material"])


def test_vtkhdf_writer_checks_its_input(tmp_path):
    mesh = _mesh("tri3")
    u = torch.zeros(mesh.n_points, dtype=f64)
    with VTKHDFWriter(str(tmp_path / "checks.vtkhdf"), mesh) as writer:
        with pytest.raises(ValueError, match="expected .* rows"):
            writer.write_step(0.0, point_data={"u": u[:-1]})
        with pytest.raises(ValueError, match="quadrature"):
            writer.write_step(0.0, quadrature_data={"alpha": torch.zeros(mesh.cells["triangle"].shape[0], 1)})
        writer.write_step(0.0, point_data={"u": u})
        with pytest.raises(ValueError, match="time must increase"):
            writer.write_step(0.0, point_data={"u": u})
        with pytest.raises(ValueError, match="same arrays"):
            writer.write_step(1.0, point_data={"v": u})
        with pytest.raises(ValueError, match="differ"):
            writer.write_step(1.0, point_data={"u": torch.zeros(mesh.n_points, 2, dtype=f64)})
        writer.write_step(1.0, point_data={"u": u + 1})
    with VTKHDFReader(str(tmp_path / "checks.vtkhdf")) as reader:      # the refused steps left no trace
        assert reader.n_steps == 2 and reader.point_data("u", 1).tolist() == (u + 1).tolist()
    static = VTKHDFWriter(str(tmp_path / "static.vtkhdf"), mesh, _temporal=False)
    with pytest.raises(ValueError, match="single mesh"):
        static.write_step(0.0)
    static.close()


def test_vtkhdf_writer_without_steps_still_holds_the_mesh(tmp_path):
    mesh = _mesh("quad4")
    mesh.register_point_data("p", torch.arange(mesh.n_points, dtype=f64))
    path = str(tmp_path / "no_steps.vtkhdf")
    VTKHDFWriter(path, mesh).close()
    with VTKHDFReader(path) as reader:
        assert reader.n_steps == 0
        _assert_same_mesh(reader.mesh, mesh)
        assert torch.equal(reader.read_step().point_data["p"], mesh.point_data["p"])


def test_vtkhdf_dtype_and_compression(tmp_path):
    mesh = _mesh("tet10")
    u = torch.randn(mesh.n_points, 3, dtype=f64)
    ids = torch.arange(mesh.n_points)
    plain, small = str(tmp_path / "plain.vtkhdf"), str(tmp_path / "small.vtkhdf")
    for path, options in ((plain, {}), (small, dict(dtype=torch.float32, compression="gzip", compression_opts=9))):
        with VTKHDFWriter(path, mesh, **options) as writer:
            for step in range(4):
                writer.write_step(step, point_data={"u": u * step, "zero": torch.zeros(mesh.n_points, 50, dtype=f64),
                                                    "ids": ids})
    assert os.path.getsize(small) < 0.5 * os.path.getsize(plain)
    with VTKHDFReader(small) as reader:
        got = reader.point_data("u", 3)
        assert got.dtype == torch.float32 and torch.equal(got, (u * 3).float())
        assert reader.mesh.points.dtype == torch.float32
        assert reader.point_data("ids", 3).dtype == torch.int64       # integers are kept
        for t in mesh.cells.keys():
            assert torch.equal(reader.mesh.cells[t], mesh.cells[t])


def test_vtkhdf_writes_tensors_as_they_come(tmp_path):
    # views, tensors that carry gradients, a float32 mesh
    mesh = _mesh("tri3").float()
    base = torch.randn(2 * mesh.n_points, 2, dtype=f64, requires_grad=True)
    u = base[::2] * 2.0
    path = str(tmp_path / "views.vtkhdf")
    with VTKHDFWriter(path, mesh) as writer:
        writer.write_step(0.0, point_data={"u": u, "ut": u.T.contiguous().T})
    with VTKHDFReader(path) as reader:
        assert reader.mesh.points.dtype == torch.float32
        assert torch.equal(reader.point_data("u"), u.detach())
        assert torch.equal(reader.point_data("ut"), u.detach())


# ------------------------------------------------------------------ #
# appending, and files cut short by a crash
# ------------------------------------------------------------------ #
def _series(path, mesh, steps, mode="w", **options):
    with VTKHDFWriter(path, mesh, mode, **options) as writer:
        for t, fields in steps:
            writer.write_step(t, **fields)


def test_vtkhdf_append_continues_a_file(tmp_path):
    mesh = _mesh("hex8")
    path = str(tmp_path / "append.vtkhdf")
    steps = [(float(s), _fields(mesh, s)) for s in range(5)]
    _series(path, mesh, steps[:2], "a")              # "a" creates a missing file
    _series(path, mesh, steps[2:], "a")
    with VTKHDFReader(path) as reader:
        assert reader.times.tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]
        for step, (_, fields) in enumerate(steps):
            _assert_step(reader, step, fields, _top(mesh))
    with pytest.raises(ValueError, match="time must increase"):
        _series(path, mesh, steps[:1], "a")
    with pytest.raises(ValueError, match="same arrays"):
        _series(path, mesh, [(9.0, dict(point_data={"other": torch.zeros(mesh.n_points)}))], "a")
    with pytest.raises(ValueError, match="different mesh"):
        VTKHDFWriter(path, _mesh("hex27"), "a")
    with pytest.raises(ValueError, match="quadrature"):
        VTKHDFWriter(path, mesh, "a", quadrature=Mass.from_mesh(mesh))
    _series(path, mesh, steps[:1], "w")              # "w" starts over
    with VTKHDFReader(path) as reader:
        assert reader.n_steps == 1


def test_vtkhdf_survives_a_step_cut_short(tmp_path):
    # a run killed inside write_step: rows of the next step are in the file,
    # some of its step tables too, but NSteps still says 3
    mesh = _mesh("tri6")
    assembler = Mass.from_mesh(mesh)
    path = str(tmp_path / "crash.vtkhdf")
    steps = [(float(s), dict(_fields(mesh, s), quadrature_data=_quadrature_fields(assembler, 2, s)))
             for s in range(5)]
    _series(path, mesh, steps[:3], quadrature=assembler)
    with h5py.File(path, "r+") as f:
        for block in ("Mesh", "QuadraturePoints"):
            group = f["VTKHDF"][block]
            for name, dataset in group["PointData"].items():
                if name in group["Steps/PointDataOffsets"]:
                    dataset.resize(dataset.shape[0] + group["NumberOfPoints"][()].sum(), axis=0)
            first = next(iter(group["Steps/PointDataOffsets"].values()))
            first.resize(4, axis=0)
            first[3] = 3 * group["NumberOfPoints"][()].sum()
        # the cloud block is closed first: here it got as far as counting the step
        cloud = f["VTKHDF/QuadraturePoints/Steps"]
        for name in ("Values", "NumberOfParts", "PartOffsets", "PointOffsets", "CellOffsets", "ConnectivityIdOffsets"):
            cloud[name].resize(4, axis=0)
        cloud.attrs["NSteps"] = np.int64(4)
    with VTKHDFReader(path) as reader:               # readable as it is: three steps
        assert reader.n_steps == 3
        _assert_step(reader, 2, steps[2][1], _top(mesh))
    _series(path, mesh, steps[3:], "a", quadrature=assembler)
    with VTKHDFReader(path) as reader:
        assert reader.times.tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]
        for step, (_, fields) in enumerate(steps):
            _assert_step(reader, step, fields, _top(mesh))
            got = reader.quadrature_data(step=step)
            for k, by_type in fields["quadrature_data"].items():
                assert torch.equal(got[k]["triangle6"], by_type["triangle6"])


# ------------------------------------------------------------------ #
# partitions
# ------------------------------------------------------------------ #
@pytest.mark.parametrize("name", ["tri6", "hex27", "mixed", "interface"])
def test_vtkhdf_partitioned_file_merges_back(name, tmp_path):
    mesh = _mesh(name)
    labels = _labels(mesh)
    path = str(tmp_path / "pieces.vtkhdf")
    steps = [(float(s), _fields(mesh, s)) for s in range(2)]
    _series(path, mesh, steps, partition=labels)
    with VTKHDFReader(path) as reader:
        assert reader.n_pieces == 2
        _assert_same_mesh(reader.mesh, mesh)         # points, cells, numbering and sets as before
        for step, (_, fields) in enumerate(steps):
            _assert_step(reader, step, fields, _top(mesh))
        pieces = reader.read_pieces(1)
    assert sum(p.cells[t].shape[0] for p in pieces for t in p.cells.keys()) == \
        sum(c.shape[0] for c in mesh.cells.values())     # every cell in exactly one piece
    u = steps[1][1]["point_data"]["u"]
    for p, piece in enumerate(pieces):
        ids = piece.point_data["orig_nid"]
        assert torch.equal(piece.points, mesh.points[ids])
        assert torch.equal(piece.point_data["u"], u[ids])
        for t in piece.cells.keys():
            cell_ids = piece.cell_data["orig_eid"][t]
            assert torch.equal(ids[piece.cells[t]], mesh.cells[t][cell_ids])
            if t in labels:
                assert bool((labels[t][cell_ids] == p).all())
    with VTKHDFReader(path, merge=False) as reader:      # pieces side by side, interface points twice
        assert reader.mesh.n_points == sum(p.n_points for p in pieces)
        # (the blocks of "mixed" share no nodes to begin with)
        assert reader.mesh.n_points > mesh.n_points or name == "mixed"


def test_vtkhdf_partition_from_labels_and_submeshes(tmp_path):
    mesh = _mesh("tri3")
    n_cell = mesh.cells["triangle"].shape[0]
    submeshes = partition_mesh(mesh, 3)
    with pytest.raises(ValueError, match="cell labels"):
        VTKHDFWriter(str(tmp_path / "bad.vtkhdf"), mesh, partition=torch.zeros(n_cell + 1, dtype=torch.long))
    with pytest.raises(TypeError):
        VTKHDFWriter(str(tmp_path / "bad.vtkhdf"), mesh, partition=3)
    sizes = {}
    for key, partition in {
        "tensor": _labels(mesh, 3)["triangle"],
        "sparse": _labels(mesh, 3)["triangle"] * 5 + 2,          # labels need not be 0, 1, 2, ...
        "submeshes": submeshes,
        "with_empty": submeshes + [None],
    }.items():
        path = str(tmp_path / f"{key}.vtkhdf")
        write_vtkhdf(mesh, path, partition=partition)
        with VTKHDFReader(path) as reader:
            assert reader.n_pieces == 3
            _assert_same_mesh(reader.mesh, mesh)
            sizes[key] = sorted(p.n_points for p in reader.read_pieces())
    assert sizes["tensor"] == sizes["sparse"]
    assert sizes["submeshes"] == sizes["with_empty"] == sorted(s.n_points for s in submeshes)


# ------------------------------------------------------------------ #
# quadrature-point data
# ------------------------------------------------------------------ #
@pytest.mark.parametrize("name,partitioned", [
    ("tri6", False), ("quad9", True), ("tet10", False), ("mixed", False), ("mixed", True), ("interface", True)])
def test_vtkhdf_quadrature_data_round_trip(name, partitioned, tmp_path):
    mesh = _mesh(name)
    assembler = Mass.from_mesh(mesh)
    types = list(assembler.transformation.keys())
    path = str(tmp_path / "quadrature.vtkhdf")
    steps = [(float(s), dict(point_data={"u": torch.randn(mesh.n_points, mesh.dim, dtype=f64)},
                             quadrature_data=_quadrature_fields(assembler, mesh.dim, s))) for s in range(3)]
    _series(path, mesh, steps, quadrature=assembler, partition=_labels(mesh) if partitioned else None)
    with VTKHDFReader(path) as reader:
        assert reader.quadrature_data_names == ["alpha", "sigma", "is_yielding"]
        _assert_same_mesh(reader.mesh, mesh)
        for step, (_, fields) in enumerate(steps):
            got = reader.quadrature_data(step=step)
            assert list(got.keys()) == ["alpha", "sigma", "is_yielding"]
            for k, by_type in fields["quadrature_data"].items():
                assert list(got[k].keys()) == types
                for t in types:
                    assert got[k][t].dtype == by_type[t].dtype and torch.equal(got[k][t], by_type[t]), (k, t)
            assert torch.equal(reader.point_data("u", step), fields["point_data"]["u"])
        assert torch.equal(reader.quadrature_data("alpha", 0)[types[0]], steps[0][1]["quadrature_data"]["alpha"][types[0]])
        reader.check_quadrature(assembler)
        reader.check_quadrature(assembler.transformation)
        for t, (weights, points) in reader.quadrature_rule.items():
            w, p = assembler.transformation[t].quadrature
            assert torch.equal(weights, w) and torch.equal(points, p)
        # what comes back is what an assembler takes
        from tensormesh.assemble.element_assembler import normalize_quadrature_data
        normalize_quadrature_data(reader.quadrature_data(step=-1), assembler.transformation)


def test_vtkhdf_quadrature_cloud_is_what_paraview_needs(tmp_path):
    # the cloud block: points at the quadrature points and the cell they lie
    # in; the integration weights are a field like any other (here "jxw")
    mesh = _mesh("quad9")                # [0,2]x[0,1]
    assembler = Mass.from_mesh(mesh)
    trans = assembler.transformation["quad9"]
    x = torch.einsum("qb,ebd->eqd", trans.shape_val, trans.element_coords)
    path = str(tmp_path / "cloud.vtkhdf")
    write_vtkhdf(mesh, path, quadrature=assembler, cell_average=True,
                 quadrature_data={"x": x, "jxw": trans.JxW, "sigma": torch.ones(*x.shape[:2], 2, 2, dtype=f64)})
    with h5py.File(path, "r") as f:
        root = f["VTKHDF"]
        assert root.attrs["Type"] == b"PartitionedDataSetCollection"
        assert [root[k].attrs["Index"] for k in ("Mesh", "QuadraturePoints")] == [0, 1]
        assert f["VTKHDF/Assembly/QuadraturePoints"].get("QuadraturePoints", getlink=True).path == \
            "/VTKHDF/QuadraturePoints"
        cloud = root["QuadraturePoints"]
        n = trans.n_elements * trans.n_quadrature
        assert cloud["NumberOfPoints"][()].tolist() == [n] and set(cloud["Types"][()].tolist()) == {1}
        weight, points = cloud["PointData/jxw"][()], cloud["Points"][()]
        assert np.allclose(points[:, :2], x.reshape(-1, 2).numpy()) and not points[:, 2].any()
        assert np.isclose(weight.sum(), 2.0)                             # the area
        assert np.allclose((weight[:, None] * points).sum(0), [2.0, 1.0, 0.0])   # the first moments
        assert cloud["PointData/cell_id"][()].tolist() == np.repeat(np.arange(trans.n_elements), trans.n_quadrature).tolist()
        assert "weight" not in cloud["PointData"] and "quadrature_index" not in cloud["PointData"]
        assert cloud["PointData/sigma"].shape == (n, 9)                  # a tensor for ParaView
        # the average over each cell, on the mesh: the centroid, for the coordinate
        centroid = root["Mesh/CellData/x_avg"][()]
        assert np.allclose(centroid[:, :2], mesh.points[mesh.cells["quad9"]].mean(1).numpy())
    with VTKHDFReader(path) as reader:
        assert reader.n_steps == 0
        assert torch.equal(reader.quadrature_data("x")["quad9"], x)
        assert "x_avg" not in reader.read_step().cell_data            # derived, not state
        assert torch.allclose(reader.cell_data("x_avg")["quad9"], mesh.points[mesh.cells["quad9"]].mean(1))


def test_vtkhdf_check_quadrature_catches_another_rule(tmp_path):
    mesh = _mesh("tri6")
    assembler = Mass.from_mesh(mesh)
    n = (assembler.transformation["triangle6"].n_elements, assembler.transformation["triangle6"].n_quadrature)
    path = str(tmp_path / "rule.vtkhdf")
    write_vtkhdf(mesh, path, quadrature=assembler, quadrature_data={"alpha": torch.zeros(n, dtype=f64)})
    other = Mass.from_mesh(mesh, quadrature_order=assembler.transformation["triangle6"].quadrature_order + 2)
    assert other.transformation["triangle6"].n_quadrature != n[1]
    with VTKHDFReader(path) as reader:
        reader.check_quadrature(assembler)
        with pytest.raises(ValueError, match="quadrature rule mismatch"):
            reader.check_quadrature(other)
    series = str(tmp_path / "series.vtkhdf")
    _series(series, mesh, [(0.0, dict(quadrature_data={"alpha": torch.zeros(n, dtype=f64)}))], quadrature=assembler)
    with pytest.raises(ValueError, match="different quadrature rule"):
        VTKHDFWriter(series, mesh, "a", quadrature=other)
    with pytest.raises(ValueError, match="not a time series"):
        VTKHDFWriter(path, mesh, "a", quadrature=assembler)
    with pytest.raises(ValueError, match="not those of the mesh"):
        VTKHDFWriter(series, _mesh("tri3"), "a", quadrature=assembler)
    bad = str(tmp_path / "bad.vtkhdf")
    with pytest.raises(ValueError):                   # shapes are checked as the assemblers check them
        write_vtkhdf(mesh, bad, quadrature=assembler, quadrature_data={"alpha": torch.zeros(n[0], n[1] + 1)})
    assert not os.path.exists(bad)                    # no half-written file is left behind
    write_vtkhdf(mesh, bad)
    with VTKHDFReader(bad) as reader, pytest.raises(ValueError, match="no quadrature data"):
        reader.check_quadrature(assembler)


def test_vtkhdf_restart_reproduces_the_run(tmp_path):
    # a run with a history variable at the quadrature points, stopped and
    # continued from the file, gives the file of the uninterrupted run
    mesh = _mesh("quad9")
    assembler = Mass.from_mesh(mesh)
    trans = assembler.transformation["quad9"]

    def advance(u, alpha, t):
        u = u + torch.sin(t + mesh.points[:, :1]) * torch.tensor([1.0, 0.5], dtype=f64)
        strain = torch.einsum("qb,ebd->eqd", trans.shape_val, u[trans.elements]).norm(dim=-1)
        return u, torch.maximum(alpha, strain)        # irreversible

    def run(path, start, stop, mode):
        if mode == "w":
            u, alpha = torch.zeros(mesh.n_points, 2, dtype=f64), torch.zeros(trans.n_elements, trans.n_quadrature, dtype=f64)
        else:
            with VTKHDFReader(path) as reader:
                reader.check_quadrature(assembler)
                assert reader.n_steps == start
                u, alpha = reader.point_data("u"), reader.quadrature_data("alpha")["quad9"]
        with VTKHDFWriter(path, mesh, mode, quadrature=assembler) as writer:
            for step in range(start, stop):
                u, alpha = advance(u, alpha, torch.tensor(0.3 * step, dtype=f64))
                writer.write_step(0.3 * step, point_data={"u": u}, quadrature_data={"alpha": alpha})

    full, parts = str(tmp_path / "full.vtkhdf"), str(tmp_path / "parts.vtkhdf")
    run(full, 0, 8, "w")
    run(parts, 0, 3, "w")
    run(parts, 3, 8, "a")
    with VTKHDFReader(full) as a, VTKHDFReader(parts) as b:
        assert a.times.tolist() == b.times.tolist() and a.n_steps == 8
        for step in range(8):
            assert torch.equal(a.point_data("u", step), b.point_data("u", step))
            assert torch.equal(a.quadrature_data("alpha", step)["quad9"], b.quadrature_data("alpha", step)["quad9"])
        assert bool((a.quadrature_data("alpha", 7)["quad9"] >= a.quadrature_data("alpha", 0)["quad9"]).all())


# ------------------------------------------------------------------ #
# files written by VTK
# ------------------------------------------------------------------ #
VTK_TIMES = [0.0, 0.5, 1.5]
VTK_POINTS = torch.tensor([[0, 0], [1, 0], [1, 1], [0, 1], [2, 0.5]], dtype=torch.float32)


def _vtk_file(name):
    return os.path.join(DATA, "vtkhdf", f"{name}.vtkhdf")


def _assert_vtk_step(reader, step, t, n_piece=1):
    u, c = reader.point_data("u", step), reader.cell_data("c", step)
    i = torch.arange(5, dtype=f64).repeat(n_piece)
    assert torch.equal(u, torch.stack([t + i, 0 * i, 0 * i], dim=1))
    assert c["quad"].tolist() == [10 * t] * n_piece and c["triangle"].tolist() == [10 * t + 1] * n_piece
    assert reader.field_data("energy", step).tolist() == [100 + t]


def test_vtkhdf_reads_a_vtk_file():
    with VTKHDFReader(_vtk_file("ug_static")) as reader:
        assert reader.n_steps == 0 and reader.n_pieces == 1
        mesh = reader.mesh
        assert torch.equal(mesh.points, VTK_POINTS)
        assert mesh.cells["quad"].tolist() == [[0, 1, 3, 2]]     # VTK's 0 1 2 3, in TensorMesh ordering
        assert mesh.cells["triangle"].tolist() == [[1, 4, 2]]
        _assert_vtk_step(reader, None, 0.0)
    mesh = Mesh.read(_vtk_file("ug_static"))
    mesh.check_node_ordering()
    assert torch.equal(mesh.point_data["u"][:, 0], torch.arange(5, dtype=f64))
    area = sum(float(t.JxW.sum()) for t in Mass.from_mesh(mesh.double()).transformation.values())
    assert area == pytest.approx(1.5)


def test_vtkhdf_reads_a_vtk_time_series():
    # VTK writes the geometry again at every step; the step tables say where
    with VTKHDFReader(_vtk_file("ug_temporal")) as reader:
        assert reader.times.tolist() == VTK_TIMES and reader.n_pieces == 1
        for step, t in enumerate(VTK_TIMES):
            _assert_vtk_step(reader, step, t)
            assert torch.equal(reader.read_step(step).points, VTK_POINTS)
    assert Mesh.read(_vtk_file("ug_temporal")).point_data["u"][0, 0] == 1.5


def test_vtkhdf_reads_vtk_partitions():
    with VTKHDFReader(_vtk_file("pds_temporal")) as reader:
        assert reader.times.tolist() == VTK_TIMES and reader.n_pieces == 2
        mesh = reader.mesh                               # no global ids in the file: pieces side by side
        assert torch.equal(mesh.points, torch.cat([VTK_POINTS, VTK_POINTS + torch.tensor([3.0, 0.0])]))
        assert mesh.cells["quad"].tolist() == [[0, 1, 3, 2], [5, 6, 8, 7]]
        for step, t in enumerate(VTK_TIMES):
            _assert_vtk_step(reader, step, t, n_piece=2)
        pieces = reader.read_pieces(2)
        assert [p.n_points for p in pieces] == [5, 5]
        assert torch.equal(pieces[1].points, VTK_POINTS + torch.tensor([3.0, 0.0]))
        assert pieces[1].point_data["u"][:, 0].tolist() == [1.5, 2.5, 3.5, 4.5, 5.5]


def test_vtkhdf_reads_a_block_of_a_vtk_composite_file():
    with pytest.raises(NotImplementedError, match="block"):
        VTKHDFReader(_vtk_file("pdc_temporal"))
    with pytest.raises(ValueError, match="no block"):
        VTKHDFReader(_vtk_file("pdc_temporal"), block="Nope")
    with VTKHDFReader(_vtk_file("pdc_temporal"), block="Mesh") as reader:
        assert reader.times.tolist() == VTK_TIMES and reader.n_pieces == 2
        for step, t in enumerate(VTK_TIMES):
            _assert_vtk_step(reader, step, t, n_piece=2)
    with VTKHDFReader(_vtk_file("pdc_temporal"), block="Cloud") as reader:
        assert list(reader.mesh.cells.keys()) == ["vertex"] and reader.mesh.cells["vertex"].shape == (6, 1)
        assert reader.point_data("u", 1)[:, 0].tolist() == [0.5, 1.5, 2.5] * 2


def test_vtkhdf_rejects_what_it_cannot_read(tmp_path):
    path = str(tmp_path / "other.vtkhdf")
    with h5py.File(path, "w") as f:
        f.create_group("Data")
    with pytest.raises(ValueError, match="not a VTKHDF file"):
        Mesh.read(path)
    with h5py.File(path, "w") as f:
        f.create_group("VTKHDF").attrs["Type"] = "ImageData"
    with pytest.raises(NotImplementedError, match="ImageData"):
        Mesh.read(path)
    mesh = _mesh("tri3")
    mesh.save(path)
    with h5py.File(path, "r+") as f:
        f["VTKHDF/Types"][0] = 42                      # a polyhedron
    with pytest.raises(NotImplementedError, match="VTK cell type 42"):
        Mesh.read(path)


# ------------------------------------------------------------------ #
# our files, read by VTK
# ------------------------------------------------------------------ #
def _vtk_read(path, step=None):
    from vtkmodules.vtkCommonExecutionModel import vtkStreamingDemandDrivenPipeline as SDDP
    from vtkmodules.vtkIOHDF import vtkHDFReader
    reader = vtkHDFReader()
    reader.SetFileName(path)
    reader.UpdateInformation()
    info = reader.GetOutputInformation(0)
    times = [info.Get(SDDP.TIME_STEPS(), i) for i in range(info.Length(SDDP.TIME_STEPS()))] \
        if info.Has(SDDP.TIME_STEPS()) else []
    if step is not None:
        reader.SetStep(step)
    reader.Update()
    return reader.GetOutputDataObject(0), times


def _vtk_leaves(data):
    if not data.IsA("vtkCompositeDataSet"):
        return [data]
    it, leaves = data.NewIterator(), []
    it.InitTraversal()
    while not it.IsDoneWithTraversal():
        leaves.append(it.GetCurrentDataObject())
        it.GoToNextItem()
    return leaves


def _curved(x):
    """Move points by a quadratic map: an order-2 element then represents
    its curved image exactly, with every edge and face node off the middle."""
    y = x.clone()
    y[:, 0] += 0.15 * x[:, 1] ** 2 + 0.1 * x[:, 0] * x[:, 1]
    y[:, 1] += 0.2 * x[:, 0] ** 2 - 0.05 * x[:, 0] * x[:, 1]
    if x.shape[1] == 3:
        y[:, 2] += 0.1 * x[:, 0] * x[:, 2] + 0.15 * x[:, 1] ** 2
        y[:, 0] += 0.1 * x[:, 2] ** 2
    return y


@pytest.mark.parametrize("name", MESHES)
def test_vtkhdf_node_ordering_is_the_one_vtk_expects(name, tmp_path):
    # VTK interpolates our cells: a point of the reference cell must land
    # where the quadratic map puts it, which fails for any wrong ordering of
    # the corner, edge or face nodes.
    pytest.importorskip("vtkmodules.vtkIOHDF")
    from vtkmodules.vtkCommonCore import reference
    from vtkmodules.vtkCommonDataModel import vtkGenericCell
    from vtkmodules.vtkFiltersVerdict import vtkCellSizeFilter
    from vtkmodules.util.numpy_support import vtk_to_numpy

    straight = _mesh(name)
    mesh = _mesh(name)
    with torch.no_grad():
        mesh.points.copy_(_curved(straight.points))
    path = str(tmp_path / "curved.vtkhdf")
    mesh.save(path)
    grid, _ = _vtk_read(path)
    assert grid.GetNumberOfPoints() == mesh.n_points
    assert grid.GetNumberOfCells() == sum(c.shape[0] for c in mesh.cells.values())

    n_corner = {"line": 2, "triangle": 3, "quad": 4, "tetra": 4, "hexahedron": 8, "wedge": 6, "pyramid": 5}
    pcoords = [0.31, 0.23, 0.17]             # a point without any symmetry, inside every reference cell
    linear, weights, x, y = vtkGenericCell(), [0.0] * 27, [0.0] * 3, [0.0] * 3
    sub = reference(0)
    start = 0
    for element_type, cells in mesh.cells.items():
        shape = "".join(c for c in element_type if c.isalpha())
        for e in range(cells.shape[0]):
            cell = grid.GetCell(start + e)
            ids = [cell.GetPointId(i) for i in range(n_corner[shape])]
            # the same point on the straight element, from its corners alone
            linear.SetCellType({"line": 3, "triangle": 5, "quad": 9, "tetra": 10,
                                "hexahedron": 12, "wedge": 13, "pyramid": 14}[shape])
            for i, point_id in enumerate(ids):
                p = straight.points[point_id].tolist()
                linear.GetPoints().SetPoint(i, *(p + [0.0] * (3 - len(p))))
                linear.GetPointIds().SetId(i, point_id)
            linear.EvaluateLocation(sub, pcoords, x, weights)
            cell.EvaluateLocation(sub, pcoords, y, weights)
            if cells.shape[1] > n_corner[shape]:
                expected = _curved(torch.tensor([x[:mesh.dim]], dtype=f64))[0]
                assert np.allclose(y[:mesh.dim], expected.numpy(), atol=1e-12), (element_type, e)
        start += cells.shape[0]

    # cells keep their orientation: counter-clockwise in 2-D (the sizes below are unsigned there) ...
    start = 0
    for element_type, cells in straight.cells.items():
        if element_type2dimension[element_type] == 2 and straight.dim == 2:
            for e in range(cells.shape[0]):
                a, b, c = (np.array(grid.GetPoint(grid.GetCell(start + e).GetPointId(i)))[:2] for i in range(3))
                assert (b - a)[0] * (c - a)[1] - (b - a)[1] * (c - a)[0] > 0, (element_type, e)
        start += cells.shape[0]
    # ... and in 3-D VTK measures them positive, and as large as TensorMesh does
    sizes = vtkCellSizeFilter()
    straight.save(str(tmp_path / "straight.vtkhdf"))
    sizes.SetInputData(_vtk_read(str(tmp_path / "straight.vtkhdf"))[0])
    sizes.Update()
    measured = {1: "Length", 2: "Area", 3: "Volume"}
    assembler = Mass.from_mesh(straight)
    start = 0
    for element_type, cells in straight.cells.items():
        if element_type in assembler.transformation:
            array = vtk_to_numpy(sizes.GetOutput().GetCellData().GetArray(measured[element_type2dimension[element_type]]))
            ours = assembler.transformation[element_type].JxW.sum(dim=1).numpy()
            assert np.allclose(array[start:start + cells.shape[0]], ours, rtol=1e-10), element_type
        start += cells.shape[0]


def test_vtkhdf_time_series_as_vtk_reads_it(tmp_path):
    pytest.importorskip("vtkmodules.vtkIOHDF")
    from vtkmodules.util.numpy_support import vtk_to_numpy

    mesh = _mesh("quad9")
    mesh.register_point_data("is_fixed", mesh.points[:, 0] < 1e-9)
    mesh.field_data["material"] = torch.tensor([210.0, 0.3], dtype=f64)
    path = str(tmp_path / "series.vtkhdf")
    steps = [(0.25 * s, _fields(mesh, s)) for s in range(3)]
    _series(path, mesh, steps)
    perm = None
    for step, (t, fields) in enumerate(steps):
        grid, times = _vtk_read(path, step)
        assert times == [0.0, 0.25, 0.5]
        points = vtk_to_numpy(grid.GetPoints().GetData())
        assert np.array_equal(points[:, :2], mesh.points.numpy()) and not points[:, 2].any()
        data = grid.GetPointData()
        assert np.array_equal(vtk_to_numpy(data.GetArray("p")), fields["point_data"]["p"].numpy())
        u = vtk_to_numpy(data.GetArray("u"))             # a 2-D vector: three components for ParaView
        assert np.array_equal(u[:, :2], fields["point_data"]["u"].numpy()) and not u[:, 2].any()
        grad = vtk_to_numpy(data.GetArray("grad_u")).reshape(-1, 3, 3)
        assert np.array_equal(grad[:, :2, :2], fields["point_data"]["grad_u"].numpy())
        assert np.array_equal(vtk_to_numpy(data.GetArray("z_imag")), fields["point_data"]["z"].imag.numpy())
        assert np.array_equal(vtk_to_numpy(data.GetArray("is_fixed")), mesh.point_data["is_fixed"].numpy())
        assert np.array_equal(vtk_to_numpy(grid.GetCellData().GetArray("rho")), fields["cell_data"]["rho"]["quad9"].numpy())
        field = grid.GetFieldData()
        assert vtk_to_numpy(field.GetArray("energy")).tolist() == [fields["field_data"]["energy"].item()]
        assert np.array_equal(vtk_to_numpy(field.GetArray("table")), fields["field_data"]["table"].numpy())
        assert vtk_to_numpy(field.GetArray("material")).tolist() == [210.0, 0.3]    # time-independent


def test_vtkhdf_partitions_and_quadrature_cloud_as_vtk_reads_them(tmp_path):
    pytest.importorskip("vtkmodules.vtkIOHDF")
    from vtkmodules.util.numpy_support import vtk_to_numpy

    mesh = _mesh("mixed")                    # hexahedra and wedges on [0,3]x[0,1]x[0,1]
    assembler = Mass.from_mesh(mesh)
    volume = sum(float(t.JxW.sum()) for t in assembler.transformation.values())
    path = str(tmp_path / "cloud.vtkhdf")
    steps = [(float(s), dict(point_data={"u": torch.randn(mesh.n_points, 3, dtype=f64)},
                             quadrature_data=_quadrature_fields(assembler, 3, s))) for s in range(3)]
    # the position of every quadrature point, as a field: it must sit on the cloud point of that position
    position = {t: torch.einsum("qb,ebd->eqd", trans.shape_val, trans.element_coords)
                for t, trans in assembler.transformation.items()}
    for _, fields in steps:
        fields["quadrature_data"]["position"] = position
        fields["quadrature_data"]["jxw"] = {t: trans.JxW for t, trans in assembler.transformation.items()}
    _series(path, mesh, steps, quadrature=assembler, partition=_labels(mesh), cell_average=True)
    for step, (t, fields) in enumerate(steps):
        data, times = _vtk_read(path, step)
        assert data.GetClassName() == "vtkPartitionedDataSetCollection" and times == [0.0, 1.0, 2.0]
        assert data.GetNumberOfPartitionedDataSets() == 2
        pieces, cloud = [[data.GetPartition(b, p) for p in range(data.GetNumberOfPartitions(b))] for b in (0, 1)]
        assert len(pieces) == len(cloud) == 2
        # the mesh block: pieces with their numbering in the whole mesh
        ids = np.concatenate([vtk_to_numpy(p.GetPointData().GetArray("orig_nid")) for p in pieces])
        u = np.concatenate([vtk_to_numpy(p.GetPointData().GetArray("u")) for p in pieces])
        assert np.array_equal(u, fields["point_data"]["u"].numpy()[ids])
        assert sum(p.GetNumberOfCells() for p in pieces) == sum(c.shape[0] for c in mesh.cells.values())
        assert all(p.GetCellData().GetArray("alpha_avg") is not None for p in pieces)
        # the cloud block: one vertex per quadrature point, with its field values
        alpha = np.concatenate([vtk_to_numpy(c.GetPointData().GetArray("alpha")) for c in cloud])
        expected = torch.cat([v.reshape(-1) for v in fields["quadrature_data"]["alpha"].values()]).numpy()
        assert alpha.shape == expected.shape and np.allclose(np.sort(alpha), np.sort(expected), rtol=0, atol=0)
        weight = np.concatenate([vtk_to_numpy(c.GetPointData().GetArray("jxw")) for c in cloud])
        assert np.isclose(weight.sum(), volume)
        assert cloud[0].GetPointData().GetArray("sigma").GetNumberOfComponents() == 9
        for c in cloud:
            assert np.allclose(vtk_to_numpy(c.GetPointData().GetArray("position")), vtk_to_numpy(c.GetPoints().GetData()))
        # the cell average, against the cells VTK has: alpha_avg * volume = sum of alpha * weight over the cell
        for piece, c in zip(pieces, cloud):
            average = vtk_to_numpy(piece.GetCellData().GetArray("alpha_avg"))
            cell_id = vtk_to_numpy(c.GetPointData().GetArray("cell_id"))
            a, w = vtk_to_numpy(c.GetPointData().GetArray("alpha")), vtk_to_numpy(c.GetPointData().GetArray("jxw"))
            total = np.bincount(cell_id, a * w, piece.GetNumberOfCells())
            size = np.bincount(cell_id, w, piece.GetNumberOfCells())
            assert np.allclose(average * size, total)
        assert all(c.GetNumberOfCells() == c.GetNumberOfPoints() for c in cloud)


# ------------------------------------------------------------------ #
# found in review
# ------------------------------------------------------------------ #
def _two_type_mesh():
    """Two triangles and two quadrilaterals side by side, and a point (8) of no cell."""
    import meshio
    points = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [2, 0], [2, 1], [3, 0], [3, 1], [9, 9]], dtype=float)
    return Mesh(meshio.Mesh(points, [("triangle", np.array([[0, 1, 2], [0, 2, 3]])),
                                     ("quad", np.array([[1, 4, 2, 5], [4, 6, 5, 7]]))]))


def test_vtkhdf_partition_keeps_element_type_order_and_points_without_cells(tmp_path):
    mesh = _two_type_mesh()
    mesh.register_point_set("lonely", torch.tensor([8]))
    u = torch.arange(9, dtype=f64) + 1
    path = str(tmp_path / "order.vtkhdf")
    # the first piece holds no triangle, and no piece's cells hold point 8
    with VTKHDFWriter(path, mesh, partition={"triangle": torch.tensor([1, 1]), "quad": torch.tensor([0, 0])}) as writer:
        writer.write_step(0.0, point_data={"u": u})
    with VTKHDFReader(path) as reader:
        _assert_same_mesh(reader.mesh, mesh)
        assert torch.equal(reader.point_data("u"), u)
        assert sum(p.n_points for p in reader.read_pieces()) == 9 + 2      # the interface points 1, 2 twice


def test_vtkhdf_append_needs_the_same_cell_average(tmp_path):
    mesh = _mesh("tri3")
    assembler = Mass.from_mesh(mesh)
    trans = assembler.transformation["triangle"]
    step = lambda s: dict(quadrature_data={"a": torch.full((trans.n_elements, trans.n_quadrature), float(s), dtype=f64)})
    for first, second in ((False, True), (True, False)):
        path = str(tmp_path / f"average_{first}.vtkhdf")
        _series(path, mesh, [(0.0, step(0)), (1.0, step(1))], quadrature=assembler, cell_average=first)
        with pytest.raises(ValueError, match="cell_average"):
            _series(path, mesh, [(2.0, step(2))], "a", quadrature=assembler, cell_average=second)
        _series(path, mesh, [(2.0, step(2))], "a", quadrature=assembler, cell_average=first)
        with VTKHDFReader(path) as reader:
            assert reader.n_steps == 3
            for s in range(3):
                assert reader.quadrature_data("a", s)["triangle"].unique().tolist() == [float(s)]
                if first:
                    assert reader.cell_data("a_avg", s)["triangle"].unique().tolist() == [float(s)]


def test_vtkhdf_refuses_arrays_that_would_share_a_name(tmp_path):
    mesh = _mesh("tri3")
    assembler = Mass.from_mesh(mesh)
    trans = assembler.transformation["triangle"]
    a = torch.ones(trans.n_elements, trans.n_quadrature, dtype=f64)
    with VTKHDFWriter(str(tmp_path / "names.vtkhdf"), mesh, quadrature=assembler, cell_average=True) as writer:
        with pytest.raises(ValueError, match="would be stored as 'a_avg'"):
            writer.write_step(0.0, cell_data={"a_avg": torch.zeros(trans.n_elements, dtype=f64)},
                              quadrature_data={"a": a})
        with pytest.raises(ValueError, match="would be stored as 'z_real'"):
            writer.write_step(0.0, point_data={"z": torch.zeros(mesh.n_points, dtype=torch.complex128),
                                               "z_real": torch.zeros(mesh.n_points, dtype=f64)})
        writer.write_step(0.0, quadrature_data={"a": a})


def test_vtkhdf_failed_save_keeps_the_file_that_was_there(tmp_path):
    mesh = _mesh("tri3")
    path = str(tmp_path / "kept.vtkhdf")
    mesh.save(path)
    assembler = Mass.from_mesh(mesh)
    with pytest.raises(ValueError):
        write_vtkhdf(mesh, path, quadrature=assembler, quadrature_data={"a": torch.zeros(3, 3)})
    with pytest.raises(NotImplementedError):
        Mesh.gen_rectangle(0.5, order=3).save(path)
    _assert_same_mesh(Mesh.read(path), mesh)
    assert os.listdir(tmp_path) == ["kept.vtkhdf"]              # and no temporary file


def test_vtkhdf_writer_options_are_checked(tmp_path):
    mesh = _mesh("tri3")
    with pytest.raises(ValueError, match="floating-point"):
        VTKHDFWriter(str(tmp_path / "int.vtkhdf"), mesh, dtype=torch.int32)
    assembler = Mass.from_mesh(mesh)
    moved = _mesh("tri3")
    with torch.no_grad():
        moved.points.mul_(2.0)
    with pytest.raises(ValueError, match="points of the assembler"):
        VTKHDFWriter(str(tmp_path / "moved.vtkhdf"), moved, quadrature=assembler)
    with pytest.raises(ValueError, match="mode"):
        VTKHDFWriter(str(tmp_path / "mode.vtkhdf"), mesh, "r")
    reader = VTKHDFReader(str(_written(mesh, tmp_path / "closed.vtkhdf")))
    reader.close()
    with pytest.raises(ValueError, match="closed"):
        reader.point_data_names


def _written(mesh, path):
    mesh.save(str(path))
    return path


@pytest.mark.parametrize("dim", [2, 3])
def test_vtkhdf_reads_curved_vtk_cells_in_the_right_node_order(dim):
    # cells written by VTK in its own ordering (see make_fixtures.py): node i
    # of a cell sits at curved(X_i), X the straight reference cell. With the
    # nodes on the right shape functions, the element maps every point X of
    # the reference cell to curved(X); any other assignment of the edge and
    # face nodes does not. Needs no VTK, so it guards the ordering everywhere.
    mesh = Mesh.read(_vtk_file(f"quadratic_{dim}d")).double()
    expected = {2: ["triangle6", "quad9"], 3: ["tetra10", "hexahedron27", "wedge18"]}[dim]
    assert list(mesh.cells.keys()) == expected
    mesh.check_node_ordering()
    straight = mesh.point_data["X"].double()[:, :dim]
    # (VTK stored the coordinates in single precision)
    assert torch.allclose(mesh.points, _curved(straight), rtol=1e-5)
    assembler = Mass.from_mesh(mesh, quadrature_order=4)
    for element_type in expected:
        trans = assembler.transformation[element_type]
        at = lambda nodal: torch.einsum("qb,ebd->eqd", trans.shape_val, nodal[trans.elements])
        assert torch.allclose(at(mesh.points)[0], _curved(at(straight)[0]), rtol=1e-5), element_type
        assert bool((torch.linalg.det(trans.jacobian) > 0).all()), element_type    # not mirrored
    # the reference cells (sizes 1/2, 1 and 1/6, 1, 1/2) are scaled by 0.4 before they are curved
    flat = Mesh.read(_vtk_file(f"quadratic_{dim}d")).double()
    with torch.no_grad():
        flat.points.copy_(straight)
    sizes = [float(t.JxW.sum()) for t in Mass.from_mesh(flat).transformation.values()]
    assert sizes == pytest.approx([0.4 ** dim * s for s in {2: [0.5, 1.0], 3: [1 / 6, 1.0, 0.5]}[dim]])


def test_vtkhdf_append_after_a_cut_first_step(tmp_path):
    # killed inside the very first write_step: the mesh data and half a step are there, NSteps is 0
    mesh = _mesh("tri3")
    mesh.register_point_data("material", torch.arange(mesh.n_points))
    mesh.field_data["E"] = torch.tensor([210.0])
    path = str(tmp_path / "first.vtkhdf")
    u = torch.randn(mesh.n_points, 2, dtype=f64)
    step = lambda s: dict(point_data={"u": u + s}, field_data={"energy": torch.tensor(float(s))})
    _series(path, mesh, [(0.0, step(0))])
    with h5py.File(path, "r+") as f:
        steps = f["VTKHDF/Steps"]
        for dataset in steps.values():
            if isinstance(dataset, h5py.Dataset):
                dataset.resize(0, axis=0)
        steps.attrs["NSteps"] = np.int64(0)
    with VTKHDFReader(path) as reader:
        assert reader.n_steps == 0 and "u" not in reader.point_data_names      # not data yet
        assert torch.equal(reader.mesh.point_data["material"], mesh.point_data["material"])
    _series(path, mesh, [(0.0, step(0)), (1.0, step(1))], "a")
    _series(path, mesh, [(2.0, step(2))], "a")           # and once more, now with static field data in the file
    with VTKHDFReader(path) as reader:
        assert reader.times.tolist() == [0.0, 1.0, 2.0]
        for s in range(3):
            assert torch.equal(reader.point_data("u", s), u + s)
            assert reader.field_data("energy", s).item() == s
            assert reader.field_data("E", s).tolist() == [210.0]
        assert torch.equal(reader.read_step(2).point_data["material"], mesh.point_data["material"])
    with h5py.File(path, "r+") as f:                     # a step table that lost rows cannot be repaired
        f["VTKHDF/Steps/PointDataOffsets/u"].resize(1, axis=0)
    with pytest.raises(ValueError, match="damaged"):
        VTKHDFWriter(path, mesh, "a")


def test_vtkhdf_distributed_mesh_as_partition(tmp_path):
    mesh = _mesh("tet4")
    distributed = mesh.partition(num_parts=3)
    u = torch.randn(mesh.n_points, 3, dtype=f64)
    path = str(tmp_path / "distributed.vtkhdf")
    with VTKHDFWriter(path, mesh, partition=distributed, dtype=torch.float32,
                      quadrature=Mass.from_mesh(mesh)) as writer:
        writer.write_step(0.0, point_data={"u": u})
    with VTKHDFReader(path) as reader:
        assert reader.n_pieces == sum(s is not None for s in distributed.submeshes)
        assert torch.equal(reader.point_data("u"), u.float())
        assert torch.equal(reader.mesh.points, mesh.points.float())
        for t in mesh.cells.keys():
            assert torch.equal(reader.mesh.cells[t], mesh.cells[t])
        assert sorted(p.n_points for p in reader.read_pieces()) == \
            sorted(s.n_points for s in distributed.submeshes if s is not None)


def test_vtkhdf_cell_data_on_some_element_types(tmp_path):
    mesh = _mesh("mixed")                    # hexahedra and wedges
    rho = torch.rand(mesh.cells["wedge"].shape[0], dtype=f64)
    count = torch.arange(mesh.cells["wedge"].shape[0]) + 1
    path = str(tmp_path / "partial.vtkhdf")
    with VTKHDFWriter(path, mesh) as writer:
        with pytest.raises(ValueError, match="several element types"):
            writer.write_step(0.0, cell_data={"rho": rho})
        writer.write_step(0.0, cell_data={"rho": {"wedge": rho}, "count": {"wedge": count}})
    with VTKHDFReader(path) as reader:
        assert list(reader.cell_data("rho").keys()) == ["wedge"]
        assert torch.equal(reader.cell_data("rho")["wedge"], rho)
        assert torch.equal(reader.read_step().cell_data["count"]["wedge"], count)
    with h5py.File(path, "r") as f:          # for VTK: nan (0 for integers) on the other cells
        n_hex = mesh.cells["hexahedron"].shape[0]
        assert np.isnan(f["VTKHDF/CellData/rho"][:n_hex]).all() and not f["VTKHDF/CellData/count"][:n_hex].any()


def test_vtkhdf_read_block_and_masks_of_a_file_without_metadata(tmp_path):
    cloud = read_vtkhdf(_vtk_file("pdc_temporal"), step=1, block="Cloud")
    assert cloud.cells["vertex"].shape == (6, 1) and cloud.point_data["u"][:, 0].tolist() == [0.5, 1.5, 2.5] * 2
    # without the /TensorMesh group, masks are told by their name, as Mesh does for other formats
    mesh = _mesh("tri3")
    mesh.register_point_data("is_left", mesh.points[:, 0] < 1e-9)
    path = str(tmp_path / "bare.vtkhdf")
    mesh.save(path)
    with h5py.File(path, "r+") as f:
        del f["TensorMesh"]
    back = Mesh.read(path)
    assert back.point_data["is_left"].dtype == torch.bool
    assert torch.equal(back.point_data["is_left"], mesh.point_data["is_left"])
    for t in mesh.cells.keys():
        assert torch.equal(back.cells[t], mesh.cells[t])


def test_vtkhdf_unlocked_file_can_be_read_while_it_is_written(tmp_path):
    import subprocess
    import sys
    if os.environ.get("HDF5_USE_FILE_LOCKING"):
        pytest.skip("HDF5_USE_FILE_LOCKING overrides the locking option")
    mesh = _mesh("tri3")
    u = torch.zeros(mesh.n_points, dtype=f64)
    look = "import h5py, sys; print(int(h5py.File(sys.argv[1], 'r')['VTKHDF/Steps'].attrs['NSteps']))"
    path = str(tmp_path / "live.vtkhdf")
    with VTKHDFWriter(path, mesh, locking=False) as writer:
        writer.write_step(0.0, point_data={"u": u})
        writer.write_step(1.0, point_data={"u": u})
        seen = subprocess.run([sys.executable, "-c", look, path], capture_output=True, text=True)
    assert seen.returncode == 0 and seen.stdout.strip() == "2", seen.stderr
