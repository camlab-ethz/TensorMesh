"""Write the VTKHDF fixtures of this folder with VTK's own ``vtkHDFWriter``.

    python make_fixtures.py        # needs the ``vtk`` package (written with VTK 9.7.2)

Every dataset is a quadrilateral and a triangle on five points (``mesh``) or
three vertices (``cloud``), with the point vector ``u``, the cell scalar
``c`` and the field value ``energy``; at time ``t`` they hold
``u[i] = (t + i, 0, 0)``, ``c[i] = 10 t + i`` and ``energy = 100 + t``. The
second piece of the partitioned files is the first one shifted by 3 in x.

* ``ug_static.vtkhdf``    one UnstructuredGrid, no time steps;
* ``ug_temporal.vtkhdf``  the same at the times 0, 0.5, 1.5 (VTK writes the
  geometry again at every step);
* ``pds_temporal.vtkhdf`` two pieces (a vtkPartitionedDataSet), 3 steps;
* ``pdc_temporal.vtkhdf`` a vtkPartitionedDataSetCollection with the blocks
  ``Mesh`` and ``Cloud``, two pieces each, 3 steps.

Two more files hold curved cells of order 2, one of each type, in the node
ordering of VTK itself: the nodes of a cell are the reference nodes VTK
reports (``vtkCell::GetParametricCoords``), shifted by 2 in x from cell to
cell and scaled by 0.4 (the point vector ``X``), and then moved by the
quadratic map ``curved`` (the coordinates). A reader that gets the ordering of the edge and face
nodes wrong does not reproduce that map.

* ``quadratic_2d.vtkhdf``  a triangle6 and a quad9;
* ``quadratic_3d.vtkhdf``  a tetra10, a hexahedron27 and a wedge18.
"""
import os

from vtkmodules.util.vtkAlgorithm import VTKPythonAlgorithmBase
from vtkmodules.vtkCommonCore import vtkDoubleArray, vtkPoints
from vtkmodules.vtkCommonDataModel import (
    VTK_BIQUADRATIC_QUAD, VTK_BIQUADRATIC_QUADRATIC_WEDGE, VTK_QUADRATIC_TETRA, VTK_QUADRATIC_TRIANGLE,
    VTK_TRIQUADRATIC_HEXAHEDRON, vtkGenericCell,
    VTK_QUAD, VTK_TRIANGLE, VTK_VERTEX, vtkCompositeDataSet, vtkDataAssembly, vtkDataObject,
    vtkPartitionedDataSet, vtkPartitionedDataSetCollection, vtkUnstructuredGrid)
from vtkmodules.vtkCommonExecutionModel import vtkStreamingDemandDrivenPipeline as SDDP
from vtkmodules.vtkIOHDF import vtkHDFWriter

HERE = os.path.dirname(os.path.abspath(__file__))
TIMES = [0.0, 0.5, 1.5]


def grid(shift=0.0, t=0.0, cloud=False):
    g = vtkUnstructuredGrid()
    points = vtkPoints()
    if cloud:
        xyz = [(0.2 + shift, 0.2, 0), (0.6 + shift, 0.3, 0), (0.4 + shift, 0.7, 0)]
    else:
        xyz = [(shift, 0, 0), (1 + shift, 0, 0), (1 + shift, 1, 0), (shift, 1, 0), (2 + shift, 0.5, 0)]
    for p in xyz:
        points.InsertNextPoint(*p)
    g.SetPoints(points)
    if cloud:
        for i in range(3):
            g.InsertNextCell(VTK_VERTEX, 1, [i])
    else:
        g.InsertNextCell(VTK_QUAD, 4, [0, 1, 2, 3])
        g.InsertNextCell(VTK_TRIANGLE, 3, [1, 4, 2])
    u = vtkDoubleArray()
    u.SetName("u")
    u.SetNumberOfComponents(3)
    for i in range(len(xyz)):
        u.InsertNextTuple3(t + i, 0.0, 0.0)
    g.GetPointData().AddArray(u)
    c = vtkDoubleArray()
    c.SetName("c")
    for i in range(g.GetNumberOfCells()):
        c.InsertNextValue(10 * t + i)
    g.GetCellData().AddArray(c)
    energy = vtkDoubleArray()
    energy.SetName("energy")
    energy.InsertNextValue(100 + t)
    g.GetFieldData().AddArray(energy)
    return g


def partitioned(t, cloud=False):
    pds = vtkPartitionedDataSet()
    pds.SetNumberOfPartitions(2)
    pds.SetPartition(0, grid(0.0, t, cloud))
    pds.SetPartition(1, grid(3.0, t, cloud))
    return pds


def build(kind, t=0.0):
    if kind == "ug":
        return grid(t=t)
    if kind == "pds":
        return partitioned(t)
    pdc = vtkPartitionedDataSetCollection()
    pdc.SetNumberOfPartitionedDataSets(2)
    assembly = vtkDataAssembly()
    assembly.SetRootNodeName("Assembly")
    for index, name in enumerate(["Mesh", "Cloud"]):
        pdc.SetPartitionedDataSet(index, partitioned(t, cloud=name == "Cloud"))
        pdc.GetMetaData(index).Set(vtkCompositeDataSet.NAME(), name)
        assembly.AddDataSetIndex(assembly.AddNode(name), index)
    pdc.SetDataAssembly(assembly)
    return pdc


class Source(VTKPythonAlgorithmBase):
    """A pipeline source with time steps, which is what makes vtkHDFWriter write them."""

    def __init__(self, kind):
        super().__init__(nInputPorts=0, nOutputPorts=1, outputType={
            "ug": "vtkUnstructuredGrid", "pds": "vtkPartitionedDataSet",
            "pdc": "vtkPartitionedDataSetCollection"}[kind])
        self.kind = kind

    def RequestInformation(self, request, inInfo, outInfo):
        info = outInfo.GetInformationObject(0)
        info.Remove(SDDP.TIME_STEPS())
        for t in TIMES:
            info.Append(SDDP.TIME_STEPS(), t)
        info.Set(SDDP.TIME_RANGE(), [TIMES[0], TIMES[-1]], 2)
        return 1

    def RequestData(self, request, inInfo, outInfo):
        info = outInfo.GetInformationObject(0)
        t = info.Get(SDDP.UPDATE_TIME_STEP()) if info.Has(SDDP.UPDATE_TIME_STEP()) else TIMES[0]
        output = vtkDataObject.GetData(outInfo, 0)
        output.ShallowCopy(build(self.kind, t))
        output.GetInformation().Set(vtkDataObject.DATA_TIME_STEP(), t)
        return 1


for kind, temporal in [("ug", False), ("ug", True), ("pds", True), ("pdc", True)]:
    writer = vtkHDFWriter()
    writer.SetFileName(os.path.join(HERE, f"{kind}_{'temporal' if temporal else 'static'}.vtkhdf"))
    writer.SetChunkSize(16)     # the default of 25000 rows makes megabyte files of these few numbers
    if temporal:
        source = Source(kind)
        writer.SetInputConnection(source.GetOutputPort())
        writer.SetWriteAllTimeSteps(True)
    else:
        writer.SetInputData(build(kind))
    assert writer.Write() == 1


SCALE = 0.4     # keeps the cells where the map does not fold over


def curved(x, dim):
    """The quadratic map of the ``quadratic_*`` files (the tests apply the same one)."""
    y = list(x)
    y[0] += 0.15 * x[1] ** 2 + 0.1 * x[0] * x[1]
    y[1] += 0.2 * x[0] ** 2 - 0.05 * x[0] * x[1]
    if dim == 3:
        y[2] += 0.1 * x[0] * x[2] + 0.15 * x[1] ** 2
        y[0] += 0.1 * x[2] ** 2
    return y


for dim, cell_types in [(2, [VTK_QUADRATIC_TRIANGLE, VTK_BIQUADRATIC_QUAD]),
                        (3, [VTK_QUADRATIC_TETRA, VTK_TRIQUADRATIC_HEXAHEDRON, VTK_BIQUADRATIC_QUADRATIC_WEDGE])]:
    g = vtkUnstructuredGrid()
    points = vtkPoints()
    straight = vtkDoubleArray()
    straight.SetName("X")
    straight.SetNumberOfComponents(3)
    for index, cell_type in enumerate(cell_types):
        cell = vtkGenericCell()
        cell.SetCellType(cell_type)
        n = cell.GetNumberOfPoints()
        reference = cell.GetParametricCoords()
        ids = []
        for i in range(n):
            x = [SCALE * (reference[3 * i] + 2.0 * index), SCALE * reference[3 * i + 1], SCALE * reference[3 * i + 2]]
            ids.append(points.InsertNextPoint(*curved(x, dim)))
            straight.InsertNextTuple3(*x)
        g.InsertNextCell(cell_type, n, ids)
    g.SetPoints(points)
    g.GetPointData().AddArray(straight)
    writer = vtkHDFWriter()
    writer.SetFileName(os.path.join(HERE, f"quadratic_{dim}d.vtkhdf"))
    writer.SetChunkSize(16)
    writer.SetInputData(g)
    assert writer.Write() == 1
