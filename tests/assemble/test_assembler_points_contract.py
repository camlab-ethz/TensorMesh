"""The assemblers under the update_points() contract of their Transformations.

Called with ``points=``, an assembler calls ``update_points`` on every Transformation it holds; without, it
uses the points held as they are. Each test compares the result with a fresh assembler on a fresh mesh of the
final points: after an in-place edit of ``mesh.points`` (which ``from_mesh`` shares), with a new tensor, and
after ``update_points`` through ``asm.transformation``. A float32 assembler called with float64 points gives
what a float64 one gives, and a compiled NodeAssembler follows a cast.
"""

import math

import meshio
import pytest
import torch

from tensormesh import (ElementAssembler, FacetAssembler, FacetBilinearAssembler, Field, Mesh,
                        MixedElementAssembler, NodeAssembler)
from tensormesh.assemble import (ContactAssembler, DruckerPragerPlasticity, J2Plasticity,
                                 LaplaceElementAssembler, MassElementAssembler, NeoHookeanModel,
                                 const_node_assembler)
from tensormesh.element.element_type import element_type2element, element_type2order
from tensormesh.mesh.mesh import local_facets

f32, f64 = torch.float32, torch.float64
DTYPES = [f64, f32]
TOLERANCE = {f64: 1e-12, f32: 2e-5}


def _cells(element_type, dtype=f64, n=3, shift=0.0):
    """Points and connectivity of n curved, stretched cells; every cell has its own nodes."""
    ref = element_type2element(element_type).get_basis(order=element_type2order[element_type], dtype=f64)
    d = ref.shape[1]
    cells = []
    for k in range(n):
        y = (ref * torch.tensor([1.0 + 0.3 * k, 0.8 + 0.1 * k, 1.2][:d], dtype=f64)
             + torch.tensor([2.0 * k + shift, 0.5 * k, -0.25 * k][:d], dtype=f64))
        y = y + 0.06 * torch.sin(math.pi * ref).prod(-1, keepdim=True)
        y[:, 0] += 0.1 * ref[:, 1]
        cells.append(y)
    points = torch.cat(cells).to(dtype)
    return points, torch.arange(points.shape[0]).reshape(n, ref.shape[0])


def _blocks(types, dtype):
    """Points and {element_type: connectivity} of two cells of each type, side by side."""
    parts, cells, offset = [], {}, 0
    for i, element_type in enumerate(types):
        points, elements = _cells(element_type, dtype, n=2, shift=12.0 * i)
        parts.append(points)
        cells[element_type] = elements + offset
        offset += points.shape[0]
    return torch.cat(parts), cells


def _moved(points):
    """Other coordinates for the same nodes, as a new tensor: a stretch, a shift and a bend."""
    d, p = points.shape[1], points.detach().double()
    q = p * torch.tensor([2.0, 3.0, 1.5][:d], dtype=f64, device=p.device) + 0.3
    q[:, 0] += 0.05 * torch.sin(p[:, -1])
    return q.to(points.dtype)


def _mesh(points, cells):
    mesh = Mesh(meshio.Mesh(points.detach().double().cpu().numpy(),
                            [(element_type, c.numpy()) for element_type, c in cells.items()]))
    return mesh.to(points.dtype) if points.dtype != f64 else mesh


def _every_facet(mesh):
    """A side set of every facet of every cell (the cells share no nodes)."""
    elements = mesh.elements()
    if isinstance(elements, torch.Tensor):
        elements = {mesh.default_element_type: elements}
    out = {}
    for element_type, value in elements.items():
        n_cell, n_facet = value.shape[0], len(local_facets(element_type))
        out[element_type] = torch.stack([torch.arange(n_cell).repeat_interleave(n_facet),
                                         torch.arange(n_facet).repeat(n_cell)], 1)
    return out


class Source(NodeAssembler):
    def forward(self, x, v):
        return (x * x).sum(-1) * v


class Flux(FacetAssembler):
    def forward(self, v, n):
        return v[..., :, None] * n[..., None, :]  # the integral of n v over the facets


class FacetMass(FacetBilinearAssembler):
    def forward(self, u, v):
        return u * v


class Contact(ContactAssembler):
    def element_energy(self, x):
        return 0.5 * (x * x).sum(-1)


def _taylor_hood(mesh):
    order = max(element_type2order[element_type] for element_type in mesh.cells)

    class TaylorHood(MixedElementAssembler):
        fields = [Field(trial="u", test="v", order=order), Field(trial="p", test="q", order=1)]

        def forward(self, gradu, p, gradv, q):
            return (gradu * gradv).sum() + p * q + q * gradu.sum()

    return TaylorHood.from_mesh(mesh)


Const = const_node_assembler(1.0)
HOLDERS = {
    "Laplace": (LaplaceElementAssembler.from_mesh, lambda A, p: A(points=p).to_dense()),
    "Laplace batch_size=1": (LaplaceElementAssembler.from_mesh,
                             lambda A, p: A(points=p, batch_size=1).to_dense()),
    "Mass": (MassElementAssembler.from_mesh, lambda A, p: A(points=p).to_dense()),
    "Mass.energy": (MassElementAssembler.from_mesh,
                    lambda A, p: A.energy(points=p, func=lambda x: 0.5 * (x * x).sum(-1))),
    "Node": (Const.from_mesh, lambda A, p: A(points=p)),
    "Node batch_size=-1": (Const.from_mesh, lambda A, p: A(points=p, batch_size=-1)),
    "Node x-source": (Source.from_mesh, lambda A, p: A(points=p)),
    "Node compiled": (lambda m: Const.from_mesh(m).compile(), lambda A, p: A(points=p)),
    "Facet": (lambda m: Flux.from_mesh(m, boundary_mask=_every_facet(m)), lambda A, p: A(points=p)),
    "FacetBilinear": (lambda m: FacetMass.from_mesh(m, boundary_mask=_every_facet(m)),
                      lambda A, p: A(points=p).to_dense()),
    "Contact.energy": (lambda m: Contact.from_mesh(m, boundary_mask=_every_facet(m)),
                       lambda A, p: A.energy(points=p)),
    "Mixed": (_taylor_hood, lambda A, p: A(points=p).to_dense()),
}
MESHES = {
    "triangle6": lambda dtype: (lambda p, e: (p, {"triangle6": e}))(*_cells("triangle6", dtype)),
    "hexahedron": lambda dtype: (lambda p, e: (p, {"hexahedron": e}))(*_cells("hexahedron", dtype)),
    "triangle+quad": lambda dtype: _blocks(["triangle", "quad"], dtype),
}


def _rel(got, ref):
    got, ref = got.detach().double().cpu(), ref.detach().double().cpu()
    assert got.shape == ref.shape
    return float((got - ref).abs().max()) / (float(ref.abs().max()) or 1.0)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("where", MESHES)
@pytest.mark.parametrize("holder", HOLDERS)
def test_the_assemblers_follow_new_points(holder, where, dtype):
    build, call = HOLDERS[holder]
    points, cells = MESHES[where](dtype)
    for case in ("edit mesh.points, points=mesh.points", "points=new tensor",
                 "update_points(new tensor), no points", "edit mesh.points, update_points, no points"):
        mesh = _mesh(points, cells)
        A = build(mesh)
        call(A, None)  # geometry cached
        if case.startswith("edit"):
            with torch.no_grad():
                mesh.points.copy_(_moved(mesh.points))
            final = mesh.points
        else:
            final = _moved(mesh.points)
        if "update_points" in case:
            for trans in A.transformation.values():
                trans.update_points(final)
            out = call(A, None)
        else:
            out = call(A, final)
        expected = call(build(_mesh(final, cells)), None)
        assert _rel(out, expected) <= TOLERANCE[dtype], case


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("element_type", ["triangle6", "hexahedron"])
def test_neo_hookean_energy_after_update_points(element_type, dtype):
    points, elements = _cells(element_type, dtype)
    cells = {element_type: elements}
    u = 1e-2 * torch.randn(points.shape, generator=torch.Generator().manual_seed(7), dtype=f64).to(dtype)
    new = _moved(points)
    expected = NeoHookeanModel.from_mesh(_mesh(new, cells)).energy(u)
    A = NeoHookeanModel.from_mesh(_mesh(points, cells))
    A.energy(u)
    for trans in A.transformation.values():  # energy(u) takes no points=
        trans.update_points(new)
    assert _rel(A.energy(u), expected) <= TOLERANCE[dtype]
    B = NeoHookeanModel.from_mesh(_mesh(points, cells))
    B.energy(u)
    ElementAssembler.energy(B, points=new, point_data={"displacement": u})
    assert _rel(B.energy(u), expected) <= TOLERANCE[dtype]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("model", [J2Plasticity, DruckerPragerPlasticity])
def test_plasticity_models_after_the_contract(model, dtype):
    points, elements = _cells("hexahedron", dtype)
    cells = {"hexahedron": elements}
    u = 1e-2 * torch.randn(points.shape, generator=torch.Generator().manual_seed(7), dtype=f64).to(dtype)
    mesh = _mesh(points, cells)
    A = model.from_mesh(mesh)
    if model is DruckerPragerPlasticity:
        A.mean_stress(u)
    with torch.no_grad():
        mesh.points.copy_(_moved(mesh.points))
    if model is J2Plasticity:
        for trans in A.transformation.values():
            trans.update_points(mesh.points)
    else:
        A.energy(points=mesh.points, point_data={"displacement": u}, element_data=A.element_data_from_history())
    R = model.from_mesh(_mesh(mesh.points, cells))
    if model is DruckerPragerPlasticity:
        assert _rel(A.mean_stress(u), R.mean_stress(u)) <= TOLERANCE[dtype]
    A.update_state(u)
    R.update_state(u)
    for key, value in R.history["hexahedron"].items():
        assert float(value.abs().max()) > 0, key
        assert _rel(A.history["hexahedron"][key], value) <= TOLERANCE[dtype], key


@pytest.mark.parametrize("holder", ["Laplace", "Node", "Node compiled", "Facet", "Mixed"])
@pytest.mark.parametrize("where", MESHES)
def test_a_float32_assembler_called_with_float64_points(holder, where):
    build, call = HOLDERS[holder]
    points, cells = MESHES[where](f32)
    A = build(_mesh(points, cells))
    call(A, None)
    new = _moved(points).double()
    out = call(A, new)
    expected = call(build(_mesh(new, cells)), None)
    assert out.dtype == f64
    if holder == "Mixed":  # its per-field tables stay those of the float32 mesh, cast
        assert _rel(out, expected) <= TOLERANCE[f32]
    else:
        assert _rel(out, expected) <= TOLERANCE[f64]


@pytest.mark.parametrize("start", DTYPES)
@pytest.mark.parametrize("where", ["triangle6", "hexahedron"])  # the compiled call takes one element type
def test_a_compiled_node_assembler_follows_a_cast(where, start):
    other = f32 if start == f64 else f64
    points, cells = MESHES[where](start)
    A = Const.from_mesh(_mesh(points, cells)).compile()
    B = Const.from_mesh(_mesh(points, cells))
    A(), B()
    A.to(other), B.to(other)
    out, expected = A(), B()
    assert out.dtype == expected.dtype == other
    assert _rel(out, expected) <= TOLERANCE[f32]
    A.to(start), B.to(start)
    assert A().dtype == start


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_a_compiled_node_assembler_follows_a_move_to_cuda():
    points, elements = _cells("triangle6")
    mesh = _mesh(points, {"triangle6": elements})
    A = Const.from_mesh(mesh).compile()
    A()
    A.to("cuda")
    out = A()
    assert out.is_cuda
    assert _rel(out, Const.from_mesh(mesh.to("cuda"))()) <= TOLERANCE[f64]
