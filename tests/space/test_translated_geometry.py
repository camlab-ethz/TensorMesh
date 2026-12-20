"""Geometry of meshes far from the origin, in single precision.

The Jacobians are formed from coordinates relative to a vertex of each cell
(:func:`tensormesh.space.tables.jacobian`), so a rigid translation of a mesh
in ``float32`` costs no accuracy in anything derived from them: the weights,
values and derivatives of the evaluators, the facet weights, normals and
jumps of the traces, and interpolation. Each is compared with the same
computation in ``float64`` on the same stored ``float32`` coordinates, for
curved meshes of order 2 translated by up to ``2^19``. Contracting the
absolute coordinates instead lost digits in proportion to the translation
(relative errors of 1e-2 to 6e-2 at ``2^16``, 0.1 to 0.6 at ``2^19``).
"""
import pytest
import torch

from tensormesh.space import FunctionSpace

from . import _reference as R

SHIFTS = [0.0, 2.0 ** 16, 2.0 ** 19]
TOL = 5e-6          # float32 round-off of these computations is below 1e-6 at any translation


def mesh(D):
    return R.grid_mesh(D, 2, 107, n=(2, 2) if D == 2 else (1,), curved=True)


def rel(a, b):
    return float((a.double() - b.double()).abs().max() / b.double().abs().max())


@pytest.mark.parametrize("shift", SHIFTS)
@pytest.mark.parametrize("family", ["RT", "N1curl"])
@pytest.mark.parametrize("D", [2, 3])
def test_evaluators_of_a_translated_mesh_in_single_precision(D, family, shift):
    base = mesh(D)
    p32 = (base.points + shift).to(torch.float32)              # the stored single-precision coordinates
    V = FunctionSpace(base, family, 2)
    u = torch.randn(V.n_dofs, generator=torch.Generator().manual_seed(5), dtype=torch.float64)
    der = V.derivative
    ev32, ev64 = V.evaluator(5), V.evaluator(5)
    ev32.update_points(p32)
    ev64.update_points(p32.double())
    for what, a, b in (("JxW", ev32.JxW, ev64.JxW), ("value", ev32.value(u.float()), ev64.value(u)),
                       (der, getattr(ev32, der)(u.float()), getattr(ev64, der)(u))):
        assert a.dtype == torch.float32
        assert rel(a, b) < TOL, (what, rel(a, b))
    facets = base.entities.interior_facets
    tr32, tr64 = V.trace(facets, 4), V.trace(facets, 4)
    tr32.update_points(p32)
    tr64.update_points(p32.double())
    for what in ("FxW", "normal"):
        assert rel(getattr(tr32, what), getattr(tr64, what)) < TOL, (what, rel(getattr(tr32, what), getattr(tr64, what)))
    minus, plus, n = tr32.value(u.float(), "minus"), tr32.value(u.float(), "plus"), tr32.normal
    normal_jump = ((minus - plus) * n).sum(-1, keepdim=True)
    jump = normal_jump if family == "RT" else (minus - plus) - normal_jump * n     # the conforming component
    assert float(jump.abs().max() / minus.abs().max()) < TOL, float(jump.abs().max() / minus.abs().max())


@pytest.mark.parametrize("shift", SHIFTS)
@pytest.mark.parametrize("family", ["RT", "N1curl"])
@pytest.mark.parametrize("D", [2, 3])
def test_interpolation_on_a_translated_mesh_in_single_precision(D, family, shift):
    m32, m64 = mesh(D).to(torch.float32), mesh(D)
    with torch.no_grad():
        m32.points.add_(shift)
        m64.points.copy_(m32.points.double())
    c = torch.tensor([0.3, -0.7, 0.5][:D])

    def constant(x):                                           # exact at any point: only the geometry enters
        return c.to(x).expand(x.shape[0], D)
    u32 = FunctionSpace(m32, family, 2).interpolate(constant)
    u64 = FunctionSpace(m64, family, 2).interpolate(constant)
    assert u32.dtype == torch.float32
    assert rel(u32, u64) < TOL, rel(u32, u64)
