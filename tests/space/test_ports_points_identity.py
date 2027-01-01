"""Which points tensor a port checks: the one its quantities were computed at, compared as an object.

A port computes its quantities (vector and norms; columns and Gram matrix) at construction and in
``update_points`` only, and checks before each use that the nodes of its facets did not move since: by the version
counter of the points tensor its facet assembler holds, the coordinates being compared once the counter moved. The
counter was read on whatever tensor was held then, so another tensor showing the recorded number passed: a deep
copy of the port (its points start a version counter of their own) after a change of its points, or other points
given to its facet assembler; the old quantities were served for moved points. The port now holds the tensor it
recorded and uses the counter only for that one; for any other tensor the coordinates are compared.

* Another tensor at the recorded version with moved coordinates: refused; with the same coordinates: accepted,
  and then followed (its in-place changes are seen, those of the tensor it replaced are not).
* A deep copy of a port whose points moved after it recorded them at version 1: refused, as the original is;
  copies (shallow and deep) of an unchanged port serve its quantities and see later changes of their points.
* Copies keep the attributes that a subclass keeps in ``__slots__``.
"""
import copy

import pytest
import torch

from tensormesh.mesh import structured_box
from tensormesh.space import (FunctionSpace, MultiModeWavePort, TimeHarmonicMaxwell, WavePort, rectangular_modes,
                              rectangular_te)

A, B, L = 2.0, 1.0, 1.0
WALLS = ["xmin", "xmax", "ymin", "ymax"]
KINDS = ["WavePort", "MultiModeWavePort"]


def _mesh(scale=1.0):
    mesh = structured_box((0, 0, 0), (A, B, L), cells=(4, 2, 2))
    if scale != 1.0:
        with torch.no_grad():
            mesh.points.mul_(scale)
    return mesh


def _port(kind, mesh):
    vol = TimeHarmonicMaxwell.from_spaces({"E": FunctionSpace(mesh, "N1curl", 1)})
    if kind == "WavePort":
        mode, _ = rectangular_te(1, 0, (0, 0, 0), (A, 0, 0), (0, B, 0))
        return WavePort(vol, "zmin", mode, dirichlet=WALLS)
    return MultiModeWavePort(vol, "zmin", rectangular_modes((0, 0, 0), (A, 0, 0), (0, B, 0), 1), dirichlet=WALLS)


def _quantities(port):
    return (port.vector, port.norm) if isinstance(port, WavePort) else (port.columns, port.gram)


def _evaluator(port):
    return port._asm._evaluators[0]


def _refused(port, match="changed.*update_points"):
    with pytest.raises(ValueError, match=match):
        _quantities(port)


def _same(port, values):
    for now, before in zip(_quantities(port), values):
        assert torch.equal(now, before)


# catches: another points tensor at the recorded version (0, as any new tensor) passed the check: the port served
# its quantities for the old points while port.x and the facet geometry followed the new ones
@pytest.mark.parametrize("kind", KINDS)
def test_other_points_at_the_recorded_version_are_compared(kind):
    port = _port(kind, _mesh())
    held = _evaluator(port).points
    moved = 2 * held
    assert moved._version == held._version
    _evaluator(port).update_points(moved)
    _refused(port, "changed in a new points tensor after .*update_points")


@pytest.mark.parametrize("kind", KINDS)
def test_another_tensor_with_the_same_coordinates_is_accepted_and_followed(kind):
    port = _port(kind, _mesh())
    values = [q.clone() for q in _quantities(port)]
    held = _evaluator(port).points
    other = held.clone()
    _evaluator(port).update_points(other)
    _same(port, values)
    with torch.no_grad():
        held.mul_(2)                                               # no longer the port's points
    _same(port, values)
    with torch.no_grad():
        other.mul_(1.1)
    _refused(port)


# catches: a deep copy of a port whose points moved after it recorded them at version 1: the copied points start
# at version 1 too, so the copy passed the check that the original fails, and served the old quantities
@pytest.mark.parametrize("kind", KINDS)
def test_a_deep_copy_of_a_port_whose_points_moved(kind):
    mesh = _mesh()
    port = _port(kind, mesh)
    with torch.no_grad():
        mesh.points.mul_(1.05)
    port.update_points()                                           # recorded after one change
    with torch.no_grad():
        mesh.points.mul_(1.1)
    _refused(port)
    copied = copy.deepcopy(port)
    _refused(copied)
    copied.update_points()
    fresh = _port(kind, _mesh(1.05 * 1.1))
    for now, expected in zip(_quantities(copied), _quantities(fresh)):
        assert torch.allclose(now, expected, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("copier", ["copy", "deepcopy"])
def test_copies_of_an_unchanged_port(kind, copier):
    port = _port(kind, _mesh())
    values = [q.clone() for q in _quantities(port)]
    other = getattr(copy, copier)(port)
    _same(other, values)                                           # its coordinates compared once, accepted
    _same(port, values)
    with torch.no_grad():
        _evaluator(other).points.mul_(1.1)
    _refused(other)
    if copier == "copy":                                           # a shallow copy shares the facet assembler
        _refused(port)
    else:
        _same(port, values)


class _Labelled(WavePort):
    __slots__ = ("label",)


# catches: a copy without the attributes that a subclass keeps in __slots__, dropped by a copy state made of the
# instance dictionary alone
@pytest.mark.parametrize("copier", ["copy", "deepcopy"])
def test_copies_keep_the_slots_of_a_subclass(copier):
    mode, _ = rectangular_te(1, 0, (0, 0, 0), (A, 0, 0), (0, B, 0))
    port = _Labelled(TimeHarmonicMaxwell.from_spaces({"E": FunctionSpace(_mesh(), "N1curl", 1)}), "zmin", mode,
                     dirichlet=WALLS)
    port.label = "input"
    values = [q.clone() for q in _quantities(port)]
    other = getattr(copy, copier)(port)
    assert other.label == "input"
    _same(other, values)
