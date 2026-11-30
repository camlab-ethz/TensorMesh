"""``load_state_dict`` of a stand-alone evaluator: the geometry follows the loaded points.

With ``assign=True`` the points buffer is replaced by the loaded tensor, whose in-place
modification counter can equal the one recorded for the old tensor; cached geometry must not
be served then. With the default ``assign=False`` the load copies into the tensor held.
"""
import meshio
import numpy as np
import pytest
import torch

from tensormesh import Mesh
from tensormesh.space import FunctionSpace

DT = torch.float64


def _mesh(dim):
    if dim == 2:
        pts = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.4, 0.6]])
        cells = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
        return Mesh(meshio.Mesh(points=pts, cells=[("triangle", cells)]))
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]])
    cells = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    return Mesh(meshio.Mesh(points=pts, cells=[("tetra", cells)]))


def _evaluator(V, kind):
    if kind == "cells":
        return V.evaluator(2)
    return V.trace(V.mesh.entities.boundary_facets, 2)


def _weights(ev, kind):
    return ev.JxW if kind == "cells" else ev.FxW


@pytest.mark.parametrize("assign", [False, True])
@pytest.mark.parametrize("kind", ["cells", "facets"])
@pytest.mark.parametrize("family", ["Lagrange", "N1curl"])
@pytest.mark.parametrize("dim", [2, 3])
def test_geometry_follows_the_loaded_points(dim, family, kind, assign):
    mesh = _mesh(dim)
    V = FunctionSpace(mesh, family, 1)
    ev = _evaluator(V, kind)
    x0, w0 = ev.x.clone(), _weights(ev, kind).clone()          # the geometry is cached now
    state = {key: value.clone() for key, value in ev.state_dict().items()}
    loaded = state["points"] * 2.0 + 0.5
    while loaded._version < ev.points._version:                 # the counter of the old tensor repeats
        loaded.add_(0.0)
    state["points"] = loaded
    ev.load_state_dict(state, assign=assign)
    if assign:
        assert ev.points is loaded
    assert torch.equal(ev.points, loaded)
    scale = 2.0 ** (dim if kind == "cells" else dim - 1)
    assert torch.allclose(ev.x, 2.0 * x0 + 0.5, rtol=1e-13, atol=1e-13)
    assert torch.allclose(_weights(ev, kind), scale * w0, rtol=1e-13, atol=1e-13)
    # the cache works again at the loaded points, and an in-place change is still noticed
    assert torch.equal(_weights(ev, kind), _weights(ev, kind))
    with torch.no_grad():
        ev.points.mul_(0.5)
    assert torch.allclose(_weights(ev, kind), scale * w0 * 0.5 ** (dim if kind == "cells" else dim - 1),
                          rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("kind", ["cells", "facets"])
def test_a_load_into_a_copy_leaves_the_original(kind):
    import copy
    mesh = _mesh(2)
    V = FunctionSpace(mesh, "Lagrange", 1)
    ev = _evaluator(V, kind)
    w0 = _weights(ev, kind).clone()
    other = copy.deepcopy(ev)                                   # the hook travels with the copy
    state = {key: value.clone() for key, value in other.state_dict().items()}
    state["points"] = state["points"] * 3.0
    other.load_state_dict(state, assign=True)
    assert torch.allclose(_weights(other, kind), w0 * 3.0 ** (2 if kind == "cells" else 1), rtol=1e-13, atol=1e-13)
    assert torch.equal(_weights(ev, kind), w0)
