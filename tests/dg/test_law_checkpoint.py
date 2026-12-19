"""Checkpoints of the laws of ``tensormesh.dg``: ``load_state_dict`` restores the boundary groups by name.

The ready-made laws store the constants of a boundary group (a constant exterior state, the velocity and the
temperature of a no-slip wall) under the position of the group in ``boundary``: ``_condition_0``,
``_wall_temperature_1``, ... A law built with the same groups in another order has the same keys, so a strict load
matched every key and gave each group the constants of another one: on the unit square of 2 x 1 rectangles with DG1,
the groups left, right, upper, lower against right, left, upper, lower, the right-hand side of the gas at rest
``(1, 0, 0, 2.5)`` changed by up to 15.97 for Euler with the states of Sod's shock tube on the left and right sides,
and by 280 for Navier-Stokes with isothermal walls at temperatures 2 and 1 there. The ``state_dict`` now describes
the groups in ``_extra_state`` (names in order, kinds of conditions, facets, the keys of their constants); a load
gives every constant to the group of the same name, or raises before it changes the law.

References: the law that saved the state (the loaded law must give its right-hand side), on the gas at rest and on
a perturbation of it.
"""
import copy
import functools
import io
import json
import warnings

import pytest
import torch
import torch.nn as nn

from tensormesh.dg import ArtificialViscosity, CompressibleEuler, CompressibleNavierStokes, LinearAdvection
from tensormesh.mesh import structured_box
from tensormesh.space import FunctionSpace

from . import _laws as L
from ._reference_dg import DT, close

NS = CompressibleNavierStokes

#: the boundary groups of the laws that save their state, in this order
ORDER = ["left", "right", "upper", "lower"]
#: the groups of the laws that load it: the left and right sides swapped, and every group moved
REORDERED = [["right", "left", "upper", "lower"], ["lower", "upper", "right", "left"]]
#: the conditions of the laws that save their state (Sod's states, walls at temperatures 2 and 1, a moving lid)
SOURCE = {
    "euler": dict(left=[1.0, 0.0, 0.0, 2.5], right=[0.125, 0.0, 0.0, 0.25], upper="wall", lower="wall"),
    "navier_stokes": dict(left=NS.wall(temperature=2.0), right=NS.wall(temperature=1.0),
                          upper=NS.wall(velocity=[0.3, 0.0]), lower=NS.wall()),
}
#: other values of the same kinds, for the laws that load it (so that a load that keeps them fails)
OTHER = {
    "euler": dict(left=[2.0, 0.1, 0.0, 3.0], right=[0.5, 0.0, 0.2, 1.0], upper="wall", lower="wall"),
    "navier_stokes": dict(left=NS.wall(temperature=3.0), right=NS.wall(temperature=0.5),
                          upper=NS.wall(velocity=[-0.2, 0.0]), lower=NS.wall()),
}


@functools.lru_cache(maxsize=None)
def square():
    """The DG1 space on the unit square of 2 x 1 rectangles (four triangles), and the facets of its sides."""
    mesh = structured_box([0.0, 0.0], [1.0, 1.0], cells=(2, 1))
    V = FunctionSpace(mesh, "DG", 1)
    sides = {"left": "xmin", "right": "xmax", "upper": "ymax", "lower": "ymin"}
    return V, {name: mesh.entities.side_set_facets(side) for name, side in sides.items()}


def build(which, order, conditions, groups=None):
    """Euler or Navier-Stokes (mu = 0.1) on square(), with the groups in ``order``."""
    V, sides = square()
    groups = sides if groups is None else groups
    boundary = {name: groups[name] for name in order}
    conditions = {name: conditions[name] for name in order}
    if which == "euler":
        return CompressibleEuler.from_space(V, boundary=boundary, conditions=conditions)
    return NS.from_space(V, mu=0.1, boundary=boundary, conditions=conditions)


def states():
    """The gas at rest, ``(1, 0, 0, 2.5)`` at every DOF, and a perturbation of it."""
    V, _ = square()
    rest = torch.tensor([1.0, 0.0, 0.0, 2.5], dtype=DT).expand(V.n_dofs, 4).clone()
    perturbation = torch.rand(rest.shape, generator=torch.Generator().manual_seed(5), dtype=DT)
    return rest, rest + 0.05 * perturbation


def changed(which, change):
    """A law with the groups of ORDER and the conditions of OTHER, but for one difference."""
    _, sides = square()
    order, groups, conditions = list(ORDER), dict(sides), dict(OTHER[which])
    if change == "renamed":
        order[2] = "top"
        groups["top"], conditions["top"] = groups.pop("upper"), conditions.pop("upper")
    elif change == "kind":                    # a constant exterior state in place of a wall
        conditions["upper"] = [1.0, 0.0, 0.0, 2.5]
    elif change == "facets":                  # a facet of the lower side moved into the left group
        groups["left"] = torch.cat([sides["left"], sides["lower"][:1]])
        groups["lower"] = sides["lower"][1:]
    else:
        raise AssertionError(change)
    return build(which, order, conditions, groups)


def without_description(state):
    """A state_dict as saved before the description of the boundary groups existed."""
    return {k: v for k, v in state.items() if k != "_extra_state"}


def unchanged(law, u=None):
    """A check that ``law`` keeps its state_dict, its points tensor and its right-hand side (at ``u``, by default
    the perturbed gas of states())."""
    before = {k: v.clone() for k, v in law.state_dict().items()}
    points = law.evaluator.points
    u = states()[1] if u is None else u
    rhs = law.rhs(u, 0.1)

    def check():
        after = law.state_dict()
        assert list(after) == list(before), "the keys of the state_dict changed"
        for k, v in before.items():
            assert torch.equal(after[k], v), "the entry %s changed" % k
        assert law.evaluator.points is points, "the points tensor was replaced"
        close(law.rhs(u, 0.1), rhs, rtol=0, atol=0, what="rhs of the law after the refused load")
    return check


# ======================================================================================
# groups in another order
# ======================================================================================
# catches: the constants of the boundary groups loaded by position, so that a law built with its groups in another
# order takes the exterior states or wall data of other groups while every key matches: after a strict load the law
# gives the right-hand side of the law that saved the state, although it was built with other values, with and
# without assign
@pytest.mark.parametrize("assign", [False, True])
@pytest.mark.parametrize("order", REORDERED, ids=["sides-swapped", "all-moved"])
@pytest.mark.parametrize("which", ["euler", "navier_stokes"])
def test_reordered_groups_restore_the_conditions_by_name(which, order, assign):
    source = build(which, ORDER, SOURCE[which])
    target = build(which, order, OTHER[which])
    for u in states():
        assert not torch.allclose(target.rhs(u), source.rhs(u)), "control: the laws differ before the load"
    result = target.load_state_dict(source.state_dict(), assign=assign)
    assert result.missing_keys == [] and result.unexpected_keys == []
    for u in states():
        close(target.rhs(u), source.rhs(u), rtol=1e-12, atol=1e-12, what="rhs after the load")
    assert list(target.boundary) == order, "the law keeps its own groups"


# catches: the same in 3-D (facets of three corners), with the groups given as side-set names and every group moved
@pytest.mark.parametrize("assign", [False, True])
def test_reordered_groups_in_3d(assign):
    mesh = structured_box([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], cells=1)
    V = FunctionSpace(mesh, "DG", 1)
    sides = ["xmin", "xmax", "ymin", "ymax", "zmin", "zmax"]
    walls = {side: "wall" for side in sides[2:]}
    source = CompressibleEuler.from_space(V, boundary={s: s for s in sides}, conditions={
        "xmin": [1.0, 0.0, 0.0, 0.0, 2.5], "xmax": [0.125, 0.0, 0.0, 0.0, 0.25], **walls})
    target = CompressibleEuler.from_space(V, boundary={s: s for s in reversed(sides)}, conditions={
        "xmin": [2.0, 0.1, 0.0, 0.0, 3.0], "xmax": [0.5, 0.0, 0.2, 0.1, 1.0], **walls})
    u = torch.tensor([1.0, 0.0, 0.0, 0.0, 2.5], dtype=DT).expand(V.n_dofs, 5)
    u = u + 0.05 * torch.rand(u.shape, generator=torch.Generator().manual_seed(6), dtype=DT)
    assert not torch.allclose(target.rhs(u), source.rhs(u)), "control: the laws differ before the load"
    target.load_state_dict(source.state_dict(), assign=assign)
    close(target.rhs(u), source.rhs(u), rtol=1e-12, atol=1e-12, what="rhs after the load (3-D)")


# catches: facets compared in the order of the ids given (a list, not a set): a group given by the same facets in
# another order is the same group
def test_facets_are_compared_as_sets():
    _, sides = square()
    source = build("euler", ORDER, SOURCE["euler"])
    target = build("euler", ORDER[::-1], OTHER["euler"], {name: ids.flip(0) for name, ids in sides.items()})
    target.load_state_dict(source.state_dict())
    for u in states():
        close(target.rhs(u), source.rhs(u), rtol=1e-12, atol=1e-12, what="rhs after the load")


# catches: a constant of a group that the law keeps outside its state_dict (a tensor used as it is) overwritten, or
# the checkpoint's constant of that group loaded into the group at its position: it is an unexpected key under its
# own name, the law keeps its tensor, and the other group gets its constant by name
def test_a_constant_outside_the_state_dict_is_an_unexpected_key():
    V, sides = square()
    source = build("euler", ORDER, SOURCE["euler"])
    mine = torch.tensor([2.0, 0.1, 0.0, 3.0], dtype=DT, requires_grad=True)
    order = ["right", "left", "upper", "lower"]
    target = CompressibleEuler.from_space(V, boundary={name: sides[name] for name in order}, conditions={
        "right": [0.5, 0.0, 0.2, 1.0], "left": mine, "upper": "wall", "lower": "wall"})
    with pytest.raises(RuntimeError, match="Unexpected key"):
        target.load_state_dict(source.state_dict())
    result = target.load_state_dict(source.state_dict(), strict=False)
    assert result.unexpected_keys == ["_condition_0"] and result.missing_keys == []   # the left state of the source
    u, n, x, t = states()[0], torch.zeros(2, dtype=DT), torch.zeros(2, dtype=DT), torch.zeros((), dtype=DT)
    assert target.boundary_state("left", u, n, x, t) is mine
    close(target.boundary_state("right", u, n, x, t), torch.tensor(SOURCE["euler"]["right"], dtype=DT),
          rtol=0, atol=0, what="the right state")


# ======================================================================================
# groups that differ
# ======================================================================================
# catches: a checkpoint loaded into a law whose boundary groups differ (a group renamed, another kind of condition,
# a facet moved from one group to another), which would apply the constants of a group to another condition or to
# other facets: the load raises RuntimeError naming the difference, with and without assign and strict, before it
# changes anything (the state_dict, the points tensor and the right-hand side of the law are those before)
@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("assign", [False, True])
@pytest.mark.parametrize("change, message", [("renamed", r"the checkpoint has the boundary groups \['upper'\]"),
                                             ("kind", "the group 'upper' has the condition"),
                                             ("facets", "the group 'left' has other facets")])
@pytest.mark.parametrize("which", ["euler", "navier_stokes"])
def test_groups_that_differ_refuse_to_load(which, change, message, assign, strict):
    source = build(which, ORDER, SOURCE[which])
    target = changed(which, change)
    check = unchanged(target)
    with pytest.raises(RuntimeError, match=message):
        target.load_state_dict(source.state_dict(), strict=strict, assign=assign)
    check()


# catches: state that a law keeps of its own besides the constants of the ready-made laws (here the buffer b of a
# test law), which may belong to a group by position, loaded from a checkpoint with the groups in another order:
# refused; in the same order it loads. Constants of no group (LinearAdvection, the shock capturing) load whatever the
# order of the groups.
def test_own_state_of_a_law_needs_the_groups_in_the_same_order():
    V = L.space("hand2", 1)
    groups = L.two_groups(V.mesh)
    swapped = {"b": groups["b"], "a": groups["a"]}
    U = L.random_state(V, 1, seed=3, scale=0.4)
    Scalar = L.law_class("Scalar")
    source = Scalar.from_space(V, [1.0, 0.5], boundary=groups)
    target = Scalar.from_space(V, [0.3, -0.2], boundary=swapped)
    check = unchanged(target, U)
    with pytest.raises(RuntimeError, match=r"another order.*\['b'\]"):
        target.load_state_dict(source.state_dict())
    check()
    same = Scalar.from_space(V, [0.3, -0.2], boundary=groups)
    same.load_state_dict(source.state_dict())
    close(same.rhs(U, 0.1), source.rhs(U, 0.1), rtol=1e-12, atol=1e-12, what="Scalar in the same order")
    source = LinearAdvection.from_space(V, [1.0, 0.5], inflow=0.3, boundary=groups)
    target = LinearAdvection.from_space(V, [0.2, 0.1], inflow=-0.4, boundary=swapped)
    target.load_state_dict(source.state_dict())
    close(target.rhs(U), source.rhs(U), rtol=1e-12, atol=1e-12, what="LinearAdvection, groups swapped")
    W, sides = square()
    u = states()[1]
    source = CompressibleEuler.from_space(W, boundary={k: sides[k] for k in ORDER}, conditions=SOURCE["euler"],
                                          shock_capturing=ArtificialViscosity(strength=0.5))
    target = CompressibleEuler.from_space(W, boundary={k: sides[k] for k in REORDERED[1]}, conditions=OTHER["euler"],
                                          shock_capturing=ArtificialViscosity(strength=0.1))
    target.load_state_dict(source.state_dict())
    close(target.rhs(u), source.rhs(u), rtol=1e-12, atol=1e-12, what="Euler with shock capturing, groups moved")


# ======================================================================================
# checkpoints without the description
# ======================================================================================
# catches: a checkpoint saved before the description existed loaded by position into a law with several groups,
# whose order the checkpoint cannot confirm (the defect again): refused before anything changes when it holds
# entries under the keys of the law's constants of the groups, also for the law with the groups in the order they
# were saved in, with and without assign; entries of groups at other positions are unexpected keys and the law keeps
# its own constants; adding the law's own description (the documented way to vouch for the order) loads it
@pytest.mark.parametrize("assign", [False, True])
def test_a_checkpoint_without_description_and_several_groups(assign):
    source = build("euler", ORDER, SOURCE["euler"])
    old = without_description(source.state_dict())              # _condition_0 (left) and _condition_1 (right)
    for order in (ORDER, REORDERED[0]):                          # the law's constants: _condition_0 and _condition_1
        target = build("euler", order, OTHER["euler"])
        check = unchanged(target)
        with pytest.raises(RuntimeError, match="no description of its boundary groups"):
            target.load_state_dict(old, assign=assign)
        check()
    target = build("euler", REORDERED[1], OTHER["euler"])       # the law's constants: _condition_2 and _condition_3
    own = [target.rhs(u) for u in states()]
    result = target.load_state_dict(old, strict=False, assign=assign)
    assert sorted(result.unexpected_keys) == ["_condition_0", "_condition_1"]
    assert sorted(result.missing_keys) == ["_condition_2", "_condition_3"]
    for u, rhs in zip(states(), own):
        close(target.rhs(u), rhs, rtol=0, atol=0, what="rhs with the law's own constants")
    V, _ = square()
    target = CompressibleEuler.from_space(V, conditions={"boundary": [2.0, 0.0, 0.0, 3.0]})    # one group
    check = unchanged(target)
    with pytest.raises(RuntimeError, match="one boundary group each, and it has 4 boundary groups"):
        target.load_state_dict(old, strict=False, assign=assign)
    check()
    target = build("euler", ORDER, OTHER["euler"])
    target.load_state_dict(dict(old, _extra_state=target.get_extra_state()), assign=assign)
    for u in states():
        close(target.rhs(u), source.rhs(u), rtol=1e-12, atol=1e-12, what="rhs after the vouched load")


# catches: checkpoints without the description refused where the order of the groups does not matter: one group
# (its constant loads by position, with a UserWarning), and several groups without constants of the groups (walls
# only: gamma and the points load, without a warning, whatever the order)
def test_a_checkpoint_without_description_where_the_order_does_not_matter():
    V, sides = square()
    source = CompressibleEuler.from_space(V, conditions={"boundary": [1.0, 0.1, 0.0, 2.5]})
    target = CompressibleEuler.from_space(V, conditions={"boundary": [2.0, 0.0, 0.0, 3.0]})
    with pytest.warns(UserWarning, match="no description of its boundary groups"):
        target.load_state_dict(without_description(source.state_dict()))
    for u in states():
        close(target.rhs(u), source.rhs(u), rtol=1e-12, atol=1e-12, what="rhs, one group")
    walls = {name: "wall" for name in ORDER}
    source = CompressibleEuler.from_space(V, gamma=1.3, boundary={k: sides[k] for k in ORDER}, conditions=walls)
    target = CompressibleEuler.from_space(V, boundary={k: sides[k] for k in REORDERED[1]}, conditions=walls)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        target.load_state_dict(without_description(source.state_dict()))
    assert not [w for w in caught if "boundary groups" in str(w.message)]
    assert float(target.gamma) == 1.3
    for u in states():
        close(target.rhs(u), source.rhs(u), rtol=1e-12, atol=1e-12, what="rhs, walls only")


# ======================================================================================
# the description
# ======================================================================================
# catches: a description that is not a tensor (a state_dict with an entry that breaks tensor-only tools), that
# misses a group, a kind or the keys of the constants, or that does not survive what checkpoints go through
# (torch.save and torch.load with weights_only, a cast of every entry, a deep copy); an unreadable description, one
# of a newer version and a description of other groups given to set_extra_state accepted
def test_the_description_in_the_state_dict():
    source = build("navier_stokes", ORDER, SOURCE["navier_stokes"])
    state = source.state_dict()
    assert all(isinstance(v, torch.Tensor) for v in state.values())
    extra = state["_extra_state"]
    assert extra.dtype == torch.uint8 and extra.dim() == 1 and extra.device.type == "cpu"
    description = json.loads(bytes(extra.tolist()).decode("utf-8"))
    assert description["format"] == "tensormesh.dg.boundary_groups" and description["version"] == 1
    groups = description["groups"]
    assert [g["name"] for g in groups] == ORDER
    assert [g["kind"] for g in groups] == ["isothermal", "isothermal", "adiabatic", "adiabatic"]
    assert [g["facets"] for g in groups] == [1, 1, 2, 2]
    assert len({g["sha256"] for g in groups}) == 4
    assert [g["state"] for g in groups] == [{"wall_temperature": "_wall_temperature_0"},
                                            {"wall_temperature": "_wall_temperature_1"},
                                            {"wall_velocity": "_wall_velocity_2"}, {}]
    file = io.BytesIO()
    torch.save(state, file)
    file.seek(0)
    for loaded, tol in ((torch.load(file, weights_only=True), 1e-12), (copy.deepcopy(state), 1e-12),
                        ({k: v.float() for k, v in state.items()}, 1e-5)):
        target = build("navier_stokes", REORDERED[1], OTHER["navier_stokes"])
        target.load_state_dict(loaded)
        for u in states():
            close(target.rhs(u), source.rhs(u), rtol=tol, atol=tol, what="rhs after the load")
    newer = json.dumps(dict(description, version=2)).encode("utf-8")
    for bad, message in ((torch.tensor([7, 300]), "not readable"), (torch.zeros(2, 2), "not readable"),
                         (torch.tensor(list(b"{}"), dtype=torch.uint8), "not readable"),
                         (torch.tensor(list(newer), dtype=torch.uint8), "version 2")):
        target = build("navier_stokes", ORDER, OTHER["navier_stokes"])
        check = unchanged(target)
        with pytest.raises(RuntimeError, match=message):
            target.load_state_dict(dict(state, _extra_state=bad))
        check()
    with pytest.raises(RuntimeError, match="not that of the law's boundary groups"):
        build("navier_stokes", REORDERED[0], OTHER["navier_stokes"]).set_extra_state(extra)
    source.set_extra_state(extra)                       # its own description: accepted


# catches: the keys of a law inside another module (prefixed) not matched: a law with its groups in another order
# loads through the module that holds it, and a law with other groups refuses it, naming its entries
def test_a_law_inside_a_module():
    source = nn.ModuleDict({"law": build("euler", ORDER, SOURCE["euler"]), "net": nn.Linear(2, 2)})
    target = nn.ModuleDict({"law": build("euler", REORDERED[0], OTHER["euler"]), "net": nn.Linear(2, 2)})
    target.load_state_dict(source.state_dict())
    for u in states():
        close(target["law"].rhs(u), source["law"].rhs(u), rtol=1e-12, atol=1e-12, what="rhs of the held law")
    assert torch.equal(target["net"].weight, source["net"].weight)
    other = nn.ModuleDict({"law": changed("euler", "facets"), "net": nn.Linear(2, 2)})
    with pytest.raises(RuntimeError, match=r"law\.\*.*\n.*the group 'left' has other facets"):
        other.load_state_dict(source.state_dict())
