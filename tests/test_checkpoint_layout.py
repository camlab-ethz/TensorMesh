"""Whole-object pickle paths and registered state before the file splits."""

import io
import json
import pickle
import pickletools

import pytest
import torch

from tensormesh import Condenser, dg, space
from tensormesh.mesh import structured_box
from tensormesh.sparse import SparseMatrix

# Historical TensorMesh globals, relative to the package. A move adds an
# old -> current entry here and leaves the historical sets alone.
MOVED = {}

MESH = {"mesh.mesh.Mesh", "mesh.entities.MeshEntities", "nn.buffer_dict.BufferDict"}
DG_SPACE = MESH | {
    "space.space.FunctionSpace",
    "element.element.Triangle",
    "space.families.DGFamily",
}
CURL_SPACE = MESH | {
    "space.space.FunctionSpace",
    "element.element.Tetrahedron",
    "space.families.N1curlFamily",
}
VOLUME = {"space.evaluate._drop_after_load", "space.evaluate.SpaceEvaluator"}
FACET = {"space.evaluate._drop_after_load", "space.trace.TraceEvaluator"}
LAW = DG_SPACE | VOLUME | FACET | {"dg.law._own_loaded_points", "dg.law._share_loaded_points"}
ADVECTION = LAW | {"dg.advection.LinearAdvection"}
EULER = LAW | {"dg.euler.CompressibleEuler"}
NAVIER_STOKES = LAW | {"dg.navier_stokes.CompressibleNavierStokes"}
SHOCK = {"dg.shock.ArtificialViscosity"}
LAYOUT = {"space.assembler.SpaceField", "space.assembler.SpaceLayout"}
ASSEMBLER = LAYOUT | {
    "space.assembler._drop_lazy_evaluators",
    "space.assembler._keep_lazy_evaluators",
    "space.assembler._own_loaded_points",
    "space.assembler._share_loaded_points",
}
VOLUME_FORM = CURL_SPACE | ASSEMBLER | VOLUME
FACET_FORM = CURL_SPACE | ASSEMBLER | FACET
MODES = CURL_SPACE | {
    "element.element.Triangle",
    "space.families.LagrangeFamily",
    "space.port_modes.PortModes",
    "space.port_modes._Section",
}


# User subclasses are pickled by their own names but still carry library hooks.
class _Transport(dg.ConservationLaw):
    components = 1

    def flux(self, u, x, t):
        return u.unsqueeze(-1).expand(*u.shape, 2)

    def max_speed(self, u, n, x, t):
        return n.sum(-1).abs()

    def boundary_state(self, name, u, n, x, t):
        return u


class _Mass(space.SpaceAssembler):
    fields = (space.SpaceField("u", "v"),)

    def forward(self, u, v):
        return u * v


class _BoundaryMass(space.SpaceFacetAssembler):
    fields = (space.SpaceField("u", "v"),)

    def forward(self, u, v):
        return u * v


def _matrix(form, **coefficients):
    matrix = form(scalar_data=coefficients)
    return matrix.row_indices, matrix.col_indices, matrix.values


@pytest.fixture(scope="module")
def solvers():
    mesh = structured_box((0, 0, 0), (1, 1, 1), cells=2)

    def build(cls, family):
        field = space.FunctionSpace(mesh, family, 1)
        n = int((~field.boundary_dofs()).sum())
        matrix = SparseMatrix.from_dense(torch.eye(n, dtype=torch.float64))
        return cls(matrix, field, essential=True, solver="direct")

    with build(space.AMS, "N1curl") as ams, build(space.ADS, "RT") as ads:
        yield ams, ads


@pytest.fixture(scope="module")
def guide():
    mesh = structured_box((0, 0, 0), (2, 1, 1), cells=(4, 2, 2))
    fields = {"E": space.FunctionSpace(mesh, "N1curl", 1)}
    rectangle = (0, 0, 0), (2, 0, 0), (0, 1, 0)
    te = space.rectangular_modes(*rectangle, 1, kinds=("TE",))[0]
    tm = space.rectangular_modes(*rectangle, 1, kinds=("TM",))[0]
    return fields, te, tm


@pytest.fixture(scope="module")
def checkpoints(guide, solvers):
    """Each row gives an object, the globals in its old pickle and a result to compare."""
    mesh = structured_box((0, 0), (1, 1), cells=(2, 1))
    V = space.FunctionSpace(mesh, "DG", 1)
    x = torch.linspace(1, 2, V.n_dofs, dtype=torch.float64)
    u = x[:, None]
    gas = torch.stack([x, 0.1 * x, 0.2 * x, 2.5 * x], dim=-1)
    advection = dg.LinearAdvection.from_space(V, velocity=[1.0, 0.0], diffusion=0.1)
    inflow = dg.LinearAdvection.from_space(V, velocity=[1.0, 0.0], inflow=1.0)
    euler = dg.CompressibleEuler.from_space(
        V, conditions={"boundary": "wall"}, shock_capturing=dg.ArtificialViscosity()
    )
    exterior = dg.CompressibleEuler.from_space(V, conditions={"boundary": [1.0, 0.0, 0.0, 2.5]})
    ns = dg.CompressibleNavierStokes
    wall = ns.wall(velocity=[0.0, 0.0], temperature=2.0)
    viscous = ns.from_space(V, mu=0.1, conditions={"boundary": ns.wall()})
    heated = ns.from_space(V, mu=0.1, conditions={"boundary": wall})
    fields, te, tm = guide
    point = torch.tensor([0.5, 0.25, 0.0], dtype=torch.float64)
    modes = space.port_modes(fields["E"].mesh, "zmin", 2.2, n_modes=1)
    mass = _Mass.from_spaces({"u": V})
    ams, _ = solvers
    _, report = ams.solve(torch.ones(ams.n, dtype=torch.float64), return_info=True)

    return {
        "user law": (_Transport.from_space(V), LAW, lambda law: law.residual(u)),
        "advection": (advection, ADVECTION, lambda law: law.residual(u)),
        "inflow": (inflow, ADVECTION, lambda law: law.residual(u)),
        # A copy can evaluate the diffusive RHS. The cached solve rejects copies.
        "implicit": (
            dg.ImplicitDiffusion(advection),
            ADVECTION | {"dg.imex.ImplicitDiffusion"},
            lambda op: op(0.0, u),
        ),
        "Euler": (euler, EULER | SHOCK, lambda law: law.residual(gas)),
        "exterior": (exterior, EULER, lambda law: law.residual(gas)),
        "Navier-Stokes": (viscous, NAVIER_STOKES, lambda law: law.residual(gas)),
        "heated wall": (heated, NAVIER_STOKES, lambda law: law.residual(gas)),
        "wall": (wall, {"dg.navier_stokes._NoSlipWall"}, lambda w: (w.velocity, w.temperature)),
        "space": (V, DG_SPACE, lambda v: v.cell_dofs),
        "evaluator": (advection.evaluator, DG_SPACE | VOLUME, lambda ev: ev.value(x)),
        "trace": (advection.interior, DG_SPACE | FACET, lambda ev: ev.value(x, "minus")),
        "layout": (
            space.SpaceLayout(_Mass.fields, {"u": V}),
            DG_SPACE | LAYOUT,
            lambda layout: layout.split(x)["u"],
        ),
        "volume": (mass, DG_SPACE | ASSEMBLER | VOLUME, _matrix),
        "matrix": (mass(), {"sparse.matrix.SparseMatrix"}, lambda a: a @ x),
        "facet": (_BoundaryMass.from_spaces({"u": V}), DG_SPACE | ASSEMBLER | FACET, _matrix),
        "CurlCurl": (
            space.CurlCurl.from_spaces(fields),
            VOLUME_FORM | {"space.forms.CurlCurl"},
            lambda a: _matrix(a, nu=1.5),
        ),
        "VectorMass": (
            space.VectorMass.from_spaces(fields),
            VOLUME_FORM | {"space.forms.VectorMass"},
            lambda a: _matrix(a, c=0.5),
        ),
        "Maxwell": (
            space.TimeHarmonicMaxwell.from_spaces(fields),
            VOLUME_FORM | {"space.forms.TimeHarmonicMaxwell"},
            lambda a: _matrix(a, mu_inv=1.0, eps=1.5, k0=2.2),
        ),
        "TangentialMass": (
            space.TangentialMass.from_spaces(fields, facets="zmin"),
            FACET_FORM | {"space.forms.TangentialMass"},
            lambda a: _matrix(a, gamma=1j),
        ),
        "FacetLoad": (
            space.FacetLoad.from_spaces(fields, facets="zmin"),
            FACET_FORM | {"space.forms.FacetLoad"},
            lambda a: a.assemble_vector(scalar_data={"g": point}),
        ),
        "TE": (
            te,
            {"space.ports.PortMode", "space.ports._RectangularTE"},
            lambda m: m.profile(point),
        ),
        "TM": (
            tm,
            {"space.ports.PortMode", "space.ports._RectangularTM"},
            lambda m: m.profile(point),
        ),
        "modes": (modes, MODES, lambda m: (m.beta, m.profile(0), m.admittance_profile(0))),
        "condenser": (Condenser(x > 1.5), {"operator.condense.Condenser"}, lambda c: c.restrict(x)),
        "report": (report, {"space.auxiliary._SolveReport"}, lambda r: dict(r)),
    }


class _RecordingUnpickler(pickle.Unpickler):
    def __init__(self, data):
        super().__init__(io.BytesIO(data))
        self.paths = set()

    def find_class(self, module, name):
        if module.startswith("tensormesh."):
            self.paths.add(f"{module.removeprefix('tensormesh.')}.{name}")
        return super().find_class(module, name)


def test_pickle_paths_are_known(checkpoints):
    for label, (obj, paths, evaluate) in checkpoints.items():
        evaluate(obj)  # Warm any lazy caches before saving.
        reader = _RecordingUnpickler(pickle.dumps(obj))
        reader.load()
        assert reader.paths == {MOVED.get(path, path) for path in paths}, label


def _rewrite(data, replacements):
    """Rewrite only protocol-2 GLOBAL instructions, never bytes inside tensor storage."""
    result = bytearray(data)
    for op, arg, start in reversed(list(pickletools.genops(data))):
        if op.name == "GLOBAL" and arg.startswith("tensormesh."):
            path = arg.removeprefix("tensormesh.").replace(" ", ".")
            module, name = replacements[path].rsplit(".", 1)
            # The opcode adds a leading 'c' and a final newline to the ASCII argument.
            result[start : start + len(arg) + 2] = f"ctensormesh.{module}\n{name}\n".encode()
    return result


def test_legacy_pickles_load(checkpoints):
    for label, (obj, paths, evaluate) in checkpoints.items():
        expected = evaluate(obj)
        data = pickle.dumps(obj, protocol=2)
        old_paths = {MOVED.get(path, path): path for path in paths}
        reader = _RecordingUnpickler(_rewrite(data, old_paths))
        restored = reader.load()
        assert reader.paths == paths, label
        assert type(restored) is type(obj), label
        if isinstance(obj, torch.nn.Module):
            torch.testing.assert_close(restored.state_dict(), obj.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(
            evaluate(restored),
            expected,
            rtol=0,
            atol=0,
            msg=lambda error, case=label: f"{case} after loading\n{error}",
        )


def test_rewrite_global():
    # Exercise a change of path even before the first move. Both names work today.
    data = pickle.dumps(_Mass.fields[0], protocol=2)
    path = MOVED.get("space.assembler.SpaceField", "space.assembler.SpaceField")
    alias = _rewrite(data, {path: "space.SpaceField"})
    assert alias != data
    assert isinstance(pickle.loads(alias), space.SpaceField)
    assert _rewrite(alias, {"space.SpaceField": path}) == data


def test_unpicklable_objects(guide, solvers):
    fields, te, _ = guide
    form = space.VectorMass.from_spaces(fields)
    wave = space.WavePort(form, "zmin", te.profile)
    multi = space.MultiModeWavePort(form, "zmin", [te])
    system = space.PortSystem(form(scalar_data={"c": 1.0}), multi)
    # These ports create a forms class at runtime with no module-level binding.
    for obj in (wave, multi, system):
        with pytest.raises(pickle.PicklingError, match="WavePortForms"):
            pickle.dumps(obj)
    # Both direct preconditioners hold live SuperLU factors.
    for solver in solvers:
        with pytest.raises(TypeError, match="SuperLU"):
            pickle.dumps(solver)


def test_state_dict_keys(checkpoints):
    traces = "evaluator.points interior.points _boundary_traces.0.points"
    law = f"_extra_state {traces}"
    expected = {
        "user law": law,
        "advection": f"velocity diffusion {law}",
        "inflow": f"velocity inflow {law}",
        "Euler": f"gamma _extra_state shock_capturing.strength shock_capturing.width {traces}",
        "exterior": f"gamma _condition_0 {law}",
        "Navier-Stokes": f"gamma mu prandtl gas_constant {law}",
        "heated wall": f"gamma mu prandtl gas_constant _wall_velocity_0 _wall_temperature_0 {law}",
        "evaluator": "points",
        "trace": "points",
        "condenser": "dirichlet_mask dirichlet_value",
    }
    for label in (
        "volume",
        "facet",
        "CurlCurl",
        "VectorMass",
        "Maxwell",
        "TangentialMass",
        "FacetLoad",
    ):
        expected[label] = "_evaluators.0.points"
    for label, keys in expected.items():
        obj = checkpoints[label][0]
        state = obj.state_dict()
        assert list(state) == keys.split(), label
        if "_extra_state" in state:
            extra = state["_extra_state"]
            assert extra.dtype == torch.uint8 and extra.device.type == "cpu"
            groups = json.loads(bytes(extra.tolist()))
            assert groups["format"] == "tensormesh.dg.boundary_groups"
            assert groups["version"] == 1
