"""Whole-object pickle paths and registered state before the file splits."""

import io
import json
import pickle
import pickletools
from importlib import import_module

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


PICKLE_PATHS = {
    "user law": LAW,
    "advection": ADVECTION,
    "inflow": ADVECTION,
    "implicit": ADVECTION | {"dg.imex.ImplicitDiffusion"},
    "Euler": EULER | SHOCK,
    "exterior": EULER,
    "limiter": EULER | {"dg.positivity.PositivityLimiter"},
    "admissibility": EULER | {"dg.admissibility.AdmissibilityCheck"},
    "Navier-Stokes": NAVIER_STOKES,
    "heated wall": NAVIER_STOKES,
    "wall": {"dg.navier_stokes._NoSlipWall"},
    "space": DG_SPACE,
    "RT": MESH
    | {"space.space.FunctionSpace", "element.element.Triangle", "space.families.RTFamily"},
    "evaluator": DG_SPACE | VOLUME,
    "trace": DG_SPACE | FACET,
    "layout": DG_SPACE | LAYOUT,
    "volume": DG_SPACE | ASSEMBLER | VOLUME,
    "matrix": {"sparse.matrix.SparseMatrix"},
    "facet": DG_SPACE | ASSEMBLER | FACET,
    "CurlCurl": VOLUME_FORM | {"space.forms.CurlCurl"},
    "VectorMass": VOLUME_FORM | {"space.forms.VectorMass"},
    "Maxwell": VOLUME_FORM | {"space.forms.TimeHarmonicMaxwell"},
    "TangentialMass": FACET_FORM | {"space.forms.TangentialMass"},
    "FacetLoad": FACET_FORM | {"space.forms.FacetLoad"},
    "tangential": {"space.forms.tangential"},
    "face error": {"space.ports._NotPositiveDefinite"},
    "TE": {"space.ports.PortMode", "space.ports._RectangularTE"},
    "TM": {"space.ports.PortMode", "space.ports._RectangularTM"},
    "modes": MODES,
    "condenser": {"operator.condense.Condenser"},
    "report": {"space.auxiliary._SolveReport"},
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


def _solver(cls, solver):
    mesh = structured_box((0, 0, 0), (1, 1, 1), cells=2)
    field = space.FunctionSpace(mesh, "N1curl" if cls is space.AMS else "RT", 1)
    n = int((~field.boundary_dofs()).sum())
    matrix = SparseMatrix.from_dense(torch.eye(n, dtype=torch.float64))
    return cls(matrix, field, essential=True, solver=solver)


@pytest.fixture(scope="module")
def guide():
    mesh = structured_box((0, 0, 0), (2, 1, 1), cells=(4, 2, 2))
    fields = {"E": space.FunctionSpace(mesh, "N1curl", 1)}
    rectangle = (0, 0, 0), (2, 0, 0), (0, 1, 0)
    te = space.rectangular_modes(*rectangle, 1, kinds=("TE",))[0]
    tm = space.rectangular_modes(*rectangle, 1, kinds=("TM",))[0]
    return fields, te, tm


@pytest.fixture(scope="module")
def checkpoints(guide):
    """Each row gives an object and a result to compare after loading."""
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
    with _solver(space.AMS, "direct") as ams:
        _, report = ams.solve(torch.ones(ams.n, dtype=torch.float64), return_info=True)

    def stage(hook):
        result = hook(0.0, gas)
        if result is None:
            result = dict(hook.minima)
        hook.reset()  # Drop weak references to the last stage before saving.
        return result

    cases = {
        "user law": (_Transport.from_space(V), lambda law: law.residual(u)),
        "advection": (advection, lambda law: law.residual(u)),
        "inflow": (inflow, lambda law: law.residual(u)),
        # A copy can evaluate the diffusive RHS. The cached solve rejects copies.
        "implicit": (dg.ImplicitDiffusion(advection), lambda op: op(0.0, u)),
        "Euler": (euler, lambda law: law.residual(gas)),
        "exterior": (exterior, lambda law: law.residual(gas)),
        "limiter": (dg.PositivityLimiter(exterior), stage),
        "admissibility": (dg.AdmissibilityCheck(exterior), stage),
        "Navier-Stokes": (viscous, lambda law: law.residual(gas)),
        "heated wall": (heated, lambda law: law.residual(gas)),
        "wall": (wall, lambda w: (w.velocity, w.temperature)),
        "space": (V, lambda v: v.cell_dofs),
        "RT": (space.FunctionSpace(mesh, "RT", 1), lambda v: v.cell_dofs),
        "evaluator": (advection.evaluator, lambda ev: ev.value(x)),
        "trace": (advection.interior, lambda ev: ev.value(x, "minus")),
        "layout": (space.SpaceLayout(_Mass.fields, {"u": V}), lambda layout: layout.split(x)["u"]),
        "volume": (mass, _matrix),
        "matrix": (mass(), lambda a: a @ x),
        "facet": (_BoundaryMass.from_spaces({"u": V}), _matrix),
        "CurlCurl": (space.CurlCurl.from_spaces(fields), lambda a: _matrix(a, nu=1.5)),
        "VectorMass": (space.VectorMass.from_spaces(fields), lambda a: _matrix(a, c=0.5)),
        "Maxwell": (
            space.TimeHarmonicMaxwell.from_spaces(fields),
            lambda a: _matrix(a, mu_inv=1.0, eps=1.5, k0=2.2),
        ),
        "TangentialMass": (
            space.TangentialMass.from_spaces(fields, facets="zmin"),
            lambda a: _matrix(a, gamma=1j),
        ),
        "FacetLoad": (
            space.FacetLoad.from_spaces(fields, facets="zmin"),
            lambda a: a.assemble_vector(scalar_data={"g": point}),
        ),
        "tangential": (space.tangential, lambda f: f(point, point.roll(1))),
        "face error": (space.ports._NotPositiveDefinite(2), lambda error: error.args),
        "TE": (te, lambda m: m.profile(point)),
        "TM": (tm, lambda m: m.profile(point)),
        "modes": (modes, lambda m: (m.beta, m.profile(0), m.admittance_profile(0))),
        "condenser": (Condenser(x > 1.5), lambda c: c.restrict(x)),
        "report": (report, lambda r: dict(r)),
    }
    assert cases.keys() == PICKLE_PATHS.keys()
    assert MOVED.keys() <= set.union(*PICKLE_PATHS.values())
    return cases


class _RecordingUnpickler(pickle.Unpickler):
    def __init__(self, data):
        super().__init__(io.BytesIO(data))
        self.paths = set()

    def find_class(self, module, name):
        if module.startswith("tensormesh."):
            self.paths.add(f"{module.removeprefix('tensormesh.')}.{name}")
        return super().find_class(module, name)


@pytest.mark.parametrize("label", PICKLE_PATHS)
def test_pickle_paths_are_known(checkpoints, label):
    obj, evaluate = checkpoints[label]
    evaluate(obj)  # Warm any lazy caches before saving.
    reader = _RecordingUnpickler(pickle.dumps(obj))
    reader.load()
    assert reader.paths == {MOVED.get(path, path) for path in PICKLE_PATHS[label]}


def _rewrite(data, replacements):
    """Rewrite only protocol-2 GLOBAL instructions, never bytes inside tensor storage."""
    result = bytearray(data)
    for op, arg, start in reversed(list(pickletools.genops(data))):
        if op.name == "GLOBAL" and arg.startswith("tensormesh."):
            path = arg.removeprefix("tensormesh.").replace(" ", ".")
            assert path in replacements, (
                f"Unexpected global {path}. For a move, add the old path mapped to {path} "
                "in MOVED. For a new global, update PICKLE_PATHS."
            )
            module, name = replacements[path].rsplit(".", 1)
            # The opcode adds a leading 'c' and a final newline to the ASCII argument.
            result[start : start + len(arg) + 2] = f"ctensormesh.{module}\n{name}\n".encode()
    return result


def _resolve(path):
    module, name = path.rsplit(".", 1)
    return getattr(import_module(f"tensormesh.{module}"), name)


@pytest.mark.parametrize("label", PICKLE_PATHS)
def test_legacy_pickles_load(checkpoints, label):
    obj, evaluate = checkpoints[label]
    expected = evaluate(obj)
    data = pickle.dumps(obj, protocol=2)
    paths = PICKLE_PATHS[label]
    old_paths = {MOVED.get(path, path): path for path in paths}
    reader = _RecordingUnpickler(_rewrite(data, old_paths))
    restored = reader.load()
    assert reader.paths == paths
    assert type(restored) is type(obj)
    for old in paths & MOVED.keys():
        assert _resolve(old) is _resolve(MOVED[old]), (old, MOVED[old])
    if isinstance(obj, torch.nn.Module):
        torch.testing.assert_close(
            restored.state_dict(),
            obj.state_dict(),
            rtol=0,
            atol=0,
            msg=lambda error: f"{label} state after loading\n{error}",
        )
    torch.testing.assert_close(
        evaluate(restored),
        expected,
        rtol=0,
        atol=0,
        msg=lambda error: f"{label} result after loading\n{error}",
    )


def test_rewrite_global():
    # Exercise a change of path even before the first move. Both names work today.
    data = pickle.dumps(_Mass.fields[0], protocol=2)
    path = MOVED.get("space.assembler.SpaceField", "space.assembler.SpaceField")
    alias = _rewrite(data, {path: "space.SpaceField"})
    assert alias != data
    assert isinstance(pickle.loads(alias), space.SpaceField)
    assert _rewrite(alias, {"space.SpaceField": path}) == data


def test_unpicklable_ports(guide):
    fields, te, _ = guide
    form = space.VectorMass.from_spaces(fields)
    wave = space.WavePort(form, "zmin", te.profile)
    multi = space.MultiModeWavePort(form, "zmin", [te])
    system = space.PortSystem(form(scalar_data={"c": 1.0}), multi)
    # These ports create a forms class at runtime with no module-level binding.
    for obj in (wave, multi, system):
        with pytest.raises(pickle.PicklingError, match="WavePortForms"):
            pickle.dumps(obj)


@pytest.mark.parametrize("cls", [space.AMS, space.ADS])
@pytest.mark.parametrize("kind", ["direct", "amg", "factory"])
def test_unpicklable_solvers(cls, kind):
    if kind == "direct":
        solver, error, match = kind, TypeError, "SuperLU"
    else:
        pytest.importorskip("pyamg")
        if kind == "amg":
            solver, error, match = kind, TypeError, "AMGPreconditioner"
        else:
            # The factory itself is a local function.
            solver = space.auxiliary.amg_solver()
            error, match = (AttributeError, pickle.PicklingError), "amg_solver"
    with _solver(cls, solver) as preconditioner, pytest.raises(error, match=match):
        pickle.dumps(preconditioner)


def test_unpicklable_factorization(checkpoints):
    law = checkpoints["advection"][0]
    op = dg.ImplicitDiffusion(law)
    op.solve(0.0, 0.1, torch.ones(law.space.n_dofs, 1, dtype=torch.float64))
    with pytest.raises(TypeError, match="SuperLU"):
        pickle.dumps(op)


@pytest.mark.parametrize("cls", [dg.PositivityLimiter, dg.AdmissibilityCheck])
def test_unpicklable_stage_memo(checkpoints, cls):
    law = checkpoints["exterior"][0]
    hook = cls(law)
    rest = torch.tensor([1.0, 0.0, 0.0, 2.5], dtype=torch.float64)
    hook(0.0, rest.expand(law.space.n_dofs, 4))
    with pytest.raises(TypeError, match="weakref"):
        pickle.dumps(hook)


TRACES = "evaluator.points interior.points _boundary_traces.0.points"
LAW_KEYS = f"_extra_state {TRACES}"
STATE_KEYS = {
    "user law": LAW_KEYS,
    "advection": f"velocity diffusion {LAW_KEYS}",
    "inflow": f"velocity inflow {LAW_KEYS}",
    "Euler": f"gamma _extra_state shock_capturing.strength shock_capturing.width {TRACES}",
    "exterior": f"gamma _condition_0 {LAW_KEYS}",
    "Navier-Stokes": f"gamma mu prandtl gas_constant {LAW_KEYS}",
    "heated wall": f"gamma mu prandtl gas_constant _wall_velocity_0 _wall_temperature_0 {LAW_KEYS}",
    "evaluator": "points",
    "trace": "points",
    "condenser": "dirichlet_mask dirichlet_value",
    "volume": "_evaluators.0.points",
    "facet": "_evaluators.0.points",
    "CurlCurl": "_evaluators.0.points",
    "VectorMass": "_evaluators.0.points",
    "Maxwell": "_evaluators.0.points",
    "TangentialMass": "_evaluators.0.points",
    "FacetLoad": "_evaluators.0.points",
}


@pytest.mark.parametrize("label", STATE_KEYS)
def test_state_dict_keys(checkpoints, label):
    obj = checkpoints[label][0]
    state = obj.state_dict()
    assert list(state) == STATE_KEYS[label].split()
    if "_extra_state" in state:
        extra = state["_extra_state"]
        assert extra.dtype == torch.uint8 and extra.device.type == "cpu"
        payload = json.loads(bytes(extra.tolist()))
        assert set(payload) == {"format", "version", "groups"}
        assert payload["format"] == "tensormesh.dg.boundary_groups"
        assert payload["version"] == 1
        assert len(payload["groups"]) == 1
        assert set(payload["groups"][0]) == {"name", "kind", "facets", "sha256", "state"}
