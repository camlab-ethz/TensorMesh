"""Import paths and file sizes before the DG, assembly and EM file splits."""

import ast
import hashlib
import inspect
import os
import re
import subprocess
import sys
from collections import defaultdict
from importlib import import_module
from itertools import combinations
from pathlib import Path
from types import ModuleType

import pytest
import torch

from tensormesh import space

from ._source_manifest import manifest

ROOT = Path(__file__).resolve().parents[1]

# Each of these names was also in its module's __all__.
EXPORTS = {
    "dg": """
        ConservationLaw LinearAdvection CompressibleEuler CompressibleNavierStokes
        ArtificialViscosity AdmissibilityCheck AdmissibilityReport InadmissibleStateError
        PositivityLimiter ImplicitDiffusion
    """,
    "dg.law": "ConservationLaw",
    "space": """
        FunctionSpace SpaceEvaluator TraceEvaluator ElementFamily register_family get_family
        SpaceField SpaceAssembler SpaceLayout SpaceFacetAssembler discrete_curl discrete_rot
        discrete_derivative discrete_gradient discrete_divergence nodal_interpolation AMS ADS
        tangential CurlCurl VectorMass TimeHarmonicMaxwell TangentialMass FacetLoad
        WavePort rectangular_te MultiModeWavePort PortSystem PortMode rectangular_modes
        port_modes PortModes
    """,
    "space.assembler": "SpaceField SpaceLayout SpaceAssembler",
    "space.auxiliary": "AMS ADS amg_solver amgx_solver direct_solver",
    "space.ports": """
        WavePort MultiModeWavePort PortSystem PortMode rectangular_te rectangular_modes
    """,
    "space.port_modes": "PortModes port_modes",
    "space.forms": "tangential CurlCurl VectorMass TimeHarmonicMaxwell TangentialMass FacetLoad",
    "sparse": """
        SparseMatrix SparseTensor spsolve spmm nonlinear_solve is_petsc_available is_cupy_available
    """,
}

# Other module-level definitions, including constants, and imports used through these
# modules (e.g. law._positive_order, auxiliary.AMGX_CONFIG and ports.scipy).
OTHER_NAMES = {
    "dg": "law",
    "dg.law": """
        _VISCOUS_CALLS _PENDING _autograd_mode _Call _check_order _default
        _own_loaded_points _share_loaded_points _GROUPS_FORMAT _GROUPS_VERSION
        _EXTRA_STATE _GLOBAL_MODULES _facet_fingerprint _encode_groups _decode_groups
        _reject_bool _reject_complex _check_penalty _PACKAGE _outside_stacklevel
        _scalar_constant _dot_normal _left_multiply _checked_cfl _neighbour_max _lattice _pick
        _is_functorch _positive_order _version_counter
    """,
    "space": "assembler auxiliary forms ports",
    "space.assembler": """
        DERIVATIVE_PREFIXES PROBE_A PROBE_B PROBE_A_COMPLEX PROBE_B_COMPLEX PROBE_SEED
        PROBE_RTOL_DOUBLE PROBE_RTOL_SINGLE PROBE_RTOL_HALF PROBE_CACHE_SIZE
        _E _Q _I _J _B _A _AXES _HALF _SINGLE _complex_of _probe_rtol _to_host
        _is_int _python_number _Same _EMPTY_CELL _captured _integrand_key _check_fields
        _check_spaces _Arg _FieldInput _Data _Plan _drop_lazy_evaluators _own_loaded_points
        _keep_lazy_evaluators _share_loaded_points _placeholder _SpaceFormAssembler
    """,
    "space.auxiliary": """
        AMGX_CONFIG _parts _csr _mv _auxiliary_matrix _columns _pyamg_available _plain
        _FactorizedApply _unavailable _amgx_available _resolve _solver_factory
        _TRUE_RESIDUAL_WARN_FACTOR _TRUE_RESIDUAL_REL_CEILING _true_residual_limit
        _warn_if_residual_drifted _SolveReport _SMOOTHERS _CYCLES _VECTORS
        _AuxiliarySpace _bind _label _block_factory
    """,
    "space.ports": """
        _TEST_NAME _PROFILE_NAME ORTHOGONALITY_RTOL CUTOFF_RTOL TIE_RTOL DEPENDENT_SHARE
        PIVOT_RTOL_POWER INVERSE_ITERATION_SEED RAYLEIGH_RTOL _UNSET CORNER_CONGRUENCE
        _port_modes_type _pivot_rtol _fresh _keyword_signature _operator_integrand
        _vector_integrand _NotPositiveDefinite _ScaledFactor _spd_factor _FaceGram
        _closure_dofs _InverseSqrt _PortBase _edge_vector _rectangle _RectangularTE
        _RectangularTM _INTEGER _modes_shift _usable scipy
    """,
    "space.port_modes": """
        COPLANAR_RTOL TRACE_RTOL PLANARITY_FACTOR REAL_RTOL CLUSTER_RTOL SINGULAR_RTOL
        NORM_RTOL CUTOFF_RTOL RAYLEIGH_RTOL DEFECTIVE_RTOL SPAN_RTOL BLOCK_RTOL KIND_RTOL
        MATCH_MIN PIVOT_RTOL _CPU _check_mesh _vmap_error _forward_nesting _nested_forward_error
        _differentiated _Sink _Bottom _bottom _check_int _check_k0 _material _selection _Section
        _trace_check _scatter _Pencil _components _Spectrum _real_orthogonal_diagonaliser
        _takagi _cutoff_error _inverse _defective_error _real_span _diagonalise _block_diagonal
        _ritz _off_diagonal _check_modes _listed_modes _bordered _unit_vector _eigen_jvp
        _vanishes _eigen_vjp _ListedEigen _kinds _check_reference _span_affinity _match
    """,
    "space.evaluate": "EvaluatorBase SpaceEvaluator _Memo _drop_after_load",
    "space.trace": "TraceEvaluator",
    "space.space": "FunctionSpace",
    "space.facet_assembler": "SpaceFacetAssembler",
    "space.families": "DGFamily LagrangeFamily N1curlFamily RTFamily",
    "dg.navier_stokes": "_NoSlipWall CompressibleNavierStokes",
    "dg.shock": "ArtificialViscosity",
    "dg.admissibility": "AdmissibilityCheck",
    "dg.positivity": "PositivityLimiter",
    "dg.advection": "LinearAdvection",
    "dg.euler": "CompressibleEuler",
    "dg.imex": "ImplicitDiffusion",
    "element.element": "Triangle Tetrahedron",
    "mesh.mesh": "Mesh",
    "mesh.entities": "MeshEntities",
    "nn.buffer_dict": "BufferDict",
    "operator.condense": "Condenser",
    "sparse.matrix": "SparseMatrix",
    "sparse": "solve",
    "sparse.solve": """
        spsolve _solve_torch_sla _solve_fallback is_torch_sla_available
        is_petsc_available is_cupy_available
    """,
    "sparse.solve.torch_sla_solve": """
        is_torch_sla_available SparseSolveTorchSLA sparse_solve_torch_sla
    """,
    "sparse.solve.amg_solve": "is_pyamg_available cg_amg SparseSolveAMG sparse_solve_amg",
    "sparse.solve.cudss_solve": """
        CUDSS_STATUS_SUCCESS CUDSS_STATUS_NOT_INITIALIZED CUDSS_STATUS_ALLOC_FAILED
        CUDSS_STATUS_INVALID_VALUE CUDSS_STATUS_NOT_SUPPORTED CUDSS_STATUS_EXECUTION_FAILED
        CUDSS_STATUS_INTERNAL_ERROR CUDSS_PHASE_REORDERING CUDSS_PHASE_SYMBOLIC_FACTORIZATION
        CUDSS_PHASE_ANALYSIS CUDSS_PHASE_FACTORIZATION CUDSS_PHASE_REFACTORIZATION
        CUDSS_PHASE_SOLVE CUDSS_MTYPE_GENERAL CUDSS_MTYPE_SYMMETRIC CUDSS_MTYPE_HERMITIAN
        CUDSS_MTYPE_SPD CUDSS_MTYPE_HPD CUDSS_MVIEW_FULL CUDSS_MVIEW_LOWER CUDSS_MVIEW_UPPER
        CUDSS_BASE_ZERO CUDSS_BASE_ONE CUDSS_LAYOUT_COL_MAJOR CUDSS_LAYOUT_ROW_MAJOR
        CUDA_R_32F CUDA_R_64F CUDA_R_32I CUDA_R_64I _cudss_lib _get_cudss_lib
        _setup_cudss_functions _check_status CuDSSSolver splu_cudss CuDSSBatchSolver
        batch_solve_cudss CuDSSUniformBatchSolver
    """,
    "sparse.solve.cupy_solve": "SparseSolveCupy SparseLUSolveCupy",
    "sparse.solve.petsc_solve": """
        PETSc _get_petsc petscvec2tensor _coo_arrays SparseSolvePETSc SparseLUSolvePETSc
    """,
    "sparse.solve.scipy_solve": "SparseSolveScipy SparseLUSolveScipy",
    "sparse.solve.torch_solve": """
        coo_diagonal jacobi_precond identity_precond cg_py bicgstab_py lse_solver SparseSolveTorch
    """,
}


NAMES = {
    path: EXPORTS.get(path, "").split() + OTHER_NAMES.get(path, "").split()
    for path in EXPORTS.keys() | OTHER_NAMES.keys()
}


@pytest.mark.filterwarnings(
    "ignore:pyamg not available:UserWarning:tensormesh.sparse.solve.amg_solve"
)
@pytest.mark.parametrize("path", sorted(NAMES))
def test_old_paths_resolve(path):
    module = import_module(f"tensormesh.{path}")
    exports = EXPORTS.get(path, "").split()
    if exports:
        assert set(exports) <= set(module.__all__)
    parent = path.rpartition(".")[0]
    for name in NAMES[path]:
        value = getattr(module, name)
        # The two optional backend handles start out unset.
        assert value is not None or name in {"PETSc", "_cudss_lib"}, (path, name)
        if name in NAMES.get(parent, ()):
            assert value is getattr(import_module(f"tensormesh.{parent}"), name), (path, name)
    # The package attribute and the submodule have the same spelling.
    if path == "space.port_modes":
        assert callable(space.port_modes)


def _import_packages(root):
    program = r"""
import re
import warnings
from pathlib import Path

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    import tensormesh, tensormesh.space, tensormesh.dg, tensormesh.sparse

package = Path(tensormesh.__file__).resolve().parent
for warning in caught:
    if (warning.filename == "<string>"
            or Path(warning.filename).resolve().is_relative_to(package)
            or re.search(r"(?<![\w/\\])tensormesh\.[a-z_]\w*", str(warning.message), re.I)):
        raise SystemExit(f"{warning.filename}:{warning.lineno}: {warning.message}")
"""
    path = os.pathsep.join(filter(None, (str(root), os.getenv("PYTHONPATH"))))
    return subprocess.run(
        [sys.executable, "-c", program],
        cwd=root,
        env={**os.environ, "PYTHONPATH": path},
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_imports_are_quiet():
    result = _import_packages(ROOT)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "source, message, stacklevel, fails",
    [
        ("dependency.py", "optional backend", 1, False),
        ("tensormesh/dg.py", "deprecated name", 1, True),
        ("tensormesh/dg.py", "old name", 2, True),
        ("dependency.py", "TensorMesh.space changed", 1, True),
        ("dependency.py", "cache in project/TensorMesh.cache", 1, False),
        ("dependency.py", "tensormeshes", 1, False),
    ],
)
def test_import_warning_scope(tmp_path, source, message, stacklevel, fails):
    package = tmp_path / "tensormesh"
    package.mkdir()
    (package / "__init__.py").write_text("import dependency")
    for name in ("space", "dg", "sparse"):
        (package / f"{name}.py").touch()
    (tmp_path / "dependency.py").touch()
    (tmp_path / source).write_text(
        f"import warnings\nwarnings.warn({message!r}, DeprecationWarning, stacklevel={stacklevel})"
    )
    result = _import_packages(tmp_path)
    if fails:
        assert result.returncode != 0 and message in result.stderr
    else:
        assert result.returncode == 0, result.stderr


def test_file_sizes():
    package = ROOT / "tensormesh"
    oversized = {
        path.relative_to(package).as_posix()
        for path in package.rglob("*.py")
        if len(path.read_bytes().splitlines()) > 1000
    }
    assert oversized == {
        # Already over the limit on main.
        "assemble/builtin.py",
        "assemble/mixed_assembler.py",
        "element/basis.py",
        "element/element.py",
        "element/polynomial.py",
        "element/transformation.py",
        "mesh/mesh.py",
        "mesh/vtkhdf/writer.py",
        "mesh/entities.py",  # Allowed to remain together.
        # Remove each exception when that file is split.
        "dg/law.py",
        "space/assembler.py",
        "space/auxiliary.py",
        "space/port_modes.py",
        "space/ports.py",
    }


@pytest.fixture(scope="module")
def declarations():
    """Collect definitions, excluding re-exports. Only import modules sharing a name."""
    definitions, constants = defaultdict(set), defaultdict(set)
    package = ROOT / "tensormesh"
    for file in package.rglob("*.py"):
        path = file.relative_to(ROOT).with_suffix("")
        module = ".".join(path.parts).removesuffix(".__init__")
        for node in ast.parse(file.read_bytes(), filename=str(file)).body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                definitions[node.name].add(module)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    for part in ast.walk(target):
                        if (
                            isinstance(part, ast.Name)
                            and isinstance(part.ctx, ast.Store)
                            and part.id.isupper()
                        ):
                            constants[part.id].add(module)
    return definitions, constants


def _pairs(declarations):
    for name, modules in declarations.items():
        for left, right in combinations(sorted(modules), 2):
            a = getattr(import_module(left), name)
            b = getattr(import_module(right), name)
            yield name, left, right, a, b


def _duplicate_message(pairs):
    names = "\n".join(f"{name} in {left} and {right}" for name, left, right in sorted(pairs))
    return f"{names}\nUse one definition and import it, or add the pair to the list with a reason."


def _definition(obj):
    return ast.dump(ast.parse(inspect.getsource(obj)))


def test_no_duplicate_definitions(declarations):
    # A copied helper or constant may keep working until someone patches the old path.
    definitions, _ = declarations
    copies = {
        (name, left, right)
        for name, left, right, a, b in _pairs(definitions)
        if a.__module__ == left and b.__module__ == right and _definition(a) == _definition(b)
    }
    known = {
        ("_shape", "tensormesh.mesh.exodus", "tensormesh.mesh.vtkhdf._layout"),
        ("_sum", "tensormesh.ode.explicit_rungekutta", "tensormesh.ode.imex_rungekutta"),
        ("_complex_of", "tensormesh.space.assembler", "tensormesh.space.space"),
        # Laws and assemblers pickle their load hooks under separate module paths.
        ("_own_loaded_points", "tensormesh.dg.law", "tensormesh.space.assembler"),
        ("_share_loaded_points", "tensormesh.dg.law", "tensormesh.space.assembler"),
    }
    assert copies == known, _duplicate_message(copies ^ known)


def _possible_copy(a, b):
    try:
        return bool(a == b) or (type(a) is type(b) and type(a).__eq__ is object.__eq__)
    except (RuntimeError, ValueError):
        # Report multi-element tensors and arrays whose comparison has no single truth value.
        return True


def test_no_duplicate_constants(declarations):
    _, constants = declarations
    copies = {
        (name, left, right) for name, left, right, a, b in _pairs(constants) if _possible_copy(a, b)
    }
    known = {
        ("_TOL", "tensormesh.mesh.exodus", "tensormesh.mesh.vtkhdf._layout"),
        ("CPU", "tensormesh.mesh._periodic", "tensormesh.space.tables"),
        ("FLOAT64", "tensormesh.mesh._periodic", "tensormesh.space.tables"),
        ("CUTOFF_RTOL", "tensormesh.space.port_modes", "tensormesh.space.ports"),
        ("RAYLEIGH_RTOL", "tensormesh.space.port_modes", "tensormesh.space.ports"),
    }
    assert copies == known, _duplicate_message(copies ^ known)


def test_source_manifest():
    class Base:
        def inherited(self):
            return 17

        coefficient = 1.25

        @property
        def value(self):
            return 4

        @classmethod
        def build(cls):
            return cls()

        @staticmethod
        def count():
            return 9

    class Child(Base):
        pass

    # Resolve an old name through a forwarding module that omits it from dir().
    module = ModuleType(__name__)
    module.__getattr__ = {"Alias": Child}.__getitem__
    module.SETTINGS = {"a": (1, None), "b": frozenset({"y", "x"})}
    module.SENTINEL = object()
    module.TENSOR = torch.tensor(1)
    module.PATTERN = re.compile("abc")
    rows = dict(manifest(module, {"Alias"}))
    expected = {
        "Alias": "class Child(Base):\n    pass\n",
        "Alias.inherited": "def inherited(self):\n    return 17\n",
        "Alias.coefficient": "1.25",
        "Alias.value.fget": "@property\ndef value(self):\n    return 4\n",
        "Alias.build": "@classmethod\ndef build(cls):\n    return cls()\n",
        "Alias.count": "@staticmethod\ndef count():\n    return 9\n",
    }
    for name, text in expected.items():
        assert rows[name] == hashlib.sha256(text.encode()).hexdigest(), name
    assert rows["SENTINEL"] == "unhashed builtins.object"
    assert rows["TENSOR"] == "unhashed torch.Tensor"
    assert rows["PATTERN"] == "unhashed re.Pattern"
    module.SETTINGS = {"b": frozenset({"x", "y"}), "a": (1, None)}
    assert dict(manifest(module))["SETTINGS"] == rows["SETTINGS"]
    module.SETTINGS["a"] = (1, 2)
    assert dict(manifest(module))["SETTINGS"] != rows["SETTINGS"]


def test_source_manifest_command(tmp_path):
    package = tmp_path / "example_package"
    package.mkdir()
    (package / "__init__.py").write_text("VALUE = 3\n")
    command = [sys.executable, ROOT / "tests/_source_manifest.py", package.name]

    def run(*args):
        return subprocess.run(
            [*command, *args], cwd=tmp_path, check=False, text=True, capture_output=True, timeout=30
        )

    first = run()
    assert first.returncode == 0, first.stderr
    header, value = first.stdout.splitlines()
    assert header == f"# package {package.resolve()}"
    assert value == "VALUE," + hashlib.sha256(b"3").hexdigest()
    before = tmp_path / "before.csv"
    before.write_text(first.stdout + "Absent,123\nOther.method,456\n")
    second = run(before)
    assert second.returncode != 0
    assert second.stdout.splitlines() == [header, "Absent,missing", "Other.method,missing", value]
    assert "Traceback" not in second.stderr
