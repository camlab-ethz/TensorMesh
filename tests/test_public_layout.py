"""Import paths and file sizes before the DG, assembly and EM file splits."""

import hashlib
import subprocess
import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest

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
    "space.families": "DGFamily LagrangeFamily N1curlFamily",
    "dg.navier_stokes": "_NoSlipWall CompressibleNavierStokes",
    "dg.shock": "ArtificialViscosity",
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


@pytest.mark.filterwarnings(
    "ignore:pyamg not available:UserWarning:tensormesh.sparse.solve.amg_solve"
)
@pytest.mark.parametrize("path", sorted(EXPORTS.keys() | OTHER_NAMES.keys()))
def test_old_paths_resolve(path):
    module = import_module(f"tensormesh.{path}")
    exports = EXPORTS.get(path, "").split()
    if exports:
        assert set(exports) <= set(module.__all__)
    for name in exports + OTHER_NAMES.get(path, "").split():
        value = getattr(module, name)
        # The two optional backend handles start out unset.
        assert value is not None or name in {"PETSc", "_cudss_lib"}, (path, name)
    # The package attribute and the submodule have the same spelling.
    if path == "space.port_modes":
        assert callable(space.port_modes)


def test_imports_are_quiet():
    imports = "import tensormesh, tensormesh.space, tensormesh.dg, tensormesh.sparse"
    subprocess.run([sys.executable, "-Werror", "-c", imports], cwd=ROOT, check=True, timeout=60)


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


def test_source_manifest():
    class Base:
        def inherited(self):
            return 17

    class Child(Base):
        pass

    # Resolve an old name through a forwarding module that omits it from dir().
    module = ModuleType(__name__)
    module.__getattr__ = {"Alias": Child}.__getitem__
    rows = dict(manifest(module, {"Alias"}))
    assert rows == {
        "Alias": hashlib.sha256(b"class Child(Base):\n    pass\n").hexdigest(),
        "Alias.inherited": hashlib.sha256(b"def inherited(self):\n    return 17\n").hexdigest(),
    }
