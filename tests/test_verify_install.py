"""``python -m tensormesh.verify_install`` judges its Poisson result (CPU, gmsh required).

The check used to print OK and "All required checks passed." and exit with status 0 whatever the error of
the solve. An error that is not finite or above ``MAX_RELATIVE_ERROR`` now fails it: the solve line says
FAILED, the final line is not printed and the exit status is 1. The mesh of the check must not depend on the
user's gmsh options or on a mesh cached in the working directory. Each test runs in an empty temporary
working directory, and gmsh runs only in child processes, so that its session and the SIGINT handler it sets
stay out of the pytest process.
"""
import math
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import tensormesh
from tensormesh import verify_install

FINAL_LINE = "All required checks passed."


@pytest.fixture(autouse=True)
def in_tmp_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def run(*args, env=None):
    """``python *args`` in the working directory, with this checkout of tensormesh first on the path and the
    variables ``env`` added to the environment."""
    env = {**os.environ, **(env or {})}
    root = str(Path(tensormesh.__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join([root] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    return subprocess.run([sys.executable, *args], capture_output=True, text=True, env=env, timeout=600)


def test_the_command_passes_with_status_0():
    result = run("-m", "tensormesh.verify_install")
    assert result.returncode == 0, result.stderr
    assert "[CPU ] Poisson 2D ... OK" in result.stdout
    assert result.stdout.rstrip().endswith(FINAL_LINE)


# catches: a healthy install failing the check because of the user's gmsh options or of a mesh cached in the
# working directory. With Mesh.MeshSizeFactor = 3 in ~/.gmsh-options, Mesh.gen_rectangle(chara_length=0.1) has
# 30 nodes instead of 143 and the error is 7.2e-2, and its default cache keeps that mesh for later runs. The setup
# and the check run in child processes with a temporary home, so that the gmsh options of whoever runs pytest
# change neither.
@pytest.mark.parametrize("disturbance", ["gmsh_options", "cached_mesh"])
def test_the_command_ignores_gmsh_options_and_cached_meshes(tmp_path, disturbance):
    home = tmp_path / "home"
    home.mkdir()
    env = {"HOME": str(home), "GMSH_HOME": str(home)}                        # gmsh reads its options from either
    if disturbance == "gmsh_options":
        for name in (".gmsh-options", "gmsh-options"):                        # the name on Windows has no dot
            (home / name).write_text("Mesh.MeshSizeFactor = 3;\n")
        # gmsh reads its file
        setup = run("-c", "import gmsh, sys; gmsh.initialize(); factor = gmsh.option.getNumber('Mesh.MeshSizeFactor'); "
                          "gmsh.finalize(); sys.exit(0 if factor == 3 else f'Mesh.MeshSizeFactor = {factor}')", env=env)
    else:
        # a coarse mesh at the default cache path of Mesh.gen_rectangle(chara_length=0.1), as such a run leaves it,
        # and gen_rectangle reads it back
        setup = run("-c", "from tensormesh import Mesh; coarse = Mesh.gen_rectangle(chara_length=0.3, "
                          "cache_path='.gmsh_cache/rectangle_0.0_1.0_0.0_1.0_0.1_1_tri.msh').n_points; "
                          "cached = Mesh.gen_rectangle(chara_length=0.1).n_points; "
                          "assert cached == coarse < 100, (coarse, cached)", env=env)
    assert setup.returncode == 0, setup.stdout + setup.stderr
    result = run("-m", "tensormesh.verify_install", env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    line = next(line for line in result.stdout.splitlines() if line.startswith("[CPU ] Poisson 2D"))
    error = float(line.split("L2 error = ")[1].split()[0])
    assert " OK " in line and error < 0.02, line             # 1.2e-2 on the mesh of the check, 7.2e-2 on the coarse one
    assert result.stdout.rstrip().endswith(FINAL_LINE)
    if disturbance == "gmsh_options":
        assert not (tmp_path / ".gmsh_cache").exists()                     # nothing cached for later runs


# catches: the check meshing in a Gmsh session that the caller has open. It added its square to the caller's
# model, solved both (error 0.47 for a second square, status 1), then finalized the session and so threw the
# caller's unsaved model away. It must raise instead and leave the session, the model and the options alone.
def test_with_a_gmsh_session_open_the_check_raises_and_leaves_the_session_alone():
    result = run("-c", textwrap.dedent("""\
        import gmsh
        from tensormesh import verify_install
        gmsh.initialize(readConfigFiles=False)
        gmsh.model.add("work")
        gmsh.model.geo.addPoint(0, 0, 0)
        gmsh.model.geo.synchronize()
        names = ["General.Terminal", "Mesh.MshFileVersion", "Mesh.ElementOrder"]
        options = [gmsh.option.getNumber(name) for name in names]
        for call in (verify_install.main, lambda: verify_install.solve_poisson("cpu")):
            try:
                call()
            except RuntimeError as error:
                assert "python -m tensormesh.verify_install" in str(error), error
            else:
                raise SystemExit("no RuntimeError")
            assert gmsh.isInitialized(), "the session was finalized"
            assert (gmsh.model.list(), gmsh.model.getCurrent()) == (["", "work"], "work"), gmsh.model.list()
            assert gmsh.model.getEntities() == [(0, 1)], gmsh.model.getEntities()
            assert [gmsh.option.getNumber(name) for name in names] == options
        """))
    assert result.returncode == 0, result.stdout + result.stderr


# catches: the check replacing the SIGINT handler of the process. gmsh.initialize() installs SIG_DFL unless it
# is called with interruptible=False, and gmsh.finalize() does not put the previous handler back.
def test_the_check_keeps_the_sigint_handler():
    result = run("-c", textwrap.dedent("""\
        import signal
        from tensormesh import verify_install
        def handler(signum, frame):
            pass
        signal.signal(signal.SIGINT, handler)
        verify_install.solve_poisson("cpu")
        assert signal.getsignal(signal.SIGINT) is handler, signal.getsignal(signal.SIGINT)
        """))
    assert result.returncode == 0, result.stdout + result.stderr


# catches: the check failing before it meshes when the gmsh bindings are older than the features it uses, which
# the requirements allow (they name gmsh without a version). gmsh.initialize takes interruptible from gmsh 4.12.0
# on, and gmsh.isInitialized exists from 4.9.4 on. The child gives the installed bindings the interface of the
# older ones: gmsh.initialize with the signature of gmsh 4.11, or no gmsh.isInitialized.
@pytest.mark.parametrize("binding", ["initialize_of_4_11", "no_isInitialized"])
def test_the_check_runs_with_older_gmsh_bindings(binding):
    result = run("-c", textwrap.dedent(f"""\
        import gmsh
        from tensormesh import verify_install
        if "{binding}" == "initialize_of_4_11":
            initialize = gmsh.initialize
            def initialize_of_4_11(argv=[], readConfigFiles=True, run=False):
                initialize(argv, readConfigFiles, run)
            gmsh.initialize = initialize_of_4_11
        else:
            del gmsh.isInitialized
        verify_install.main()
        """))
    assert result.returncode == 0, result.stdout + result.stderr
    line = next(line for line in result.stdout.splitlines() if line.startswith("[CPU ] Poisson 2D"))
    assert " OK " in line and float(line.split("L2 error = ")[1].split()[0]) < 0.02, line
    assert result.stdout.rstrip().endswith(FINAL_LINE)


# catches: a NaN or a large error reported as OK, with the final line and exit status 0
@pytest.mark.parametrize("error, passes", [(1.185e-2, True), (0.05, True), (0.06, False), (math.inf, False),
                                           (math.nan, False)])
def test_the_error_ceiling(monkeypatch, capsys, error, passes):
    monkeypatch.setattr(verify_install, "solve_poisson", lambda device: error)
    if passes:
        verify_install.main()
    else:
        with pytest.raises(SystemExit) as exit_info:
            verify_install.main()
        assert exit_info.value.code == 1
    out, err = capsys.readouterr()
    assert ("Poisson 2D ... OK" in out) == passes and ("Poisson 2D ... FAILED" in out) == (not passes)
    assert (FINAL_LINE in out) == passes
    assert ("not finite or above 0.05" in err) == (not passes)


# catches: a NaN on the GPU reported as OK because the CPU solve was good, or the reverse. The GPU is
# simulated: CUDA is reported available, the solves are stubbed and so is the backend table.
@pytest.mark.parametrize("failing_device", [None, "cpu", "cuda"])
def test_with_a_gpu_both_solves_are_judged(monkeypatch, capsys, failing_device):
    monkeypatch.setattr(verify_install.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(verify_install.torch_sla, "show_backends", lambda: None)
    monkeypatch.setattr(verify_install, "solve_poisson",
                        lambda device: math.nan if device == failing_device else 1.185e-2)
    if failing_device is None:
        verify_install.main()
    else:
        with pytest.raises(SystemExit) as exit_info:
            verify_install.main()
        assert exit_info.value.code == 1
    out = capsys.readouterr().out
    assert f"[CPU ] Poisson 2D ... {'FAILED' if failing_device == 'cpu' else 'OK'} " in out
    assert f"[CUDA] Poisson 2D ... {'FAILED' if failing_device == 'cuda' else 'OK'} " in out
    assert (FINAL_LINE in out) == (failing_device is None)


def test_the_command_exits_with_status_1_on_a_nan():
    result = run("-c", "import tensormesh.verify_install as v; v.solve_poisson = lambda device: float('nan'); v.main()")
    assert result.returncode == 1
    assert "Poisson 2D ... FAILED   L2 error = nan" in result.stdout
    assert FINAL_LINE not in result.stdout
