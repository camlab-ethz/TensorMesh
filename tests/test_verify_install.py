"""``python -m tensormesh.verify_install`` judges its Poisson result (CPU, gmsh required).

The check used to print OK and "All required checks passed." and exit with status 0 whatever the error of
the solve. An error that is not finite or above ``MAX_RELATIVE_ERROR`` now fails it: the solve line says
FAILED, the final line is not printed and the exit status is 1. Each test runs in an empty temporary working
directory, where the check caches its gmsh mesh.
"""
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

import tensormesh
from tensormesh import verify_install

FINAL_LINE = "All required checks passed."


@pytest.fixture(autouse=True)
def in_tmp_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def run(*args):
    """``python *args`` in the working directory, with this checkout of tensormesh first on the path."""
    env = dict(os.environ)
    root = str(Path(tensormesh.__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join([root] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    return subprocess.run([sys.executable, *args], capture_output=True, text=True, env=env, timeout=600)


def test_the_command_passes_with_status_0():
    result = run("-m", "tensormesh.verify_install")
    assert result.returncode == 0, result.stderr
    assert "[CPU ] Poisson 2D ... OK" in result.stdout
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
