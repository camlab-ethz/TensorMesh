"""Exercise the same mixed solve and checks as the layered Darcy example."""

from pathlib import Path

import pytest
import torch


def load_example(monkeypatch):
    directory = Path(__file__).resolve().parents[2] / "examples" / "inverse_design"
    script = directory / "layered_darcy.py"
    assert script.is_file(), f"Missing example {script}"
    monkeypatch.syspath_prepend(str(directory))
    import layered_darcy

    assert script.samefile(layered_darcy.__file__)
    return layered_darcy


def test_darcy_solution_and_gradients(monkeypatch):
    example = load_example(monkeypatch)
    assert example.main(["--check"]) == 0


def test_newton_solves_at_every_iterate(monkeypatch):
    example = load_example(monkeypatch)
    problem = example.Problem()
    solve = problem.solve
    iterates = []

    def record(log_k):
        iterates.append(log_k.detach())
        return solve(log_k)

    monkeypatch.setattr(problem, "solve", record)
    k, flow, steps = example.infer(problem, 4 / 3)
    assert 1 <= steps <= 5
    assert len(iterates) == steps + 1
    assert torch.all(iterates[0] == 0)
    assert torch.all(iterates[-1][~problem.left] == 0)
    assert (iterates[-1][problem.left].exp() - 2).abs().max() < 1e-6
    assert abs(k - 2) < 1e-6
    assert abs(flow - 4 / 3) < 1e-9


@pytest.mark.parametrize(
    "quantity,width", [("log k", 0.5), ("1/k", 0.5), ("1/k", 0.25)]
)
def test_darcy_detects_strip_averaging(monkeypatch, capsys, quantity, width):
    # Averaging over a vertical strip preserves the two series solutions.
    # Even the energy identity can hold when the averaged quantity is 1/k.
    example = load_example(monkeypatch)
    problem = example.Problem()
    solve = problem.solve
    strip = example.box_cells(problem.volume.mesh, (0, 0), (width, 1))

    def averaged(log_k):
        values = log_k[strip]
        if quantity == "1/k":
            # Pass the log permeability that gives the mean inverse permeability.
            effective = -torch.exp(-values).mean().log()
        else:
            effective = values.mean()
        return solve(torch.where(strip, effective, log_k))

    monkeypatch.setattr(problem, "solve", averaged)
    assert not example.check(problem)
    output = capsys.readouterr().out
    assert "FAIL Parallel Q" in output
    assert "FAIL Parallel max cell gradient error" in output
    assert "FAIL Perturbed max flux equation residual" in output
    if quantity == "log k":
        assert "FAIL Max |cell gradient - energy|" in output
    assert output.count("PASS h=") == 4


@pytest.mark.parametrize("invalid", [float("nan"), float("inf")])
def test_darcy_check_rejects_nonfinite_results(monkeypatch, invalid):
    example = load_example(monkeypatch)
    monkeypatch.setattr(
        example, "infer", lambda problem, measured: (invalid, measured, 4)
    )
    assert example.main(["--check"]) != 0
