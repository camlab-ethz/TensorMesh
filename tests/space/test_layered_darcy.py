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


def test_energy_check_detects_layer_averaging(monkeypatch, capsys):
    # A layer average preserves the two exact cases. Autograd and finite
    # differences agree on the averaged model even for the perturbed triangle.
    example = load_example(monkeypatch)
    problem = example.Problem()
    solve = problem.solve

    def averaged(log_k):
        return solve(torch.where(problem.left, log_k[problem.left].mean(), log_k))

    monkeypatch.setattr(problem, "solve", averaged)
    assert not example.check(problem)
    output = capsys.readouterr().out
    assert "FAIL Max |cell gradient - energy|" in output
    assert "FAIL h=" not in output


@pytest.mark.parametrize("invalid", [float("nan"), float("inf")])
def test_darcy_check_rejects_nonfinite_results(monkeypatch, invalid):
    example = load_example(monkeypatch)
    monkeypatch.setattr(
        example, "infer", lambda problem, measured: (invalid, measured, 4)
    )
    assert example.main(["--check"]) != 0
