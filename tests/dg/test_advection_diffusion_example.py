"""The periodic waves in the DG advection–diffusion example must run on CPU."""

import importlib.util
import math
import re
from pathlib import Path

import pytest
import torch

from ..space import _reference as R
from . import _reference_dg as G
from . import _viscous_reference as V
from ._viscous_reference import DT, close


@pytest.fixture(scope="module")
def imex_example():
    path = Path(__file__).resolve().parents[2] / "examples" / "fluid" / "dg_imex" / "common.py"
    spec = importlib.util.spec_from_file_location("dg_imex_example", path)
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    return example


def test_periodic_wave_example(imex_example, capsys):
    assert imex_example.check()
    output = capsys.readouterr().out
    ratios = re.findall(r"ratio (\S+) \(required >= 4\)", output)
    # The check requires fourfold refinement. Keep a margin on every platform we test.
    assert len(ratios) == 4 and all(float(ratio) >= 5 for ratio in ratios)
    assert "shock" in output


@pytest.mark.parametrize("profile, mode", [("wave", (1, 1)), ("x_wave", (1, 0))])
def test_periodic_wave_reference(imex_example, profile, mode):
    # Integrate the returned states with independent basis tables and quadrature.
    nu = torch.tensor(0.02, dtype=DT, requires_grad=True)
    t_end = 0.01
    k = [2 * math.pi * m for m in mode]
    exact = V.heat_solution(k, nu.item(), phase=0, velocity=[1.0, 0.5], offset=1.0)
    decay = 2 * sum(component**2 for component in k) * t_end
    derivative = -decay * math.exp(-decay * nu.item()) / 2
    rule = R.triangle_rule(6)
    errors, derivative_errors = [], []
    for n in (6, 12):
        energy, law, u0, u = imex_example.wave_energy(
            n, nu, t_end, 10, getattr(imex_example, profile)
        )
        W = law.space
        assert W.degree == 2 and len(law.boundary) == 0
        assert torch.isfinite(law.lifted_gradient(u, t_end)).all()
        mass = G.own_integral(W.mesh, 2, W.cell_dofs, torch.stack((u0, u)), rule)
        assert (mass - 1).abs().max().item() < 1e-11
        reference = G.own_error(W.mesh, 2, W.cell_dofs, u, lambda x: 1.0, rule).square()
        close(energy, reference[0], rtol=1e-12, atol=1e-12, what="wave energy")
        error = G.own_error(W.mesh, 2, W.cell_dofs, u, lambda x: exact(x, t_end), rule)
        errors.append(error.item())
        grad = torch.autograd.grad(energy, nu)[0].item()
        assert grad < 0
        derivative_errors.append(abs(grad - derivative))
    assert errors[1] <= errors[0] / 5
    assert derivative_errors[1] <= derivative_errors[0] / 5


def test_periodic_wave_rejects_zero_velocity(imex_example, monkeypatch, capsys):
    # Stop advection in the law but keep the exact wave travelling at its original speed.
    monkeypatch.setattr(imex_example, "VELOCITY", (0.0, 0.0))
    assert not imex_example.check()
    assert "FAIL L2 error" in capsys.readouterr().out


def test_periodic_wave_rejects_swapped_velocity(imex_example, monkeypatch, capsys):
    # Swapping the components leaves the diagonal wave's speed unchanged.
    monkeypatch.setattr(imex_example, "VELOCITY", (0.5, 1.0))
    assert not imex_example.check()
    assert "FAIL x wave L2 error" in capsys.readouterr().out


def test_periodic_wave_rejects_anisotropic_diffusion(imex_example, monkeypatch, capsys):
    # Keep the sum of the diagonal diffusivities while moving all diffusion to x.
    def x_only(law, u, grad_u, x, t):
        return law.diffusion * grad_u * grad_u.new_tensor([2.0, 0.0])

    monkeypatch.setattr(imex_example.LinearAdvection, "viscous_flux", x_only)
    assert not imex_example.check()
    output = capsys.readouterr().out
    assert "FAIL x wave L2 error" in output
    assert "FAIL x wave dE/dnu error" in output


def test_periodic_wave_rejects_doubled_diffusion(imex_example, monkeypatch, capsys):
    # AD and finite differences both see the same wrong diffusivity.
    make_law = imex_example.make_law
    monkeypatch.setattr(imex_example, "make_law", lambda n, degree, nu: make_law(n, degree, 2 * nu))
    assert not imex_example.check()
    assert "FAIL dE/dnu error" in capsys.readouterr().out


def test_periodic_wave_rejects_zero_sensitivity(imex_example, monkeypatch, capsys):
    # If time stands still, AD and finite differences agree at zero. This must fail.
    monkeypatch.setattr(imex_example, "imex", lambda law, scheme, implicit, u0, t_end, steps: u0)
    assert not imex_example.check()
    assert "FAIL" in capsys.readouterr().out


def test_periodic_wave_reports_missing_gradient(imex_example, capsys):
    with torch.no_grad():
        assert not imex_example.check()
    output = capsys.readouterr().out
    assert "FAIL" in output and "missing dE/dnu" in output and "shock" in output
