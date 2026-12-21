"""The example examples/maxwell/port_mode_phase.py: S-parameters along sweeps with ``port_modes(reference=...)``.

Short sweeps of the example's guide at degree 1:

* through the tie of the parameter sweep (``delta`` from ``+1e-7`` to ``-1e-7``) the default S-parameters jump by
  about 2, the aligned ones change by the step times their derivative (halving the step halves the change);
* across the crossing of the frequency sweep (``k0`` from 3.6 to 3.7) the default listing reorders once, the aligned
  one keeps the order and its largest change halves with the step;
* the moduli of the aligned S-parameters are the default ones (reordered), with the same reciprocity and unitarity;
  ``main`` returns its schema, and sweeping the step with the largest change on its own keeps the jump of the
  default S-parameters and halves the change of the aligned ones with the step.

The example is imported with its directory on ``sys.path``, as tests/space/_reference.py imports
waveguide_sparams.py.
"""
import os
import sys

import pytest

EXAMPLE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                           "examples", "maxwell")


@pytest.fixture(scope="module")
def ex():
    if EXAMPLE_DIR not in sys.path:
        sys.path.insert(0, EXAMPLE_DIR)
    import port_mode_phase
    assert os.path.samefile(port_mode_phase.__file__, os.path.join(EXAMPLE_DIR, "port_mode_phase.py"))
    return port_mode_phase


@pytest.fixture(scope="module")
def guide(ex):
    return ex.Guide(ex.guide_mesh(), 1)


def _invariants(f):
    # the aligned S is the default one up to signs and the order: same moduli, symmetric and unitary as it
    assert f["modulus"] <= 1e-12 and f["unaligned"] == 0 and f["sign_changes_aligned"] == 0
    for key in ("reciprocity_default", "reciprocity_aligned", "unitarity_default", "unitarity_aligned"):
        assert f[key] <= 1e-11, (key, f[key])


def test_parameter_sweep_through_the_tie(ex, guide):
    # catches: aligned S-parameters that jump through the tie at delta = 0, or that change by more than a smooth step
    coarse = ex.run(guide, ex.parameter_point, ex.values(ex.DELTA, -ex.DELTA, 3))      # delta = +1e-7, 0, -1e-7
    fine = ex.run(guide, ex.parameter_point, ex.values(ex.DELTA, -ex.DELTA, 5))
    print(f"[measure] largest change per step: default {coarse['step_default']:.3f}, aligned "
          f"{coarse['step_aligned']:.3e} -> {fine['step_aligned']:.3e} at half the step")
    for f in (coarse, fine):
        _invariants(f)
        assert f["step_default"] > 1.9 and f["reorders_default"] == 0
    assert coarse["step_aligned"] <= 1e-5
    assert abs(fine["step_aligned"] / coarse["step_aligned"] - 0.5) <= 0.01


def test_frequency_sweep_across_the_crossing(ex, guide):
    # catches: a listing that does not follow the reference where two modes cross (rows and columns of S swap)
    coarse = ex.run(guide, ex.frequency_point, ex.values(3.6, 3.7, 6))
    fine = ex.run(guide, ex.frequency_point, ex.values(3.6, 3.7, 11))
    print(f"[measure] largest change per step: default {coarse['step_default']:.3f}, aligned "
          f"{coarse['step_aligned']:.3e} -> {fine['step_aligned']:.3e} at half the step")
    for f in (coarse, fine):
        _invariants(f)
        assert f["reorders_default"] == 1
    assert fine["step_aligned"] <= 0.6 * coarse["step_aligned"]


def test_main_returns_the_figures(ex, capsys):
    out = ex.main(degrees=(1,), delta_points=3, freq_points=3, refinements=2, halvings=2)
    assert set(out) == {"parameter", "frequency"}
    for name in out:
        assert list(out[name]) == [1] and set(out[name][1]) == {"levels", "zoom"}
        assert [f["points"] for f in out[name][1]["levels"]] == [3, 5]
        for kind in ("default", "aligned"):
            z = out[name][1]["zoom"][kind]
            assert len(z["changes"]) == 2 and z["from"] != z["to"]
    zoom = out["parameter"][1]["zoom"]                     # the tie: a jump that stays, a change that halves
    assert min(zoom["default"]["changes"]) > 1.9
    assert abs(zoom["aligned"]["changes"][1] / zoom["aligned"]["changes"][0] - 0.5) <= 0.01
    assert "parameter sweep, degree 1" in capsys.readouterr().out
    with pytest.raises(ValueError, match="at least two points"):
        ex.main(delta_points=1)
