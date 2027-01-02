"""Infer the permeability of the left half of a unit square from one outlet flow.

Darcy's law is u = -k grad p, with div u = 0. The pressures at x = 0 and
x = 1 are 1 and 0. The horizontal walls are sealed. We know k = 1 on the
right and seek k = exp(theta) on the left. Run with --check to compare
the mixed finite element solution and its derivatives with exact values.
"""

import argparse
import math
from typing import NamedTuple

import torch

from tensormesh import Condenser
from tensormesh.mesh import box_cells, structured_box
from tensormesh.space import (
    FunctionSpace,
    SpaceAssembler,
    SpaceFacetAssembler,
    SpaceField,
)

FIELDS = [SpaceField("u", "v"), SpaceField("p", "q")]
MEASURED_FLOW = 4 / 3
NEWTON_TOL = 1e-12


class Darcy(SpaceAssembler):
    fields = FIELDS

    def forward(self, u, v, divu, divv, p, q, inv_k):
        return inv_k * (u @ v) - p * divv - q * divu


class UnitPressure(SpaceFacetAssembler):
    fields = FIELDS

    def forward_vector(self, v, n):
        return -(v @ n)


class Solution(NamedTuple):
    flow: torch.Tensor
    u: torch.Tensor
    pressure: torch.Tensor
    residual: float


class Problem:
    """Reuse the spaces, wall constraints and pressure load as permeability changes."""

    def __init__(self, reverse=False):
        mesh = structured_box((0, 0), (1, 1), cells=(4, 2))
        self.left = box_cells(mesh, (0, 0), (0.5, 1))
        flux = FunctionSpace(mesh, "RT", 1)
        pressure = FunctionSpace(mesh, "DG", 0)
        self.volume = Darcy.from_spaces({"u": flux, "p": pressure})
        self.pressure_dofs = pressure.cell_dofs[:, 0]
        self.cells = flux.evaluator()
        self.outlet = flux.trace(mesh.entities.side_set_facets("xmax"))

        # Pressure enters through the boundary term from integrating grad p by parts.
        end = "xmax" if reverse else "xmin"
        self.b = UnitPressure.from_assembler(self.volume, facets=end).assemble_vector()
        layout = self.volume.layout
        walls = layout.boundary_mask("u", selector="ymin")
        walls |= layout.boundary_mask("u", selector="ymax")
        self.condense = Condenser(walls)

    def solve(self, log_k):
        """Assemble with one log permeability per triangle and measure flow at x = 1."""
        K = self.volume(element_data={"inv_k": torch.exp(-log_k)})
        K_free, b_free = self.condense(K, self.b)
        z = K_free.solve(b_free, method="lu")
        fields = self.volume.layout.split(self.condense.recover(z))
        u = fields["u"]
        normal_flux = (self.outlet.value(u, "minus") * self.outlet.normal).sum(-1)
        flow = (normal_flux * self.outlet.FxW).sum()
        with torch.no_grad():
            residual = (K_free @ z - b_free).norm() / b_free.norm()
            if not (
                torch.isfinite(z).all() and flow.isfinite() and residual.isfinite()
            ):
                raise ArithmeticError("Non-finite Darcy solution, flow or residual")
        return Solution(flow, u, fields["p"][self.pressure_dofs], residual.item())


def infer(problem, measured):
    """Take up to five Newton steps, differentiating through each new solve."""
    theta = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    for steps in range(6):
        flow = problem.solve(theta * problem.left).flow
        error = flow - measured
        if abs(error.item()) < NEWTON_TOL or steps == 5:
            return theta.exp().item(), flow.item(), steps
        (slope,) = torch.autograd.grad(flow, theta)
        if not math.isfinite(slope.item()) or slope.item() == 0:
            raise ArithmeticError(f"Invalid Newton sensitivity {slope.item()}")
        theta = (theta - error / slope).detach().requires_grad_()


def check(problem):
    """Report the comparisons, stopping if a solve or Newton step is invalid."""
    results = []

    def report(passed, message):
        print("PASS" if passed else "FAIL", message)
        results.append(passed)

    def below(name, value, bound):
        passed = math.isfinite(value) and value < bound
        report(passed, f"{name} = {value:.3e} (require < {bound:g})")

    def close(name, value, expected, tol=1e-9):
        label = f"{name} = {value:.12g}, absolute error vs {expected:.12g}"
        below(label, abs(value - expected), tol)

    def max_error(name, value, expected):
        below(name, (value - expected).abs().max().item(), 1e-9)

    def balance(label, solution):
        cells = problem.cells
        divergence = (cells.div(solution.u.detach()) * cells.JxW).sum(1)
        below(
            f"{label} max |cell integral of div u|",
            divergence.abs().max().item(),
            1e-10,
        )
        below(f"{label} relative residual", solution.residual, 1e-10)

    # The two half-width resistances add. Q = 2 / (1 + exp(-theta))
    # and dQ/dtheta = Q (1 - Q/2). The flux is constant, exactly in RT.
    mesh = problem.volume.mesh
    x, y = mesh.points[mesh.elements()].mean(1).unbind(-1)
    for k, exact_flow, exact_slope in [(1, 1, 1 / 2), (2, 4 / 3, 4 / 9)]:
        label = "theta=0" if k == 1 else "theta=log(2)"
        theta = torch.tensor(math.log(k), dtype=torch.float64, requires_grad=True)
        solution = problem.solve(theta * problem.left)
        (slope,) = torch.autograd.grad(solution.flow, theta)
        close(f"{label} Q", solution.flow.item(), exact_flow)
        close(f"{label} dQ/dtheta", slope.item(), exact_slope)
        balance(label, solution)
        # Only the mean pressure enters because div v is constant on each triangle.
        # The pressure is linear there, so the mean is its value at the centroid.
        mean = torch.where(x < 0.5, 1 - exact_flow * x / k, exact_flow * (1 - x))
        max_error(f"{label} max pressure error", solution.pressure, mean)

    reverse = Problem(reverse=True)
    swapped = reverse.solve(math.log(2) * reverse.left.double())
    close("k=2 swapped pressures Q", swapped.flow.item(), -4 / 3)

    # Parallel layers share p = 1 - x. The flux (k, 0) is tangent to the
    # interface, so Q = (2 + 1)/2. Each triangle has area 1/16 and
    # |u|^2/k = k, giving the exact sensitivity to that cell's log k.
    parallel_k = 1 + (y < 0.5).double()
    log_k = parallel_k.log().requires_grad_()
    parallel = problem.solve(log_k)
    (gradient,) = torch.autograd.grad(parallel.flow, log_k)
    close("Parallel Q", parallel.flow.item(), 3 / 2)
    max_error("Parallel max pressure error", parallel.pressure, 1 - x)
    max_error("Parallel max cell gradient error", gradient, parallel_k / 16)
    balance("Parallel", parallel)

    k, flow, steps = infer(problem, MEASURED_FLOW)
    mismatch = abs(flow - MEASURED_FLOW)
    report(
        0 < steps <= 5 and mismatch < NEWTON_TOL,
        f"Newton steps = {steps} (limit 5), final Q = {flow:.12g}, "
        f"|Q - 4/3| = {mismatch:.3e} (require < {NEWTON_TOL:g})",
    )
    close("Recovered k", k, 2, 1e-6)

    # Break the layer symmetry. Only triangle 0 has k = 2, all others have k = 1.
    log_k = torch.zeros_like(problem.left, dtype=torch.float64)
    log_k[0] = math.log(2)
    solution = problem.solve(log_k.requires_grad_())
    balance("Perturbed", solution)
    (gradient,) = torch.autograd.grad(solution.flow, log_k)
    ad = gradient[0].item()
    for h in (1e-5, 5e-6):
        delta = torch.zeros_like(log_k)
        delta[0] = h
        plus = problem.solve(log_k.detach() + delta).flow
        minus = problem.solve(log_k.detach() - delta).flow
        fd = ((plus - minus) / (2 * h)).item()
        tol = 1e-6 * max(1, abs(fd))
        report(
            math.isfinite(fd) and abs(fd) > 1e-5,
            f"h={h:g} FD = {fd:.12g} (require |FD| > 1e-5)",
        )
        report(
            math.isfinite(fd) and abs(ad - fd) <= tol,
            f"h={h:g} AD = {ad:.12g}, |AD - FD| = {abs(ad - fd):.3e} (require <= {tol:g})",
        )

    # Test the flux equation again with the requested k in each triangle.
    # The assembled system can have a tiny residual even if it averaged 1/k.
    cells = problem.cells
    u = cells.value(solution.u.detach())
    weights = cells.JxW / log_k.detach().exp()[:, None]
    lhs = cells.load(
        value=u * weights[..., None],
        derivative=-solution.pressure.detach()[:, None] * cells.JxW,
    )
    layout = problem.volume.layout
    free = ~layout.split(problem.condense.dirichlet_mask)["u"]
    residual = lhs - layout.split(problem.b)["u"]
    below(
        "Perturbed max flux equation residual", residual[free].abs().max().item(), 1e-10
    )

    # At unit pressure drop Q = b_free @ z. By symmetry dQ = -z @ dK_free @ z.
    # Only the RT mass term varies. Integrate each cell's contribution independently.
    energy = (u.square().sum(-1) * weights).sum(1)
    max_error("Max |cell gradient - energy|", gradient, energy)
    close("Sum of cell energies vs Q", energy.sum().item(), solution.flow.item())
    close("Sum of cell gradients vs Q", gradient.sum().item(), solution.flow.item())
    return all(results)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="check the solution and gradients"
    )
    args = parser.parse_args(argv)
    problem = Problem()
    try:
        if args.check:
            passed = check(problem)
        else:
            k, flow, steps = infer(problem, MEASURED_FLOW)
            passed = abs(flow - MEASURED_FLOW) < NEWTON_TOL and math.isfinite(k)
            if passed:
                print(
                    f"Recovered k = {k:.12g} from Q = {flow:.12g} in {steps} Newton steps."
                )
            else:
                print(
                    f"FAIL Newton stopped at k = {k:.12g}, Q = {flow:.12g} after {steps} steps."
                )
    except ArithmeticError as error:
        print("FAIL", error)
        passed = False
    print("One flow measurement cannot identify an arbitrary permeability field.")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
