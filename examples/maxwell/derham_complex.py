"""Checks of the discrete de Rham complex of ``tensormesh.space`` at degrees 1 to 4.

The matrices of ``discrete_gradient`` G ("Lagrange" k -> "N1curl" k), ``discrete_curl`` C ("N1curl" k ->
"RT" k in 3-D, -> "DG" k - 1 in 2-D), ``discrete_rot`` R (2-D, "Lagrange" k -> "RT" k) and
``discrete_divergence`` D ("RT" k -> "DG" k - 1), checked in five ways:

``complex``
    ``||C G||_2 / (||C||_2 ||G||_2)`` and ``||D C||_2 / (||D||_2 ||C||_2)`` (2-D: ``C G`` and ``D R``) on an
    unstructured mesh of the unit cube (square), without and with essential conditions on the boundary;
``exact``
    the largest relative difference between the derivative of a random discrete function and the function of
    the mapped DOFs, at the quadrature points (``W.evaluator().value(G @ u)`` against
    ``V.evaluator().grad(u)``, ...);
``betti``
    the dimensions ``dim ker d_i - rank d_{i-1}`` of the cohomology of the complex on a cube, a cube with a
    through-hole and a cube with a cavity (a square and a square with a hole in 2-D), without and with
    essential conditions on the whole boundary, by dense singular value decompositions;
``commuting``
    ``|| d I u - I d u ||`` in L2, relative to ``|| d u ||``, for a smooth field ``u`` on uniform refinements:
    zero up to the quadrature error of the moments where the interpolants commute (the curl between the
    Nedelec and Raviart-Thomas moments; the divergence against the L2 projection onto "DG", reported
    separately), and the interpolation error of the nodal "Lagrange" and "DG" interpolants otherwise;
``weak``
    ``max |B - M A| / max |B|`` for the weak derivatives ``B`` assembled from forms (``∫ w · grad u``,
    ``∫ q · curl w``, ``∫ v div q``, ...) and the mass matrices ``M`` of the targets.

Usage::

    python derham_complex.py                                    # all checks, degrees 1-4
    python derham_complex.py --checks complex exact --degrees 2 3 --json derham.json
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

import numpy as np  # noqa: E402
import scipy.sparse.linalg  # noqa: E402
import torch  # noqa: E402

from tensormesh import Mesh  # noqa: E402
from tensormesh.mesh import structured_box  # noqa: E402
from tensormesh.space import (FunctionSpace, SpaceAssembler, SpaceField, discrete_curl,  # noqa: E402
                              discrete_divergence, discrete_gradient, discrete_rot)

DT = torch.float64


def spaces(mesh, k):
    return (FunctionSpace(mesh, "Lagrange", k), FunctionSpace(mesh, "N1curl", k), FunctionSpace(mesh, "RT", k),
            FunctionSpace(mesh, "DG", k - 1))


def chains(mesh, k, essential=None):
    """The maps of the complex(es) of the mesh: [[G, C, D]] in 3-D, [[G, C], [R, D]] in 2-D."""
    V, W, Q, U = spaces(mesh, k)
    if mesh.entities.dim == 3:
        return [[discrete_gradient(V, W, essential=essential), discrete_curl(W, Q, essential=essential),
                 discrete_divergence(Q, U, essential=essential)]]
    return [[discrete_gradient(V, W, essential=essential), discrete_curl(W, U, essential=essential)],
            [discrete_rot(V, Q, essential=essential), discrete_divergence(Q, U, essential=essential)]]


def csr(A):
    return A.to_scipy_coo().tocsr()


def norm2(A):
    """The largest singular value of a sparse matrix (0 for an empty one)."""
    if min(A.shape) == 0 or A.nnz == 0:
        return 0.0
    if min(A.shape) < 3:
        return float(np.linalg.norm(A.toarray(), 2))
    return float(scipy.sparse.linalg.svds(A.astype(np.float64), k=1, return_singular_vectors=False,
                                          random_state=0)[0])


def unit_mesh(D, h):
    if D == 3:
        return Mesh.gen_cube(chara_length=h).double()
    return Mesh.gen_rectangle(chara_length=h, element_type="tri").double()


# --------------------------------------------------------------------------------------
# complex property and exactness
# --------------------------------------------------------------------------------------
def check_complex(degrees, h3=0.3, h2=0.15):
    rows = []
    for D, h in ((3, h3), (2, h2)):
        mesh = unit_mesh(D, h)
        for k in degrees:
            for essential in (None, True):
                worst = 0.0
                for chain in chains(mesh, k, essential):
                    for A, B in zip(chain[:-1], chain[1:]):
                        a, b = csr(A), csr(B)
                        nab, na, nb = norm2(b @ a), norm2(a), norm2(b)
                        worst = max(worst, nab / (na * nb) if na * nb > 0 else 0.0)
                rows.append(dict(D=D, k=k, cells=mesh.entities.n_cell, essential=bool(essential), ratio=worst))
                print(f"  {D}-D k={k} {'with' if essential else 'without'} essential conditions "
                      f"({mesh.entities.n_cell} cells): max ||B A||_2 / (||B||_2 ||A||_2) = {worst:.1e}")
    return rows


def check_exact(degrees, h3=0.3, h2=0.15):
    rows = []
    for D, h in ((3, h3), (2, h2)):
        mesh = unit_mesh(D, h)
        for k in degrees:
            V, W, Q, U = spaces(mesh, k)
            g = torch.Generator().manual_seed(k)
            u, e, q = (torch.randn(S.n_dofs, generator=g, dtype=DT) for S in (V, W, Q))
            order = 2 * k + 1
            ev = {S: S.evaluator(order) for S in (V, W, Q, U)}

            def rel(a, b):
                return float((a - b).abs().max() / b.abs().max())

            gu = ev[V].grad(u)
            out = {"grad": rel(ev[W].value(discrete_gradient(V, W) @ u), gu),
                   "div": rel(ev[U].value(discrete_divergence(Q, U) @ q), ev[Q].div(q))}
            if D == 3:
                out["curl"] = rel(ev[Q].value(discrete_curl(W, Q) @ e), ev[W].curl(e))
            else:
                out["curl"] = rel(ev[U].value(discrete_curl(W, U) @ e), ev[W].curl(e))
                out["rot"] = rel(ev[Q].value(discrete_rot(V, Q) @ u), torch.stack([gu[..., 1], -gu[..., 0]], -1))
            rows.append(dict(D=D, k=k, **out))
            print(f"  {D}-D k={k}: " + ", ".join(f"{key} {value:.1e}" for key, value in out.items()))
    return rows


# --------------------------------------------------------------------------------------
# Betti numbers
# --------------------------------------------------------------------------------------
DOMAINS = {
    "square": (lambda: structured_box((0, 0), (1, 1), cells=3), (1, 0, 0)),
    "square with a hole": (lambda: structured_box((0, 0), (1, 1), cells=3,
                                                  cutouts=[((1 / 3, 1 / 3), (2 / 3, 2 / 3))]), (1, 1, 0)),
    "cube": (lambda: structured_box((0, 0, 0), (1, 1, 1), cells=3), (1, 0, 0, 0)),
    "cube with a through-hole": (lambda: structured_box((0, 0, 0), (1, 1, 1), cells=3,
                                                        cutouts=[((1 / 3, 1 / 3, -1), (2 / 3, 2 / 3, 2))]),
                                 (1, 1, 0, 0)),
    "cube with a cavity": (lambda: structured_box((0, 0, 0), (1, 1, 1), cells=3,
                                                  cutouts=[((1 / 3, 1 / 3, 1 / 3), (2 / 3, 2 / 3, 2 / 3))]),
                           (1, 0, 1, 0)),
}


def rank(A):
    if min(A.shape) == 0:
        return 0
    s = np.linalg.svd(A.to_dense().numpy(), compute_uv=False)
    return int((s > 1e-9 * s[0]).sum()) if s[0] > 0 else 0


def cohomology(chain):
    sizes = [chain[0].shape[1]] + [A.shape[0] for A in chain]
    ranks = [rank(A) for A in chain]
    return [n - (ranks[i] if i < len(ranks) else 0) - (ranks[i - 1] if i > 0 else 0) for i, n in enumerate(sizes)]


def check_betti(degrees):
    rows = []
    for name, (build, betti) in DOMAINS.items():
        mesh = build()
        for k in degrees:
            for essential in (False, True):
                start = time.perf_counter()
                expected = list(betti[::-1]) if essential else list(betti)
                found = [cohomology(chain) for chain in chains(mesh, k, essential)]
                ok = all(f == expected for f in found)
                rows.append(dict(domain=name, k=k, essential=essential, expected=expected, found=found, ok=ok))
                print(f"  {name:26s} k={k} {'with' if essential else 'without'} essential conditions: "
                      f"{found} (expected {expected}) {'ok' if ok else 'MISMATCH'} "
                      f"[{time.perf_counter() - start:.1f} s]", flush=True)
    return rows


# --------------------------------------------------------------------------------------
# commuting diagrams for smooth fields
# --------------------------------------------------------------------------------------
def smooth_scalar(x):
    return torch.sin(1.3 * x[:, 0] + 0.2) * torch.cos(0.9 * x[:, 1]) * torch.exp(0.7 * x[:, -1])


def smooth_vector(x):
    if x.shape[1] == 2:
        return torch.stack([torch.sin(x[:, 1] + 0.3) * torch.exp(0.5 * x[:, 0]),
                            torch.cos(1.1 * x[:, 0]) * x[:, 1] ** 2], dim=-1)
    return torch.stack([torch.sin(x[:, 0] * x[:, 1] + 0.3), torch.cos(1.1 * x[:, 0] + x[:, 2]) * x[:, 1],
                        torch.exp(0.5 * x[:, 0]) * torch.sin(x[:, 1] + x[:, 2])], dim=-1)


def _derivatives(fn, x, kind):
    """grad / rot (scalar fn) or curl / div (vector fn) at x, by automatic differentiation."""
    x = x.detach().requires_grad_(True)
    y = fn(x)
    if y.dim() == 1:
        (g,) = torch.autograd.grad(y.sum(), x)
        return g if kind == "grad" else torch.stack([g[:, 1], -g[:, 0]], -1)
    J = torch.stack([torch.autograd.grad(y[:, i].sum(), x, retain_graph=True)[0] for i in range(y.shape[1])], 1)
    if kind == "div":
        return torch.diagonal(J, dim1=-2, dim2=-1).sum(-1)
    if x.shape[1] == 2:
        return J[:, 1, 0] - J[:, 0, 1]
    return torch.stack([J[:, 2, 1] - J[:, 1, 2], J[:, 0, 2] - J[:, 2, 0], J[:, 1, 0] - J[:, 0, 1]], -1)


def _l2(ev, coefficients=None, exact=None):
    """The L2 norm of the function of ``coefficients`` on the space of ``ev``, or of ``exact``."""
    if coefficients is not None:
        value = ev.value(coefficients)
    else:
        value = exact(ev.x.reshape(-1, ev.x.shape[-1]))
        value = value.reshape(tuple(ev.x.shape[:2]) + tuple(value.shape[1:]))
    squared = value ** 2 if value.dim() == 2 else (value ** 2).sum(-1)
    return float(torch.sqrt((squared * ev.JxW).sum()))


class _Projection(SpaceAssembler):
    fields = [SpaceField("p", "q")]

    def forward(self, p, q):
        return p * q

    def forward_vector(self, q, f):
        return f * q


def check_commuting(degrees, levels=(2, 4, 8)):
    rows = []
    for D in (3, 2):
        for k in degrees:
            previous = None
            for n in levels:
                mesh = structured_box((0,) * D, (1,) * D, cells=n)
                V, W, Q, U = spaces(mesh, k)
                order = 2 * k + 4
                evW, evQ, evU = W.evaluator(order), Q.evaluator(order), U.evaluator(order)
                out = {}
                # gradient: G I u - I grad u, relative to || grad u ||
                diff = discrete_gradient(V, W) @ V.interpolate(smooth_scalar) - W.interpolate(
                    lambda x: _derivatives(smooth_scalar, x, "grad"))
                out["grad"] = _l2(evW, diff) / _l2(evW, exact=lambda x: _derivatives(smooth_scalar, x, "grad"))
                if D == 3:
                    diff = discrete_curl(W, Q) @ W.interpolate(smooth_vector) - Q.interpolate(
                        lambda x: _derivatives(smooth_vector, x, "curl"))
                    out["curl"] = _l2(evQ, diff) / _l2(evQ, exact=lambda x: _derivatives(smooth_vector, x, "curl"))
                else:
                    diff = discrete_rot(V, Q) @ V.interpolate(smooth_scalar) - Q.interpolate(
                        lambda x: _derivatives(smooth_scalar, x, "rot"))
                    out["rot"] = _l2(evQ, diff) / _l2(evQ, exact=lambda x: _derivatives(smooth_scalar, x, "rot"))
                    diff = discrete_curl(W, U) @ W.interpolate(smooth_vector) - U.interpolate(
                        lambda x: _derivatives(smooth_vector, x, "curl"))
                    out["curl"] = _l2(evU, diff) / _l2(evU, exact=lambda x: _derivatives(smooth_vector, x, "curl"))
                div_exact = lambda x: _derivatives(smooth_vector, x, "div")       # noqa: E731
                DqI = discrete_divergence(Q, U) @ Q.interpolate(smooth_vector)
                out["div"] = _l2(evU, DqI - U.interpolate(div_exact)) / _l2(evU, exact=div_exact)
                # the divergence against the L2 projection of div u onto DG k - 1: zero up to quadrature
                asm = _Projection.from_spaces({"p": U}, quadrature_order=order)
                M = asm()
                x = asm.x.reshape(-1, D)
                b = asm.assemble_vector(quadrature_data={"f": div_exact(x).reshape(asm.x.shape[:2])})
                projection = torch.as_tensor(scipy.sparse.linalg.spsolve(csr(M).tocsc(), b.numpy()))
                out["div vs L2 projection"] = _l2(evU, DqI - projection) / _l2(evU, exact=div_exact)
                row = dict(D=D, k=k, n=n, **out)
                if previous is not None:
                    for key in out:
                        if out[key] > 0 and previous[key] > 0:
                            row[key + " rate"] = math.log(previous[key] / out[key]) / math.log(n / previous["n"])
                rows.append(row)
                print(f"  {D}-D k={k} n={n:2d}: " + ", ".join(
                    f"{key} {out[key]:.2e}" + (f" ({row[key + ' rate']:.2f})" if key + " rate" in row else "")
                    for key in out), flush=True)
                previous = row
    return rows


# --------------------------------------------------------------------------------------
# weak operators
# --------------------------------------------------------------------------------------
class _Two(SpaceAssembler):
    fields = [SpaceField("a", "b"), SpaceField("c", "d")]


def _block(form, space_a, space_c, order):
    asm = type("Weak", (_Two,), {"forward": form}).from_spaces({"a": space_a, "c": space_c}, quadrature_order=order)
    K, o = csr(asm()), asm.layout.offsets
    return K[o["c"]:o["c"] + space_c.n_dofs, o["a"]:o["a"] + space_a.n_dofs]


def _mass(space, order):
    def form(self, a, b):
        return (a * b).sum()
    return csr(type("Mass", (SpaceAssembler,), {"fields": [SpaceField("a", "b")], "forward": form})
               .from_spaces({"a": space}, quadrature_order=order)())


def check_weak(degrees, h3=0.4, h2=0.2):
    def grad_form(self, grada, d):
        return (grada * d).sum()

    def curl_form(self, curla, d):
        return (curla * d).sum()

    def scalar_curl_form(self, curla, d):
        return curla * d

    def rot_form(self, grada, d):
        return grada[1] * d[0] - grada[0] * d[1]

    def div_form(self, diva, d):
        return diva * d

    rows = []
    for D, h in ((3, h3), (2, h2)):
        mesh = unit_mesh(D, h)
        for k in degrees:
            V, W, Q, U = spaces(mesh, k)
            order = 2 * k
            M_W, M_Q, M_U = _mass(W, order), _mass(Q, order), _mass(U, order)
            cases = {"grad": (_block(grad_form, V, W, order), M_W @ csr(discrete_gradient(V, W))),
                     "div": (_block(div_form, Q, U, order), M_U @ csr(discrete_divergence(Q, U)))}
            if D == 3:
                cases["curl"] = (_block(curl_form, W, Q, order), M_Q @ csr(discrete_curl(W, Q)))
            else:
                cases["curl"] = (_block(scalar_curl_form, W, U, order), M_U @ csr(discrete_curl(W, U)))
                cases["rot"] = (_block(rot_form, V, Q, order), M_Q @ csr(discrete_rot(V, Q)))
            out = {key: float(abs(B - P).max() / abs(B).max()) for key, (B, P) in cases.items()}
            rows.append(dict(D=D, k=k, cells=mesh.entities.n_cell, **out))
            print(f"  {D}-D k={k} ({mesh.entities.n_cell} cells): " + ", ".join(
                f"{key} {value:.1e}" for key, value in out.items()))
    return rows


CHECKS = {"complex": check_complex, "exact": check_exact, "betti": check_betti, "commuting": check_commuting,
          "weak": check_weak}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checks", nargs="+", default=list(CHECKS), choices=list(CHECKS))
    parser.add_argument("--degrees", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--json", default=None, help="write the results to this file")
    args = parser.parse_args(argv)
    results = {}
    for name in args.checks:
        print(f"{name}:")
        start = time.perf_counter()
        results[name] = CHECKS[name](args.degrees)
        print(f"  [{time.perf_counter() - start:.1f} s]")
    if args.json:
        with open(args.json, "w") as handle:
            json.dump(dict(torch=torch.__version__, degrees=args.degrees, results=results), handle, indent=2)
    return results


if __name__ == "__main__":
    main()
