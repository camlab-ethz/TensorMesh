"""``SpaceLayout``, forms that leave a field out, meshes without cells, and the probe of
bilinearity (tests 20 and 26 of section 5 of the assembler design, draft 3; sections 2.3 and 2.4).

Expected layouts are built from section 2.4 alone (fields one after the other in the order of
``fields``, node-major components, ``V.boundary_dofs`` lifted); the probe cases from the rule of 2.3
(additivity with a = 0.7, b = -1.3 at three cells, per executed pair, relative tolerance, an exact zero
residual passes). Skipped while ``from tensormesh.space import SpaceAssembler`` raises ImportError.
"""
import pytest
import torch

from . import _reference as R
from ._reference import DT, close

pytestmark = R.needs_assembler
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
TIGHT = dict(rtol=1e-12, atol=1e-12)


def FS(mesh, family, degree):
    return R.api("FunctionSpace")(mesh, family=family, degree=degree)


def three(name):
    """fields [E (N1curl), u (Lagrange 2, components D), p (DG 0)], given to from_spaces in another order."""
    D = R.facts(name)[0]
    spaces = {"p": R.space(name, "DG", 0), "E": R.space(name, "N1curl", 1), "u": R.space(name, "Lagrange", 2)}
    fields = [R.sfield("E", "F"), R.sfield("u", "v", components=D), R.sfield("p", "q")]
    comps = {"E": 1, "u": D, "p": 1}
    sizes = {k: spaces[k].n_dofs * comps[k] for k in spaces}
    return fields, spaces, comps, sizes


def leave_p_out(self, E, F, u, v):
    return (E * F).sum() + (u * v).sum() + (E[:u.shape[0]] * v).sum()


def layouts(name):
    fields, spaces, comps, sizes = three(name)
    asm = R.form_class(fields, forward=leave_p_out).from_spaces(spaces)
    standalone = R.feature("SpaceLayout")(fields, spaces)
    return asm, [asm.layout, standalone], spaces, comps, sizes


# ======================================================================================
# test 20: SpaceLayout
# ======================================================================================
# catches (test 20, 2.4): names, offsets, sizes and spaces of a layout not in the order of fields (but
# of the spaces mapping), n_field_dofs without components, a standalone SpaceLayout(fields, spaces)
# that differs from the assembler's; unknown field names not KeyError
@pytest.mark.parametrize("name", ["tri", "tet10c"])
def test_layout_basics(name):
    asm, lays, spaces, comps, sizes = layouts(name)
    order = ["E", "u", "p"]
    for lay in lays:
        assert lay.names == order
        assert lay.n_dofs == sum(sizes.values())
        assert lay.offsets == R.field_offsets(order, sizes)
        for k in order:
            assert lay.space(k) is spaces[k]
            assert lay.n_field_dofs(k) == sizes[k]
        for call in (lambda: lay.space("q"), lambda: lay.n_field_dofs("nope"), lambda: lay.dof_mask("F"),
                     lambda: lay.boundary_mask("v"), lambda: lay.dof_index("nope", 0)):
            with pytest.raises(KeyError):
                call()
    assert not hasattr(lays[1], "n_nodes") and not hasattr(asm.layout, "n_nodes")


# catches (test 20, 2.4): dof_mask / boundary_mask that do not lift onto the field's block, ignore the
# component, number components component-major, are not boolean [N], accept a mask that is not boolean
# (TypeError), a component out of range (IndexError), or accept selector / mask / component
# positionally (keyword-only: boundary_mask("u", 0) must not be read as a selector); every selector
# form of V.boundary_dofs (None, side-set name, boolean facet mask, facet ids)
@pytest.mark.parametrize("name", ["tri", "tet10c"])
def test_dof_mask_and_boundary_mask(name):
    asm, lays, spaces, comps, sizes = layouts(name)
    mesh = R.fixture(name)
    ent = mesh.entities
    off = R.field_offsets(["E", "u", "p"], sizes)
    N = sum(sizes.values())
    gen = torch.Generator().manual_seed(201)
    picked = torch.randperm(ent.n_facet, generator=gen)[:max(3, ent.n_facet // 4)]
    facet_mask = torch.zeros(ent.n_facet, dtype=torch.bool)
    facet_mask[picked] = True
    selectors = [None, "boundary_part", "interface", facet_mask, picked]
    for lay in lays:
        for k in ("E", "u", "p"):
            V, c = spaces[k], comps[k]
            n = V.n_dofs
            sel = torch.rand(n, generator=gen) < 0.4
            for component in [None] + list(range(c)):
                expected = torch.zeros(N, dtype=torch.bool)
                block = torch.zeros(n, c, dtype=torch.bool)
                block[:, slice(None) if component is None else component] = sel[:, None] if component is None \
                    else sel
                expected[off[k]:off[k] + n * c] = block.reshape(-1)
                got = lay.dof_mask(k, mask=sel, component=component)
                assert got.dtype == torch.bool and tuple(got.shape) == (N,)
                assert torch.equal(got.cpu(), expected), (k, component)
                for selector in selectors:
                    bd = V.boundary_dofs() if selector is None else V.boundary_dofs(selector)
                    block = torch.zeros(n, c, dtype=torch.bool)
                    block[:, slice(None) if component is None else component] = bd[:, None] if component is None \
                        else bd
                    expected = torch.zeros(N, dtype=torch.bool)
                    expected[off[k]:off[k] + n * c] = block.reshape(-1)
                    got = lay.boundary_mask(k, selector=selector, component=component)
                    assert got.dtype == torch.bool and torch.equal(got.cpu(), expected), (k, component, type(selector))
            whole = torch.zeros(N, dtype=torch.bool)
            whole[off[k]:off[k] + n * c] = True
            assert torch.equal(lay.dof_mask(k).cpu(), whole)
            assert torch.equal(lay.boundary_mask(k).cpu(), lay.boundary_mask(k, selector=None).cpu())
            with pytest.raises(TypeError):
                lay.dof_mask(k, mask=sel.long())
            with pytest.raises(TypeError):
                lay.dof_mask(k, mask=sel.double())
            with pytest.raises(IndexError):
                lay.dof_mask(k, component=c)
            with pytest.raises(IndexError):
                lay.boundary_mask(k, component=c + 1)
            with pytest.raises(TypeError):
                lay.boundary_mask(k, None)
            with pytest.raises(TypeError):
                lay.dof_mask(k, sel)
        with pytest.raises(TypeError):
            lay.boundary_mask("u", 0)


# catches (test 20, 2.4): dof_index not node-major (offset + dof * c + component), an int argument not
# giving an int, a tensor argument not giving a tensor, negative or too large indices and components
# out of range wrapped around instead of IndexError
@pytest.mark.parametrize("name", ["tri", "tet10c"])
def test_dof_index(name):
    asm, lays, spaces, comps, sizes = layouts(name)
    off = R.field_offsets(["E", "u", "p"], sizes)
    for lay in lays:
        for k in ("E", "u", "p"):
            n, c = spaces[k].n_dofs, comps[k]
            for comp in range(c):
                got = lay.dof_index(k, n - 1, component=comp)
                assert isinstance(got, int) and not isinstance(got, bool)
                assert got == off[k] + (n - 1) * c + comp
                idx = torch.tensor([0, n // 2, n - 1, 0])
                t = lay.dof_index(k, idx, component=comp)
                assert isinstance(t, torch.Tensor) and t.dtype == torch.long
                assert torch.equal(t.cpu(), off[k] + idx * c + comp)
            assert lay.dof_index(k, 1) == off[k] + c
            for bad in (-1, n, n + 5):
                with pytest.raises(IndexError):
                    lay.dof_index(k, bad)
            with pytest.raises(IndexError):
                lay.dof_index(k, torch.tensor([0, -1]))
            with pytest.raises(IndexError):
                lay.dof_index(k, torch.tensor([n]))
            with pytest.raises(IndexError):
                lay.dof_index(k, 0, component=c)
            with pytest.raises(IndexError):
                lay.dof_index(k, 0, component=-1)


# catches (test 20, 2.4): split / cat not inverse to each other, split not returning views [n] / [n, c]
# (and [n, k] / [n, c, k] for x [N, k]) on the device of its argument, cat without missing fields as
# zero, scalars not broadcast, the dtype not promoted over the tensor entries with scalars as weak
# operands (mixed real and complex), constants without any tensor not in the layout's precision,
# flattened [n * c] values for a field with components accepted, mapping and keyword forms differing
@pytest.mark.parametrize("name", ["tri", "tet10c"])
def test_split_and_cat(name):
    asm, lays, spaces, comps, sizes = layouts(name)
    N = sum(sizes.values())
    off = R.field_offsets(["E", "u", "p"], sizes)
    gen = torch.Generator().manual_seed(202)
    for lay in lays:
        x = torch.randn(N, generator=gen, dtype=DT)
        parts = lay.split(x)
        assert set(parts) == {"E", "u", "p"}
        for k in parts:
            n, c = spaces[k].n_dofs, comps[k]
            assert tuple(parts[k].shape) == ((n,) if c == 1 else (n, c))
            close(parts[k].reshape(-1), x[off[k]:off[k] + n * c], **TIGHT)
        parts["u"][0, -1] = 123.0                              # views on the argument
        assert float(x[off["u"] + comps["u"] - 1]) == 123.0, "split must return views"
        close(lay.cat(parts), x, what="cat(split(x))", **TIGHT)
        close(lay.cat(**parts), x, what="cat by keywords", **TIGHT)
        X = torch.randn(N, 3, generator=gen, dtype=DT)
        partsX = lay.split(X)
        assert tuple(partsX["u"].shape) == (spaces["u"].n_dofs, comps["u"], 3)
        assert tuple(partsX["E"].shape) == (spaces["E"].n_dofs, 3)
        # missing fields are zero, scalars broadcast
        uvals = torch.randn(spaces["u"].n_dofs, comps["u"], generator=gen, dtype=DT)
        y = lay.cat({"u": uvals, "p": 2.0})
        assert y.dtype == DT and tuple(y.shape) == (N,)
        assert float(y[:off["u"]].abs().max()) == 0.0
        close(y[off["u"]:off["p"]], uvals.reshape(-1), **TIGHT)
        assert bool((y[off["p"]:] == 2.0).all())
        # dtype promotion: tensors decide, scalars are weak; complex entries promote
        f32 = lay.cat({"u": uvals.float(), "p": 1.5})
        assert f32.dtype == torch.float32
        assert lay.cat({"u": uvals.float(), "E": torch.zeros(spaces["E"].n_dofs, dtype=torch.complex128)}).dtype \
            == torch.complex128
        assert lay.cat({"u": uvals, "p": 1j}).dtype == torch.complex128
        assert lay.cat({"u": uvals.float(), "p": 1j}).dtype == torch.complex64
        mixed = lay.cat({"u": uvals, "E": 1j * torch.ones(spaces["E"].n_dofs, dtype=DT)})
        assert mixed.dtype == torch.complex128
        close(mixed[:off["u"]], 1j * torch.ones(off["u"], dtype=torch.complex128), **TIGHT)
        # no tensor: the layout's precision
        z = lay.cat({})
        assert z.dtype == DT and tuple(z.shape) == (N,) and float(z.abs().max()) == 0.0
        assert lay.cat({"p": 3.0}).dtype == DT
        assert lay.cat({"p": 1 + 2j}).dtype == torch.complex128
        assert lay.cat().dtype == DT
        with pytest.raises(ValueError):
            lay.cat({"u": uvals.reshape(-1)})                  # not flattened
        with pytest.raises(KeyError):
            lay.cat({"nope": 1.0})
        assert lay.cat({"p": 1.0}).device.type == "cpu"


# catches (test 20, 2.3): a form that leaves one field out storing rows / columns for it, an
# assemble_vector without that field's test argument not giving a zero segment, the matrix shape not
# [N, N] with N = layout.n_dofs
@pytest.mark.parametrize("name", ["tri", "tet10c"])
def test_a_form_that_leaves_one_field_out(name):
    asm, lays, spaces, comps, sizes = layouts(name)
    off = R.field_offsets(["E", "u", "p"], sizes)
    N = sum(sizes.values())
    K = asm()
    assert tuple(K.shape) == (N, N)
    assert int(K.row_indices.max()) < off["p"] and int(K.col_indices.max()) < off["p"], "p left out: not stored"
    b = asm.assemble_vector(func=lambda F, v: F.sum() + v.sum())
    assert tuple(b.shape) == (N,) and float(b[off["p"]:].abs().max()) == 0.0
    assert float(b[:off["p"]].abs().max()) > 0.0


# ======================================================================================
# zero-cell meshes
# ======================================================================================
# catches (2.3, 2.2): a mesh without cells that raises (empty reshapes, a probe at missing cells) or
# gives the wrong shapes: an empty [N, N] matrix (N = n_points for mesh-order Lagrange, 0 for N1curl),
# a zero vector [N]; the result dtype the promotion of asm.dtype with the data the integrand uses
# (complex for complex data it uses, real for complex data it does not use, complex with
# complex_basis); asm.x [0, Q, D]
@pytest.mark.parametrize("D", [2, 3])
def test_meshes_without_cells(D):
    mesh = R.empty_mesh(D)
    P, V = FS(mesh, "Lagrange", 1), FS(mesh, "N1curl", 1)
    fields = [R.sfield("u", "v"), R.sfield("E", "F")]

    def fwd(self, u, v, gradu, gradv, E, F, k2):
        return (gradu @ gradv) - k2 * u * v + (E * F).sum()
    asm = R.form_class(fields, forward=fwd, forward_vector=lambda self, v, F, s: s * v + F.sum()).from_spaces(
        {"u": P, "E": V})
    N = mesh.n_points
    assert asm.layout.n_dofs == N and P.n_dofs == N and V.n_dofs == 0
    assert tuple(asm.x.shape) == (0, asm.n_quadrature, D) and tuple(asm.JxW.shape) == (0, asm.n_quadrature)
    for bs in (-1, 2):
        K = asm(scalar_data={"k2": 1.0}, batch_size=bs)
        assert tuple(K.shape) == (N, N) and K.values.numel() == 0 and K.values.dtype == DT
        b = asm.assemble_vector(scalar_data={"s": 1.0}, batch_size=bs)
        assert tuple(b.shape) == (N,) and b.dtype == DT and float(b.abs().max()) == 0.0
    Kc = asm(scalar_data={"k2": 1.0 + 1j})
    assert Kc.values.dtype == torch.complex128 and Kc.values.numel() == 0
    assert asm.assemble_vector(scalar_data={"s": 2j}).dtype == torch.complex128
    unused = asm(func=lambda u, v: u * v, scalar_data={"k2": 1j})
    assert unused.values.dtype == DT, "complex data the integrand does not use"
    cb = R.form_class(fields, forward=fwd, complex_basis=True).from_spaces({"u": P, "E": V})
    assert cb(scalar_data={"k2": 1.0}).values.dtype == torch.complex128
    assert tuple(asm.layout.cat({"u": 1.0}).shape) == (N,)


# ======================================================================================
# tests 20 and 26: the probe of bilinearity
# ======================================================================================
def lagrange_two_fields(name):
    P1, P2 = R.space(name, "Lagrange", 1), R.space(name, "Lagrange", 2)
    return R.form_class([R.sfield("u", "v"), R.sfield("p", "q")],
                        forward=lambda self, u, v: u * v).from_spaces({"u": P1, "p": P2})


def n1_one_field(name):
    return R.form_class([R.sfield("E", "F")], forward=lambda self, E, F: (E * F).sum()).from_spaces(
        {"E": R.space(name, "N1curl", 1)})


# catches (test 26, 2.3): a probe that rejects forms which vanish at the probed points (k2 = 0, data
# zero on the first cell: the residual is exactly zero and so is the scale), or valid forms scaled by
# 1e-11 (an absolute tolerance), or valid forms with cancellation in single precision (rtol 1e-3 there)
@pytest.mark.parametrize("name", ["tri", "tet"])
def test_the_probe_accepts_valid_forms(name):
    mesh = R.fixture(name)
    E = mesh.entities.n_cell
    asm = lagrange_two_fields(name)
    Q = asm.n_quadrature
    M = R.dense(asm())
    assert float(R.dense(asm(func=lambda u, v, k2: k2 * u * v, scalar_data={"k2": 0.0})).abs().max()) == 0.0
    eps = torch.rand(E, generator=torch.Generator().manual_seed(261), dtype=DT) + 0.5
    eps[0] = 0.0
    asm(func=lambda u, v, eps: eps * u * v, element_data={"eps": eps})
    J = torch.rand(E, Q, generator=torch.Generator().manual_seed(262), dtype=DT)
    J[0] = 0.0
    asm.assemble_vector(func=lambda v, J: J * v, quadrature_data={"J": J})
    J2 = J.clone()
    J2[E // 2] = 0.0
    J2[E - 1] = 0.0
    asm.assemble_vector(func=lambda q, J: J * q, quadrature_data={"J": J2})
    small = R.dense(asm(func=lambda u, v, gradu, gradv: 1e-11 * (u * v + gradu @ gradv)))
    assert float(small.abs().max()) > 0
    asm.assemble_vector(func=lambda v, gradv: 1e-11 * (v + gradv[0]))
    asm(func=lambda u, v, p, q: 1e-11 * u * v + 1e8 * p * q)
    close(R.dense(asm(func=lambda u, v: 1000.0 * u * v - 999.0 * u * v)), M, rtol=1e-10, atol=1e-12)
    asm.float()
    asm(func=lambda u, v: 1000.0 * u * v - 999.0 * u * v)           # cancellation in float32: rtol 1e-3
    asm.assemble_vector(func=lambda v: 1000.0 * v - 999.0 * v)
    asm.double()


def huge_and_tiny(gradu, gradv, p, q):
    # a valid pair of size 1e8 next to a non-bilinear pair of size 1e-10: rejected only by a tolerance
    # relative to each pair's own terms (not by a global scale, nor by an absolute tolerance)
    return 1e8 * (gradu @ gradv) + 1e-10 * p * p * q


# catches (test 26, 20, 2.3): a probe that accepts non-bilinear forms -- the zero-argument check of the
# mixed assembler alone (abs(u) v, u u v, u v v pass it), homogeneity f(2 t) = 2 f(t) alone (abs, relu
# and norms pass it), only the trial side checked (u v v), positive coefficients only, a scale taken
# over all pairs (a huge valid block hides a tiny non-bilinear one), no check of the 0-d return, no
# probe of forward_vector (v ** 2); integrands without a trial or a test argument; ValueError.
# With the draws of amendment 2 (t2 = -sign(t1) |r|, so a t1 + b t2 has the sign of t1) the scalar
# abs(u) v and relu(u) v are rejected deterministically, hence on every mesh (with independent draws a
# point accepted them with probability 0.157); the linear-form scalars abs(v), relu(v) need the same
# draw rule for the test values (my reading of "Draws"), checked on one mesh
@pytest.mark.parametrize("name", ["tri", "tet"])
def test_the_probe_rejects_non_bilinear_forms(name):
    asm = lagrange_two_fields(name)
    n1 = n1_one_field(name)
    rejected = [(asm, lambda u, v: u * u * v), (asm, lambda u, v: u * v * v),
                (asm, lambda u, v: u * v + v), (asm, lambda u, v: u + v), (asm, huge_and_tiny),
                (asm, lambda u, v: abs(u) * v), (asm, lambda u, v: torch.relu(u) * v),
                (asm, lambda gradu, v: abs(gradu[0]) * v), (asm, lambda u, gradv: torch.relu(u) * gradv[-1]),
                (n1, lambda E, F: (torch.relu(E) * F).sum()), (n1, lambda E, F: torch.linalg.norm(E) * torch.linalg.norm(F)),
                (n1, lambda E, F: (abs(E) * F).sum()), (n1, lambda E, F: (E * F).sum() + F.sum()),
                (asm, lambda u, k: k * u), (asm, lambda v, k: k * v), (asm, lambda u, v: torch.stack([u * v, u * v])),
                (n1, lambda E, F: E * F)]
    for target, func in rejected:
        with pytest.raises(ValueError):
            target(func=func, scalar_data={"k": 1.0} if "k" in func.__code__.co_varnames else None)
    rejected_vector = [(asm, lambda v: v * v), (asm, lambda v: v ** 2), (asm, lambda v: v + 0.5),
                       (n1, lambda F: torch.relu(F).sum()), (n1, lambda F: torch.linalg.norm(F)),
                       (n1, lambda F: abs(F).sum()),
                       (asm, lambda v, q: 1e8 * v + 1e-10 * q * q), (asm, lambda u, v: u * v), (asm, lambda k: k),
                       (asm, lambda v: torch.stack([v, v])), (n1, lambda E, F: F.sum())]
    if name == "tri":
        rejected_vector += [(asm, lambda v: abs(v)), (asm, lambda v: torch.relu(v))]
    for target, func in rejected_vector:
        with pytest.raises(ValueError):
            target.assemble_vector(func=func, scalar_data={"k": 1.0} if "k" in func.__code__.co_varnames else None)


# catches (2.3): a probe that draws from the global random generator (the state must be untouched),
# on the CPU
@pytest.mark.parametrize("name", ["tri", "tet10c"])
def test_the_probe_leaves_the_global_random_state(name):
    asm = lagrange_two_fields(name)
    n1 = n1_one_field(name)
    torch.manual_seed(1234)
    state = torch.get_rng_state()
    asm(func=lambda u, v, p, q: u * v + p * q)
    asm.assemble_vector(func=lambda v, q: v + q)
    n1()
    n1.assemble_vector(func=lambda F: F.sum())
    assert torch.equal(state, torch.get_rng_state()), "the probe changed the global random state"
