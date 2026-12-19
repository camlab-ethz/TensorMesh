"""MeshGen CSG regression tests (CPU, gmsh required)."""
import os
import signal
import tempfile
from pathlib import Path

import gmsh
import pytest
import torch

from tensormesh import Mesh, MeshGen


class _Deadline:
    """Fail the test if the block runs longer than ``seconds``.

    The issue-40 regression is a *hang* inside ``gmsh.model.mesh.generate``,
    so a plain assertion could never fire; SIGALRM turns the hang into a
    test failure instead of stalling the whole CI job.
    """

    def __init__(self, seconds: int):
        self.seconds = seconds

    def __enter__(self):
        signal.signal(signal.SIGALRM, self._raise)
        signal.alarm(self.seconds)

    def __exit__(self, *exc):
        signal.alarm(0)

    @staticmethod
    def _raise(signum, frame):
        raise TimeoutError("mesh generation exceeded the deadline (hang regression)")


def test_remove_sphere_terminates_and_meshes():
    """Issue #40: cube minus a small sphere used to hang in generate().

    Root cause: ``Mesh.MeshSizeFromCurvature`` was set to 1 (it is a
    target element count per 2*pi of curvature, not a boolean), which on
    a sphere smaller than the requested size field — combined with
    ``MeshSizeExtendFromBoundary=0`` — never converged.
    """
    gen = MeshGen(dimension=3, chara_length=1.0 / 10)
    gen.add_cube(0.0, 0.0, 0.0, 1.0, 2.0, 1.0)
    gen.remove_sphere(0.1, 0.2, 0.3, 0.05)

    with _Deadline(120):
        mesh = gen.gen().double()

    points = mesh.points
    n_points = points.shape[0]
    assert n_points > 500, f"suspiciously coarse mesh: {n_points} points"

    # The spherical cavity must actually be cut out: no mesh point may
    # lie strictly inside the removed sphere.
    center = torch.tensor([0.1, 0.2, 0.3], dtype=points.dtype)
    dist = torch.linalg.norm(points - center, dim=1)
    assert (dist > 0.05 - 1e-9).all(), "points found inside the removed sphere"

    # Points must exist ON the cavity surface (the hole is meshed, not lost).
    assert (dist < 0.05 + 1e-3).any(), "no mesh points on the sphere surface"


def test_remove_cube_still_fast_and_bounded():
    """The companion path from the same report stays healthy."""
    gen = MeshGen(dimension=3, chara_length=1.0 / 10)
    gen.add_cube(0.0, 0.0, 0.0, 1.0, 2.0, 1.0)
    gen.remove_cube(0.1, 0.2, 0.3, 0.05, 0.05, 0.05)

    with _Deadline(120):
        mesh = gen.gen().double()

    assert mesh.points.shape[0] > 500


# ------------------------------------------------------------------ #
# each build writes a .msh file of its own and removes it, also on failure
# ------------------------------------------------------------------ #
@pytest.fixture
def workdir(tmp_path, monkeypatch):
    """An empty working directory that also holds the system temporary
    directory, so that every ``.msh`` file a build leaves behind is found."""
    monkeypatch.chdir(tmp_path)
    system_tmp = tmp_path / "system-tmp"
    system_tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(system_tmp))
    return tmp_path


def _msh_files(root):
    return sorted(str(path.relative_to(root)) for path in root.rglob("*.msh"))


def _rectangle(width, height, **kwargs):
    gen = MeshGen(element_type="triangle", chara_length=0.25, **kwargs)
    gen.add_rectangle(0.0, 0.0, width, height)
    return gen.gen()


@pytest.fixture
def written(monkeypatch):
    """The paths ``gmsh.write`` is called with, in order; it still writes them."""
    real_write = gmsh.write
    paths = []

    def write(path):
        real_write(path)
        paths.append(Path(path).absolute())

    monkeypatch.setattr(gmsh, "write", write)
    return paths


def _assert_spans(mesh, width, height):
    xy = mesh.points[:, :2]
    torch.testing.assert_close(xy.amin(0), torch.zeros(2, dtype=xy.dtype))
    torch.testing.assert_close(xy.amax(0), torch.tensor([width, height], dtype=xy.dtype))


def test_nested_builds_keep_their_own_files(workdir, monkeypatch):
    """A build that runs while another build's file is on disk neither
    overwrites nor deletes that file, and both read their own mesh.

    The second build runs inside the first one's ``gmsh.write``, after the
    real write. With the shared ``./tmp.msh`` it overwrote and then deleted
    the first build's file, which the first build then failed to read.
    """
    real_write = gmsh.write
    written = []    # the files gmsh wrote, in order
    seen = {}

    def write(path):
        real_write(path)
        written.append(os.path.abspath(path))
        if len(written) > 1:
            return
        data = Path(path).read_bytes()
        # gmsh is process-global: close the first build's session (its mesh
        # is written, its next gmsh call is finalize()), run the second
        # build in a session of its own, then open one for that finalize().
        gmsh.finalize()
        seen["inner"] = _rectangle(2.0, 0.5)
        gmsh.initialize()
        seen["first file intact"] = os.path.exists(path) and Path(path).read_bytes() == data

    monkeypatch.setattr(gmsh, "write", write)
    outer = _rectangle(1.0, 1.0)

    assert len(written) == 2 and written[0] != written[1]
    assert seen["first file intact"]
    _assert_spans(outer, 1.0, 1.0)
    _assert_spans(seen["inner"], 2.0, 0.5)
    assert _msh_files(workdir) == []


def test_default_file_is_a_new_file_in_the_temporary_directory(workdir, written):
    """Without ``cache_path``, the build writes to a new file in
    :func:`tempfile.gettempdir`, not in the working directory, and removes it."""
    _assert_spans(_rectangle(1.0, 1.0), 1.0, 1.0)

    (path,) = written
    assert path.parent == Path(tempfile.gettempdir()) and path.suffix == ".msh"
    assert not path.exists()
    assert _msh_files(workdir) == []


def test_given_cache_path_is_written_read_and_removed(workdir, written):
    """A given ``cache_path`` is the file the build writes and reads back,
    and it is removed after a successful read, as before."""
    cache_path = workdir / "mesh.msh"
    _assert_spans(_rectangle(1.0, 1.0, cache_path=str(cache_path)), 1.0, 1.0)

    assert written == [cache_path]
    assert _msh_files(workdir) == []


def test_given_cache_path_error_is_not_masked(workdir):
    """When gmsh cannot write a given ``cache_path`` (here an existing
    directory), its error reaches the caller instead of one from removing
    the path, the path is left in place, and the gmsh session is ended."""
    directory = workdir / "mesh.msh"
    directory.mkdir()
    with pytest.raises(Exception) as raised:
        _rectangle(1.0, 1.0, cache_path=str(directory))
    # gmsh raises a plain Exception; removing the directory would raise
    # IsADirectoryError, an OSError
    assert not isinstance(raised.value, OSError), repr(raised.value)
    assert directory.is_dir()
    assert not gmsh.isInitialized()


@pytest.mark.parametrize("stage", ["generate", "write", "read"])
def test_failed_build_cleans_up(stage, workdir, monkeypatch):
    """A build that raises, while meshing, in ``gmsh.write`` or while reading
    the file back, ends its gmsh session (whose options would otherwise apply
    to every later mesh in the process) and removes its file."""
    real_write = gmsh.write
    written = []

    def fail(*args, **kwargs):
        raise RuntimeError("injected failure")

    def write(path):
        real_write(path)
        written.append(os.path.abspath(path))
        if stage == "write":
            fail()

    monkeypatch.setattr(gmsh, "write", write)
    if stage == "generate":
        monkeypatch.setattr(gmsh.model.mesh, "generate", fail)
    if stage == "read":
        monkeypatch.setattr(Mesh, "from_file", fail)
    with pytest.raises(RuntimeError, match="injected failure"):
        _rectangle(1.0, 1.0)

    assert not gmsh.isInitialized()
    assert len(written) == (0 if stage == "generate" else 1)
    assert not any(os.path.exists(path) for path in written)
    assert _msh_files(workdir) == []


def test_mesh_file_is_msh_4_1(workdir, monkeypatch):
    """``MeshGen`` writes MSH revision 4.1, which meshio reads. gmsh 5 writes
    revision 4.2 by default, and meshio 5.3.5 fails on such a file."""
    real_write = gmsh.write
    headers = []

    def write(path):
        real_write(path)
        with open(path, "rb") as f:   # the build removes the file afterwards
            headers.append((f.readline().strip(), f.readline().split()[0]))

    monkeypatch.setattr(gmsh, "write", write)
    _assert_spans(_rectangle(1.0, 1.0), 1.0, 1.0)

    assert headers == [(b"$MeshFormat", b"4.1")]
