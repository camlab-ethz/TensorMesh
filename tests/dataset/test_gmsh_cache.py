"""The ``gen_*`` generators write their cache file atomically (CPU, gmsh required).

The generators cache each mesh as ``.gmsh_cache/<name>_<args>.msh`` under
the working directory and read that file whenever it exists. gmsh used to
write it in place, so a process that found the file while another one was
still writing it read a partial mesh, and a write that failed halfway left
a truncated file that every later call read. Each test runs in an empty
temporary working directory, hence with an empty cache.
"""
import multiprocessing
import os
from pathlib import Path

import gmsh
import pytest
import torch

from tensormesh import Mesh


# Every generator, coarse, with the name of its default cache file: the
# cache key and location must not change.
GENERATORS = [
    pytest.param(lambda: Mesh.gen_rectangle(chara_length=0.5, element_type="tri"),
                 "rectangle_0.0_1.0_0.0_1.0_0.5_1_tri.msh", id="rectangle"),
    pytest.param(lambda: Mesh.gen_hollow_rectangle(chara_length=0.25, element_type="tri"),
                 "hollow_rectangle_0.0_1.0_0.0_1.0_0.25_0.75_0.25_0.75_0.25_1_tri.msh",
                 id="hollow_rectangle"),
    pytest.param(lambda: Mesh.gen_circle(chara_length=0.5),
                 "circle_0.0_0.0_1.0_0.5_1_tri.msh", id="circle"),
    pytest.param(lambda: Mesh.gen_hollow_circle(chara_length=0.5, element_type="tri"),
                 "hollow_circle_0.0_0.0_1.0_2.0_0.5_1_tri.msh", id="hollow_circle"),
    pytest.param(lambda: Mesh.gen_L(chara_length=0.25, element_type="tri"),
                 "L_0.0_1.0_0.0_1.0_0.5_0.5_0.25_1_tri.msh", id="L"),
    pytest.param(lambda: Mesh.gen_cube(chara_length=0.5),
                 "cube_0.0_1.0_0.0_1.0_0.0_1.0_0.5_1.msh", id="cube"),
    pytest.param(lambda: Mesh.gen_hollow_cube(chara_length=0.25),
                 "hollow_cube_0.0_1.0_0.0_1.0_0.0_1.0_0.25_0.75_0.25_0.75_0.25_0.75_0.25_1.msh",
                 id="hollow_cube"),
    pytest.param(lambda: Mesh.gen_sphere(chara_length=0.5),
                 "sphere_0.0_0.0_0.0_1.0_0.5_1.msh", id="sphere"),
    pytest.param(lambda: Mesh.gen_hollow_sphere(chara_length=0.5),
                 "hollow_sphere_0.0_0.0_0.0_1.0_2.0_0.5_1.msh", id="hollow_sphere"),
]


class _WriteInTwoHalves:
    """Stand-in for ``gmsh.write`` that writes the file in two halves.

    The real ``gmsh.write`` writes the mesh to a side file. Its first half
    goes to the requested path, the cache file is looked up as a concurrent
    reader would, the second half follows, and the cache file is looked up
    again.
    """

    def __init__(self, cache_file, side_dir):
        self.real_write = gmsh.write
        self.cache_file = cache_file
        self.side_dir = side_dir
        self.paths = []         # the paths gmsh was asked to write
        self.cache_found = []   # did the cache file exist mid-write, after the write?
        self.data = b""

    def __call__(self, path):
        side = self.side_dir / ("mesh" + Path(path).suffix)
        self.real_write(str(side))
        self.data = side.read_bytes()
        half = len(self.data) // 2
        with open(path, "wb") as f:
            f.write(self.data[:half])
            f.flush()
            self.cache_found.append(self.cache_file.exists())
            f.write(self.data[half:])
        self.cache_found.append(self.cache_file.exists())
        self.paths.append(Path(path).resolve())


@pytest.mark.parametrize("generate, cache_name", GENERATORS)
def test_cache_file_appears_only_when_complete(generate, cache_name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cache_dir = tmp_path.resolve() / ".gmsh_cache"
    cache_file = cache_dir / cache_name
    side_dir = tmp_path / "side"
    side_dir.mkdir()
    write = _WriteInTwoHalves(cache_file, side_dir)
    monkeypatch.setattr(gmsh, "write", write)

    mesh = generate()

    # A reader that looked for the cache file during the write found nothing,
    assert write.cache_found == [False, False], "the cache file existed before it was complete"
    # because gmsh wrote another file, in the cache directory so that
    # renaming it onto the cache file is atomic,
    (path,) = write.paths
    assert path != cache_file and path.is_relative_to(cache_dir)
    # which became the complete cache file, and nothing else is left behind.
    assert cache_file.read_bytes() == write.data
    assert os.listdir(cache_dir) == [cache_name]
    assert mesh.n_points > 0


@pytest.mark.parametrize("generate, cache_name", GENERATORS)
def test_failed_write_leaves_no_cache_file(generate, cache_name, tmp_path, monkeypatch):
    """A write that fails halfway (a full disk, say) leaves nothing in the
    cache, so the next call meshes again instead of reading a truncated file,
    and the generator still ends its gmsh session: gmsh options are
    process-wide, so an open session would pass them on to later meshes."""
    monkeypatch.chdir(tmp_path)
    real_write = gmsh.write

    def write_half_then_fail(path):
        real_write(path)
        os.truncate(path, os.path.getsize(path) // 2)
        raise OSError("injected write failure")

    monkeypatch.setattr(gmsh, "write", write_half_then_fail)
    with pytest.raises(OSError, match="injected write failure"):
        generate()
    assert not gmsh.isInitialized()
    assert os.listdir(".gmsh_cache") == []

    monkeypatch.setattr(gmsh, "write", real_write)
    assert generate().n_points > 0
    assert os.listdir(".gmsh_cache") == [cache_name]


# ------------------------------------------------------------------ #
# integration: two processes, one cache directory
# ------------------------------------------------------------------ #
SHARED_MESH = dict(chara_length=0.05, element_type="tri")
SHARED_CACHE_FILE = ".gmsh_cache/rectangle_0.0_1.0_0.0_1.0_0.05_1_tri.msh"


def _generate_after_barrier(workdir, barrier, results):
    """Spawned worker: move to the shared directory, wait for the other
    worker, then generate the mesh."""
    try:
        os.chdir(workdir)
        barrier.wait()
        mesh = Mesh.gen_rectangle(**SHARED_MESH)
        results.put((mesh.points.numpy(), mesh.cells["triangle"].numpy()))
    except BaseException as exc:
        results.put(repr(exc))
        raise


def test_two_processes_generate_the_same_mesh(tmp_path):
    """Two processes started together generate the same uncached mesh into
    one cache directory, and both read a valid mesh.

    A sanity check of the real scenario (parallel test workers in one
    directory) that, unlike the tests above, cannot fail deterministically
    on the old code. The workers start in this process's working directory,
    so that they import what it imports, and move to ``tmp_path`` themselves.
    """
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(2, timeout=240)
    results = ctx.Queue()
    workers = [ctx.Process(target=_generate_after_barrier,
                           args=(str(tmp_path), barrier, results))
               for _ in range(2)]
    for worker in workers:
        worker.start()
    try:
        outcomes = [results.get(timeout=240) for _ in workers]
    finally:
        for worker in workers:
            worker.join(timeout=60)
            if worker.is_alive():
                worker.terminate()
                worker.join()

    errors = [outcome for outcome in outcomes if isinstance(outcome, str)]
    assert not errors, errors
    assert [worker.exitcode for worker in workers] == [0, 0]
    cache_file = tmp_path / SHARED_CACHE_FILE
    assert os.listdir(cache_file.parent) == [cache_file.name]
    reference = Mesh.read(str(cache_file), reorder=True)
    for points, triangles in outcomes:
        assert torch.equal(torch.from_numpy(points), reference.points)
        assert torch.equal(torch.from_numpy(triangles), reference.cells["triangle"])


def _msh_version(path):
    """The format revision in the ``$MeshFormat`` section of a ``.msh`` file."""
    with open(path, "rb") as f:
        assert f.readline().strip() == b"$MeshFormat"
        return f.readline().split()[0].decode()


@pytest.mark.parametrize("generate, cache_name", GENERATORS)
def test_cache_file_is_msh_4_1(generate, cache_name, tmp_path, monkeypatch):
    """The cache file is in MSH revision 4.1, which meshio reads. gmsh 5
    writes revision 4.2 by default, and meshio 5.3.5 fails on such a file."""
    monkeypatch.chdir(tmp_path)

    mesh = generate()

    assert _msh_version(tmp_path / ".gmsh_cache" / cache_name) == "4.1"
    assert mesh.n_points > 0
