"""Helpers shared by the ``gen_*`` mesh generators to build their cache files.

The generators cache each mesh under a path derived from their arguments
(``.gmsh_cache/<name>_<args>.msh`` by default) and read that file whenever
it exists. Several processes can generate the same mesh at the same time,
for instance parallel test workers started in one directory, so the cache
file must never be visible half-written: it is written under a temporary
name next to it and then renamed onto the cache path in one step.
"""
import contextlib
import os
import shutil
import tempfile


@contextlib.contextmanager
def gmsh_session():
    """Open a gmsh session and close it on exit, also after an error.

    gmsh keeps one process-wide session, and ``gmsh.initialize()`` does not
    reset a session that is still open. A session left open after an error
    would therefore keep its options (mesh sizes, element order, ...) for
    every later mesh built in the process.

    Yields
    ------
    module
        The ``gmsh`` module, with an open session.
    """
    import gmsh

    gmsh.initialize()
    try:
        yield gmsh
    finally:
        gmsh.finalize()


def atomic_write(path, write):
    """Create the file ``path`` with ``write`` without exposing a partial file.

    ``write(tmp_path)`` writes the file into a new temporary directory next
    to ``path``, under the base name of ``path`` (gmsh chooses the format
    from the extension), and :func:`os.replace` then moves it onto ``path``,
    which is atomic within one file system. A reader that finds ``path``
    therefore reads a complete file, and on POSIX systems several processes
    that write the same file each replace it with a complete copy of their
    own. The temporary directory is removed afterwards, together with the
    partly written file if ``write`` raises.

    Parameters
    ----------
    path : str
        The file to create or replace. Its directory is created if it does
        not exist.
    write : callable
        Called as ``write(tmp_path)``. It must write the complete file to
        ``tmp_path``, as :func:`gmsh.write` does.

    Notes
    -----
    gmsh creates the temporary file itself, so the cache file gets the
    permissions of any new file (``tempfile.mkstemp`` would create it
    readable by its owner only).
    """
    directory = os.path.dirname(path) or os.curdir
    os.makedirs(directory, exist_ok=True)
    tmp_dir = tempfile.mkdtemp(dir=directory)
    try:
        tmp_path = os.path.join(tmp_dir, os.path.basename(path))
        write(tmp_path)
        # On Windows this raises PermissionError while another process has
        # ``path`` open (Python opens files without FILE_SHARE_DELETE), e.g. a
        # process still reading the copy that another one wrote first. Not
        # handled: CI runs on Linux only.
        os.replace(tmp_path, path)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
