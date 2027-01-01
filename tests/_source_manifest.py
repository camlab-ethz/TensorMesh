"""Hash Python source through its public or private import path.

Run from the checkout to inspect, for example
    python tests/_source_manifest.py tensormesh.dg.law > before.csv
    python tests/_source_manifest.py tensormesh.dg.law before.csv > after.csv

The optional first manifest supplies the original names even if a forwarding
module hides them from dir(). Newly added methods still appear in the output.
"""

import sys

if __name__ == "__main__" and not __package__:
    # Import from the current checkout. The script directory has its own operator package.
    sys.path[0] = ""

import argparse
import hashlib
import inspect
import textwrap
from importlib import import_module
from pathlib import Path


def _digest(obj):
    source = textwrap.dedent(inspect.getsource(obj))
    return hashlib.sha256(source.encode()).hexdigest()


def manifest(module, names=()):
    """Yield each in-package function, class and method, including inherited methods."""
    package = module.__name__.split(".")[0]

    def in_package(obj):
        return (getattr(obj, "__module__", None) or "").split(".")[0] == package

    for name in sorted(set(dir(module)).union(names)):
        obj = getattr(module, name)
        if not (inspect.isfunction(obj) or inspect.isclass(obj)) or not in_package(obj):
            continue
        yield name, _digest(obj)
        if inspect.isclass(obj):
            for member in dir(obj):
                method = getattr(obj, member)
                path = f"{name}.{member}"
                if isinstance(method, property):
                    for attr in ("fget", "fset", "fdel"):
                        accessor = getattr(method, attr)
                        if accessor is not None and in_package(accessor):
                            yield f"{path}.{attr}", _digest(accessor)
                elif in_package(method) and (
                    inspect.isfunction(method) or inspect.ismethod(method)
                ):
                    # Dataclasses generate methods without Python source.
                    if inspect.unwrap(method).__code__.co_filename.startswith("<"):
                        continue
                    yield path, _digest(method)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("module")
    parser.add_argument("before", nargs="?", type=Path)
    args = parser.parse_args()
    names = set()
    if args.before:
        names = {row.split(",")[0].split(".")[0] for row in args.before.read_text().splitlines()}
    for name, digest in manifest(import_module(args.module), names):
        print(f"{name},{digest}")
