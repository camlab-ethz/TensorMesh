"""Compare source and constant values through their original import paths.

Run from the checkout to inspect, for example
    python tests/_source_manifest.py tensormesh.dg.law > before.csv
    python tests/_source_manifest.py tensormesh.dg.law before.csv > after.csv

The first line identifies the imported package. Compare the rows below it.
The optional first manifest supplies names hidden from dir() by a forwarding
module. Missing names get a row and a nonzero exit status. A value without
a stable representation gets an "unhashed" row with its type for manual review.
"""

import sys

if __name__ == "__main__" and not __package__:
    # Import from the current checkout. The script directory has its own operator package.
    sys.path[0] = ""

import argparse
import hashlib
import inspect
import os
import textwrap
from importlib import import_module
from pathlib import Path
from types import MappingProxyType


def _digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _source(obj):
    return _digest(textwrap.dedent(inspect.getsource(obj)))


def _value_text(value):
    """Keep container types and order, sorting only mappings and unordered sets."""
    kind = type(value)
    if value is None or kind in (bool, int, float, complex, str, bytes):
        return repr(value)
    if kind.__module__ == "torch" and kind.__name__ in {"device", "dtype", "layout"}:
        return repr(value)
    if kind in (tuple, list, frozenset):
        items = [_value_text(item) for item in value]
        if kind is frozenset:
            items.sort()
        return f"{kind.__name__}{items!r}"
    if kind in (dict, MappingProxyType):
        pairs = sorted((_value_text(k), _value_text(v)) for k, v in value.items())
        return f"{kind.__name__}{pairs!r}"
    raise TypeError


def _value(value):
    try:
        return _digest(_value_text(value))
    except TypeError:
        kind = type(value)
        return f"unhashed {kind.__module__}.{kind.__qualname__}"


def _members(cls, package):
    # Walk names declared by the package, then resolve through the public class.
    # A member moved to a mixin should still have its old row and hash.
    names = {
        name
        for base in cls.__mro__
        if (base.__module__ or "").split(".")[0] == package
        for name in vars(base)
    }
    for name in sorted(names):
        member = getattr(cls, name)
        if isinstance(member, property):
            for attr in ("fget", "fset", "fdel"):
                accessor = getattr(member, attr)
                if accessor is not None:
                    yield f"{name}.{attr}", _source(accessor)
        elif inspect.isfunction(member) or inspect.ismethod(member):
            # Dataclasses generate methods without Python source.
            if not inspect.unwrap(member).__code__.co_filename.startswith("<"):
                yield name, _source(member)
        elif (not name.startswith("__") or name == "__autodoc__") and not (
            inspect.isdatadescriptor(member) or inspect.isclass(member)
        ):
            yield name, _value(member)


def manifest(module, names=()):
    """Yield the reachable source and value rows, including inherited members."""
    package = module.__name__.split(".")[0]
    for name in sorted(set(dir(module)) | {path.split(".")[0] for path in names}):
        if name.startswith("__"):
            continue
        try:
            obj = getattr(module, name)
        except AttributeError:
            continue  # The caller reports all missing rows together.
        if inspect.isfunction(obj) or inspect.isclass(obj):
            if (obj.__module__ or "").split(".")[0] != package:
                continue
            yield name, _source(obj)
            if inspect.isclass(obj):
                for member, digest in _members(obj, package):
                    yield f"{name}.{member}", digest
        elif not (inspect.ismodule(obj) or inspect.isroutine(obj)) and getattr(
            obj, "__module__", None
        ) not in {"typing", "__future__"}:
            # dg.law stores the package directory to attribute warnings to the caller.
            if (
                name == "_PACKAGE"
                and obj == str(Path(sys.modules[package].__file__).resolve().parent) + os.sep
            ):
                obj = "<package>/"
            yield name, _value(obj)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("module")
    parser.add_argument("before", nargs="?", type=Path)
    args = parser.parse_args()
    module = import_module(args.module)
    package = sys.modules[args.module.split(".")[0]]
    print(f"# package {Path(package.__file__).resolve().parent}")
    before = set()
    if args.before:
        before = {
            row.split(",")[0]
            for row in args.before.read_text().splitlines()
            if row and not row.startswith("#")
        }
    rows = dict(manifest(module, before))
    missing = before - rows.keys()
    for name in sorted(before | rows.keys()):
        print(f"{name},{rows.get(name, 'missing')}")
    return int(bool(missing))


if __name__ == "__main__":
    sys.exit(main())
