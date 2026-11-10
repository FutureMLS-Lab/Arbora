"""Loaded at start-up of every Python process whose PYTHONPATH holds this directory (the SGLang server and its TP
workers). With SCORER_DUMP_DIR set it installs the dump named by SCORER_DUMP_KIND: `lattice` (lattice_dump.py, one
request at a time; dump_lattice.sh) or `batched` (batched_dump.py, batched path-scorer inputs; dump_batched.sh). Then it
runs the sitecustomize that this file shadows, if there is one."""
import os
import runpy
import sys

if os.environ.get("SCORER_DUMP_DIR"):
    _kind = os.environ.get("SCORER_DUMP_KIND", "lattice")
    if _kind == "lattice":
        import lattice_dump as _dump
    elif _kind == "batched":
        import batched_dump as _dump
    else:
        raise ValueError(f"SCORER_DUMP_KIND must be lattice or batched, not {_kind!r}")
    _dump.install()

_HERE = os.path.dirname(os.path.abspath(__file__))
for _entry in sys.path:
    _path = os.path.join(_entry or ".", "sitecustomize.py")
    if os.path.abspath(_entry or ".") != _HERE and os.path.isfile(_path):
        runpy.run_path(_path)
        break
