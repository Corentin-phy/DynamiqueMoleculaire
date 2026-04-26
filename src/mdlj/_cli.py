"""Console-script entry points for ``pip install``-ed users.

These thin wrappers re-use the same CLIs that live in ``scripts/`` so a
user who has ``pip install``-ed the package can simply call
``mdlj-run`` and ``mdlj-phase-diagram``.
"""
from __future__ import annotations

import os
import runpy
import sys


def _run_script(filename: str) -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    # scripts/ lives at the project root, two levels above this file
    root = os.path.normpath(os.path.join(here, "..", ".."))
    script = os.path.join(root, "scripts", filename)
    if not os.path.exists(script):
        # Fallback to the in-source script bundled at install time
        script = os.path.join(os.path.dirname(__file__), "_bundled_scripts", filename)
    sys.argv = [filename] + sys.argv[1:]
    runpy.run_path(script, run_name="__main__")
    return 0


def run_main_entry() -> int:
    return _run_script("run_main.py")


def run_phase_diagram_entry() -> int:
    return _run_script("run_phase_diagram.py")
