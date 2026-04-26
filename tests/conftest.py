"""Pytest configuration: make the in-tree ``src`` package importable.

Allows ``pytest`` to be run from a fresh checkout without installing the
package. When the package *is* pip-installed, the prepended path is
harmless: the installed copy still wins because of import caching.
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)
