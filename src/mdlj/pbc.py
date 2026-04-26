"""
Periodic boundary conditions (cubic box of edge L).

The minimum-image convention is used everywhere: the displacement between
two particles is taken modulo L so that no pair can sit further than L/2
in any direction.
"""

from __future__ import annotations

import numpy as np


def apply_pbc(positions: np.ndarray, L: float) -> np.ndarray:
    """Wrap positions back to the [0, L) cube.

    Parameters
    ----------
    positions : (N, 3) array
    L : float
        Box edge length.

    Returns
    -------
    Wrapped positions, same shape.
    """
    return positions % L


def min_image_vec(p1: np.ndarray, p2: np.ndarray, L: float) -> np.ndarray:
    """Shortest separation vector r1 - r2 under the minimum-image convention."""
    delta = p1 - p2
    delta -= L * np.rint(delta / L)
    return delta


def min_image_distance(p1: np.ndarray, p2: np.ndarray, L: float) -> float:
    """Scalar minimum-image distance between two points."""
    return float(np.linalg.norm(min_image_vec(p1, p2, L)))


def pairwise_min_image(positions: np.ndarray, L: float) -> np.ndarray:
    """All pairwise minimum-image displacement vectors (vectorised, O(N^2) memory).

    Returns an (N, N, 3) array — handy for analysis but expensive for large N.
    """
    delta = positions[:, np.newaxis, :] - positions[np.newaxis, :, :]
    delta -= L * np.rint(delta / L)
    return delta
