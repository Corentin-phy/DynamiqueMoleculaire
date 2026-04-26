"""
Numerical diagnostics: PBC sanity, time-step validity, energy drift,
pair-distance audit.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from .pbc import pairwise_min_image


def check_positions_in_box(pos: np.ndarray, L: float, tol: float = 1e-10) -> bool:
    """True if every coordinate lies within [-tol, L + tol)."""
    return bool(np.all((pos >= -tol) & (pos < L + tol)))


def min_pair_distance(pos: np.ndarray, L: float) -> float:
    """Minimum-image distance between the two closest particles."""
    delta = pairwise_min_image(pos, L)
    r2 = np.sum(delta ** 2, axis=-1)
    np.fill_diagonal(r2, np.inf)
    return float(np.sqrt(np.min(r2)))


def closest_pair(pos: np.ndarray, L: float) -> Tuple[float, Tuple[int, int]]:
    """Distance and (i, j) indices of the closest particle pair."""
    delta = pairwise_min_image(pos, L)
    r2 = np.sum(delta ** 2, axis=-1)
    np.fill_diagonal(r2, np.inf)
    flat = int(np.argmin(r2))
    i, j = np.unravel_index(flat, r2.shape)
    return float(np.sqrt(r2[i, j])), (int(i), int(j))


def check_timestep_validity(
    pos: np.ndarray,
    vel: np.ndarray,
    forces: np.ndarray,
    L: float,
    dt: float,
) -> Tuple[bool, float, float]:
    """Heuristic check that ``dt`` is small enough.

    Compares ``dt`` against (a) the time to traverse 10 % of a typical
    inter-particle distance at the maximum speed and (b) the analogous
    quantity using the maximum acceleration.

    Returns
    -------
    (is_valid, dt_max_estimate, dt)
    """
    max_v = float(np.max(np.linalg.norm(vel, axis=1)))
    max_a = float(np.max(np.linalg.norm(forces, axis=1)))
    typical_d = (L ** 3 / len(pos)) ** (1.0 / 3.0)

    dt_max_v = 0.1 * typical_d / (max_v + 1e-10)
    dt_max_a = np.sqrt(0.1 * typical_d / (max_a + 1e-10))
    dt_max = min(dt_max_v, dt_max_a)
    return dt < dt_max, dt_max, dt


def energy_drift(
    energies: np.ndarray, n_ref: int = 10, threshold: float = 0.05
) -> Tuple[np.ndarray, bool]:
    """Relative drift of total energy with respect to its initial average.

    Returns the per-step relative drift and a boolean flag that is True
    when the maximum drift exceeds ``threshold`` (default 5 %).
    """
    energies = np.asarray(energies, dtype=float)
    if len(energies) < n_ref:
        n_ref = len(energies)
    E_ref = float(np.mean(energies[:n_ref]))
    if E_ref == 0.0:
        return np.abs(energies), bool(np.max(np.abs(energies)) > threshold)
    drift = np.abs((energies - E_ref) / E_ref)
    return drift, bool(np.max(drift) > threshold)
