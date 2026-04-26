"""
Lennard-Jones potential, neighbour list and pairwise forces.

The potential and its first derivative are *shifted* at ``r_cutoff`` so that
both ``U`` and ``F`` go to zero continuously, which prevents impulsive
energy injection when a pair crosses the cutoff.

The neighbour list is built in O(N) by default, using the linked-cell
decomposition implemented in :mod:`mdlj.cell_list`. The legacy O(N^2)
brute-force routine is kept available through ``method="brute"`` for
verification and for very small systems.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

from .cell_list import build_neighbor_list_cells


# ---------------------------------------------------------------------------
# Pair potential (utilities -- used in tests / diagnostics)
# ---------------------------------------------------------------------------


def lj_potential(r: float, epsilon: float = 1.0, sigma: float = 1.0) -> float:
    """Plain (non-shifted) Lennard-Jones potential 4eps[(s/r)^12 - (s/r)^6]."""
    sr6 = (sigma / r) ** 6
    return 4.0 * epsilon * (sr6 ** 2 - sr6)


# ---------------------------------------------------------------------------
# Neighbour list
# ---------------------------------------------------------------------------


def build_neighbor_list(
    pos: np.ndarray,
    L: float,
    r_cutoff: float,
    skin: float = 0.3,
    method: str = "auto",
) -> List[List[int]]:
    """Return ``neighbors[i]`` = list of indices ``j`` with d(i, j) < r_cutoff + skin.

    Parameters
    ----------
    pos : (N, 3) array
    L : float
        Cubic-box edge length.
    r_cutoff, skin : float
        The list contains every pair closer than ``r_cutoff + skin``.
    method : {"auto", "cells", "brute"}
        ``"brute"`` -- vectorised NumPy O(N^2). Wins on small systems
        thanks to NumPy's C kernels.
        ``"cells"`` -- linked-cell decomposition, O(N) asymptotic. Wins
        once N is large enough to amortise the Python bookkeeping
        (typically N >= a few thousand).
        ``"auto"`` (default) -- picks ``"cells"`` for ``N >= 2000``,
        ``"brute"`` otherwise. The two backends produce bit-for-bit
        identical neighbour lists (covered by ``tests/test_cell_list.py``).
    """
    if method == "brute":
        return _build_neighbor_list_brute(pos, L, r_cutoff, skin)
    if method == "cells":
        return build_neighbor_list_cells(pos, L, r_cutoff, skin)
    if method == "auto":
        if len(pos) >= 2000:
            return build_neighbor_list_cells(pos, L, r_cutoff, skin)
        return _build_neighbor_list_brute(pos, L, r_cutoff, skin)
    raise ValueError(f"Unknown neighbor-list method: {method!r}")


def _build_neighbor_list_brute(
    pos: np.ndarray, L: float, r_cutoff: float, skin: float = 0.3
) -> List[List[int]]:
    """Reference O(N^2) NumPy implementation."""
    r_list = r_cutoff + skin

    # Pairwise PBC displacements (N, N, 3)
    delta = pos[:, np.newaxis, :] - pos[np.newaxis, :, :]
    delta -= L * np.rint(delta / L)
    r2 = np.sum(delta ** 2, axis=-1)

    np.fill_diagonal(r2, np.inf)
    mask = r2 < r_list ** 2
    return [list(np.where(mask[i])[0]) for i in range(len(pos))]


# ---------------------------------------------------------------------------
# Forces, potential energy, virial
# ---------------------------------------------------------------------------


def compute_forces(
    pos: np.ndarray,
    neighbors: List[List[int]],
    epsilon: float,
    sigma: float,
    L: float,
    r_cutoff: float,
) -> Tuple[np.ndarray, float, float]:
    """Compute forces, potential energy and virial under a shifted LJ potential.

    Returns
    -------
    forces : (N, 3) array
    E_pot : float
        Total potential energy (shifted at r_cutoff).
    virial : float
        Sum (1/3) * F_ij . r_ij, for the pressure equation P = rho T + W/V.
    """
    N = len(pos)
    forces = np.zeros((N, 3))

    # Build the unique (i < j) pair list out of the symmetric neighbour list.
    pairs_i: List[int] = []
    pairs_j: List[int] = []
    for i in range(N):
        for j in neighbors[i]:
            if j > i:
                pairs_i.append(i)
                pairs_j.append(j)

    if not pairs_i:
        return forces, 0.0, 0.0

    pi = np.asarray(pairs_i)
    pj = np.asarray(pairs_j)

    # PBC displacement vectors
    r_vec = pos[pi] - pos[pj]
    r_vec -= L * np.rint(r_vec / L)
    r2 = np.sum(r_vec ** 2, axis=1)

    # Filter out pairs further than r_cutoff
    mask = r2 < r_cutoff ** 2
    r_vec = r_vec[mask]
    r2 = r2[mask]
    pi = pi[mask]
    pj = pj[mask]

    if r_vec.size == 0:
        return forces, 0.0, 0.0

    r2_inv = 1.0 / r2
    sr6 = (sigma ** 2 * r2_inv) ** 3
    sr12 = sr6 ** 2

    # Standard LJ: F(r) = 24 eps (2 sr12 - sr6) / r^2,  U(r) = 4 eps (sr12 - sr6)
    f_scalar = 24.0 * epsilon * (2.0 * sr12 - sr6) * r2_inv

    # Cutoff corrections (shift)
    sr6_c = (sigma / r_cutoff) ** 6
    sr12_c = sr6_c ** 2
    f_cut = 24.0 * epsilon * (2.0 * sr12_c - sr6_c) / r_cutoff ** 2
    U_cut = 4.0 * epsilon * (sr12_c - sr6_c)

    r = np.sqrt(r2)
    r_hat = r_vec / r[:, np.newaxis]

    # Shifted force (continuous at r_cutoff)
    f_vec = f_scalar[:, np.newaxis] * r_vec - f_cut * r_hat

    # Shifted potential energy
    E_pot = float(np.sum(4.0 * epsilon * (sr12 - sr6) - U_cut))

    # Virial -- needs (1/3) sum F_ij . r_ij (3D)
    virial = float(np.sum(f_vec * r_vec) / 3.0)

    # Newton's third law accumulation (np.add.at handles repeated indices)
    np.add.at(forces, pi, f_vec)
    np.add.at(forces, pj, -f_vec)

    return forces, E_pot, virial
