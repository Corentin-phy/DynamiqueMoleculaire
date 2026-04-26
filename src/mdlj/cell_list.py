"""
O(N) neighbour list via a linked-cell decomposition.

The simulation box is divided into a regular grid of cubic cells of edge
``r_neighbor = r_cutoff + skin``. By construction, any pair of particles
closer than ``r_neighbor`` lives either in the same cell or in two cells
that share a face, edge or corner. Iterating over this restricted set of
27 neighbouring cells (3D) collapses neighbour search from O(N^2) to
O(N) — the asymptotic complexity of every modern MD code.

The :func:`build_neighbor_list_cells` function returns a result that is
*bit-for-bit* identical to the brute-force :func:`mdlj.forces.build_neighbor_list`
on identical inputs (verified by ``tests/test_cell_list.py``).

Notes
-----
The cell decomposition collapses to a single cell whenever
``r_neighbor > L / 3`` (the box edge does not fit three cells without
ambiguity in the minimum-image convention). In that pathological regime
the function falls back to the brute-force O(N^2) routine — small
systems do not benefit from cells anyway.
"""
from __future__ import annotations

from typing import List

import numpy as np


def _fallback_brute_force(pos: np.ndarray, L: float, r_neighbor: float) -> List[List[int]]:
    """Local copy of the O(N^2) routine to avoid a circular import."""
    delta = pos[:, np.newaxis, :] - pos[np.newaxis, :, :]
    delta -= L * np.rint(delta / L)
    r2 = np.sum(delta ** 2, axis=-1)
    np.fill_diagonal(r2, np.inf)
    mask = r2 < r_neighbor ** 2
    return [list(np.where(mask[i])[0]) for i in range(len(pos))]


def build_neighbor_list_cells(
    pos: np.ndarray, L: float, r_cutoff: float, skin: float = 0.3
) -> List[List[int]]:
    """Linked-cell neighbour list — O(N) build cost.

    Parameters
    ----------
    pos : (N, 3) array
        Particle positions, assumed to lie in [0, L)^3.
    L : float
        Edge length of the cubic simulation box.
    r_cutoff : float
        Force-cutoff distance.
    skin : float
        Buffer added on top of ``r_cutoff`` so that the list does not have
        to be rebuilt every step.

    Returns
    -------
    neighbors : list of N lists
        ``neighbors[i]`` contains every ``j != i`` with PBC distance
        ``< r_cutoff + skin``. The output is symmetric.
    """
    N = len(pos)
    r_neighbor = r_cutoff + skin

    # The minimum-image convention requires at least 3 cells per axis.
    n_cells = int(np.floor(L / r_neighbor))
    if n_cells < 3:
        return _fallback_brute_force(pos, L, r_neighbor)

    cell_size = L / n_cells

    # ---- bin the particles ---------------------------------------------
    # Wrap defensively in case the caller forgot to call apply_pbc
    p = pos % L
    cell_idx = np.floor(p / cell_size).astype(int)
    np.clip(cell_idx, 0, n_cells - 1, out=cell_idx)            # numerical edge

    # Flat cell index in [0, n_cells**3)
    flat = (
        cell_idx[:, 0] * n_cells * n_cells
        + cell_idx[:, 1] * n_cells
        + cell_idx[:, 2]
    )

    # Build cell -> particle list in O(N)
    cell_contents: List[List[int]] = [[] for _ in range(n_cells ** 3)]
    for i, c in enumerate(flat):
        cell_contents[int(c)].append(i)

    # ---- iterate over each particle and its 27 neighbouring cells ------
    r_neighbor_sq = r_neighbor ** 2
    neighbors: List[List[int]] = [[] for _ in range(N)]

    # Pre-compute the 27 (dx, dy, dz) offsets — small constant
    offsets = np.array(
        [(dx, dy, dz)
         for dx in (-1, 0, 1)
         for dy in (-1, 0, 1)
         for dz in (-1, 0, 1)],
        dtype=int,
    )

    for i in range(N):
        ci = cell_idx[i]
        candidates: List[int] = []
        for off in offsets:
            cj = (ci + off) % n_cells                           # PBC on cells
            cj_flat = int(cj[0] * n_cells * n_cells + cj[1] * n_cells + cj[2])
            candidates.extend(cell_contents[cj_flat])
        if not candidates:
            continue

        cand = np.asarray(candidates, dtype=int)
        cand = cand[cand != i]                                  # drop self
        if cand.size == 0:
            continue

        delta = p[i] - p[cand]
        delta -= L * np.rint(delta / L)
        r2 = np.einsum("ij,ij->i", delta, delta)
        keep = cand[r2 < r_neighbor_sq]
        neighbors[i] = sorted(int(k) for k in keep)

    return neighbors
