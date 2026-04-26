"""Tests for the linked-cell neighbour list.

The cell list has an extremely strict correctness contract: for every
input it must return *exactly the same* set of pairs as the brute-force
O(N^2) routine. We verify that on randomly drawn configurations of
varying density and box size, plus a couple of edge cases (a particle
right next to its own cell boundary, a particle at the box edge that
wraps around).
"""
from __future__ import annotations

import numpy as np
import pytest

from mdlj.cell_list import build_neighbor_list_cells
from mdlj.forces import _build_neighbor_list_brute, build_neighbor_list


def _normalise(neighbors):
    """Sort each particle's neighbours so we can compare the lists set-wise."""
    return [sorted(int(j) for j in lst) for lst in neighbors]


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("rho", [0.2, 0.6, 0.9])
def test_cells_match_brute_force(seed, rho):
    N = 80
    L = (N / rho) ** (1.0 / 3.0)
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0.0, L, size=(N, 3))

    nbr_brute = _normalise(_build_neighbor_list_brute(pos, L, 2.5, 0.3))
    nbr_cells = _normalise(build_neighbor_list_cells(pos, L, 2.5, 0.3))

    assert nbr_cells == nbr_brute


def test_cells_match_brute_force_at_box_edges():
    """Particles at x ≈ 0 and x ≈ L must see each other through PBC."""
    L = 10.0
    pos = np.array(
        [[0.05, 5.0, 5.0],
         [9.95, 5.0, 5.0],          # PBC distance ~ 0.1
         [5.00, 5.0, 5.0]]
    )
    nbr_brute = _normalise(_build_neighbor_list_brute(pos, L, 2.5, 0.3))
    nbr_cells = _normalise(build_neighbor_list_cells(pos, L, 2.5, 0.3))
    assert nbr_cells == nbr_brute
    # Sanity: 0 and 1 should be neighbours
    assert 1 in nbr_cells[0] and 0 in nbr_cells[1]


def test_cells_falls_back_for_small_box():
    """A box too small for the 27-cell stencil must transparently use brute."""
    # L = 5 < 3 * (2.5 + 0.3) = 8.4 → fewer than 3 cells per axis
    L = 5.0
    rng = np.random.default_rng(0)
    pos = rng.uniform(0.0, L, size=(20, 3))
    nbr_brute = _normalise(_build_neighbor_list_brute(pos, L, 2.5, 0.3))
    nbr_cells = _normalise(build_neighbor_list_cells(pos, L, 2.5, 0.3))
    assert nbr_cells == nbr_brute


def test_dispatcher_methods_agree():
    """The public ``build_neighbor_list`` must return the same lists for both backends."""
    rng = np.random.default_rng(42)
    L = 8.0
    pos = rng.uniform(0.0, L, size=(60, 3))
    a = _normalise(build_neighbor_list(pos, L, 2.5, 0.3, method="cells"))
    b = _normalise(build_neighbor_list(pos, L, 2.5, 0.3, method="brute"))
    c = _normalise(build_neighbor_list(pos, L, 2.5, 0.3, method="auto"))
    assert a == b == c


def test_dispatcher_rejects_unknown_method():
    pos = np.zeros((4, 3))
    with pytest.raises(ValueError):
        build_neighbor_list(pos, 5.0, 2.5, method="not-a-method")


def test_cells_excludes_self():
    rng = np.random.default_rng(7)
    L = 8.0
    pos = rng.uniform(0.0, L, size=(40, 3))
    nbr = build_neighbor_list_cells(pos, L, 2.5, 0.3)
    for i, lst in enumerate(nbr):
        assert i not in lst
