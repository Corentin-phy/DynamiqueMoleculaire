"""Tests for the Lennard-Jones potential, neighbour list and forces.

Properties checked
------------------
* The plain ``lj_potential`` returns the analytical values at known
  distances (minimum at r = 2^(1/6)).
* The shifted potential and force used in :func:`compute_forces`
  vanish exactly at ``r_cutoff`` (no impulsive cutoff artefact).
* Newton's third law: the total force on an isolated system is zero.
* Two isolated particles repel/attract along their separation axis,
  with the right sign on each side of the well minimum.
"""
from __future__ import annotations

import numpy as np

from mdlj.forces import build_neighbor_list, compute_forces, lj_potential


# ---------------------------------------------------------------------------
# Plain LJ potential
# ---------------------------------------------------------------------------


def test_lj_potential_zero_at_sigma():
    # U(sigma) = 4 * (1 - 1) = 0
    assert lj_potential(1.0, epsilon=1.0, sigma=1.0) == 0.0


def test_lj_potential_minimum_at_r_min():
    r_min = 2.0 ** (1.0 / 6.0)
    U_min = lj_potential(r_min)
    # Sample a small neighbourhood and verify we are at the minimum
    for r in (r_min - 0.05, r_min + 0.05, r_min - 0.1, r_min + 0.1):
        assert lj_potential(r) > U_min - 1e-12
    # Numerical value of the minimum: -epsilon (= -1)
    assert abs(U_min + 1.0) < 1e-12


# ---------------------------------------------------------------------------
# Shifted LJ as used in compute_forces
# ---------------------------------------------------------------------------


def _two_particle_force(r: float, L: float = 50.0, r_cutoff: float = 2.5):
    """Return |F| and U on two particles at separation r along x."""
    pos = np.array([[0.0, 0.0, 0.0], [r, 0.0, 0.0]])
    neighbors = build_neighbor_list(pos, L, r_cutoff, skin=0.3)
    forces, E_pot, _ = compute_forces(
        pos, neighbors, epsilon=1.0, sigma=1.0, L=L, r_cutoff=r_cutoff
    )
    return forces, E_pot


def test_shifted_potential_and_force_vanish_at_cutoff():
    forces, E_pot = _two_particle_force(r=2.5)
    # At exactly r = r_cutoff the potential and the force must be zero
    assert abs(E_pot) < 1e-12
    np.testing.assert_allclose(forces, 0.0, atol=1e-12)


def test_no_force_beyond_cutoff():
    forces, E_pot = _two_particle_force(r=3.0)
    assert E_pot == 0.0
    np.testing.assert_allclose(forces, 0.0)


def test_repulsive_at_short_range():
    # r < 2^(1/6): the pair must repel — force on particle 0 points to -x
    forces, _ = _two_particle_force(r=1.0)
    assert forces[0, 0] < 0.0
    assert forces[1, 0] > 0.0
    # Newton's third law
    np.testing.assert_allclose(forces[0], -forces[1], atol=1e-12)


def test_attractive_past_well():
    # 2^(1/6) < r < 2.5: the pair must attract
    forces, _ = _two_particle_force(r=1.5)
    assert forces[0, 0] > 0.0
    assert forces[1, 0] < 0.0


# ---------------------------------------------------------------------------
# Newton's third law on a many-body configuration
# ---------------------------------------------------------------------------


def test_total_force_is_zero_on_isolated_system():
    rng = np.random.default_rng(0)
    L = 8.0
    N = 32
    pos = rng.uniform(0.0, L, size=(N, 3))
    neighbors = build_neighbor_list(pos, L, r_cutoff=2.5)
    forces, _, _ = compute_forces(pos, neighbors, 1.0, 1.0, L, 2.5)
    # No external field: sum of internal forces must vanish
    np.testing.assert_allclose(forces.sum(axis=0), 0.0, atol=1e-10)


# ---------------------------------------------------------------------------
# Neighbour list
# ---------------------------------------------------------------------------


def test_neighbor_list_is_symmetric():
    rng = np.random.default_rng(1)
    L = 8.0
    pos = rng.uniform(0.0, L, size=(30, 3))
    nbr = build_neighbor_list(pos, L, r_cutoff=2.5, skin=0.3)
    for i, lst in enumerate(nbr):
        for j in lst:
            assert i in nbr[j]


def test_neighbor_list_excludes_self():
    rng = np.random.default_rng(2)
    L = 8.0
    pos = rng.uniform(0.0, L, size=(20, 3))
    nbr = build_neighbor_list(pos, L, r_cutoff=2.5)
    for i, lst in enumerate(nbr):
        assert i not in lst
