"""Tests for particle initialisation, kinetic energy and temperature."""
from __future__ import annotations

import numpy as np
import pytest

from mdlj.particles import (
    init_positions_fcc,
    init_positions_random,
    init_velocities,
    instant_temperature,
    kinetic_energy,
    rescale_velocities,
)


# ---------------------------------------------------------------------------
# Random rejection initialisation
# ---------------------------------------------------------------------------


def test_random_init_respects_minimum_distance():
    L = 6.0
    N = 50
    r_min = 0.9
    pos = init_positions_random(N, L, r_min=r_min, seed=0)
    # All positions inside the box
    assert np.all(pos >= 0.0) and np.all(pos < L)
    # Pairwise PBC distances all >= r_min
    delta = pos[:, None, :] - pos[None, :, :]
    delta -= L * np.rint(delta / L)
    r2 = np.sum(delta ** 2, axis=-1)
    np.fill_diagonal(r2, np.inf)
    assert r2.min() >= r_min ** 2 - 1e-12


def test_random_init_is_reproducible():
    pos_a = init_positions_random(40, 6.0, seed=42)
    pos_b = init_positions_random(40, 6.0, seed=42)
    np.testing.assert_allclose(pos_a, pos_b)


def test_random_init_raises_when_overcrowded():
    # Very high density with a strict r_min: must give up rather than spin
    with pytest.raises(RuntimeError):
        init_positions_random(N=200, L=2.0, r_min=0.9, seed=0, max_trials=200)


# ---------------------------------------------------------------------------
# FCC initialisation (solid phase seed)
# ---------------------------------------------------------------------------


def test_fcc_init_correct_count():
    # 4 * 3^3 = 108
    L = 5.0
    pos = init_positions_fcc(108, L)
    assert pos.shape == (108, 3)
    assert np.all(pos >= 0.0) and np.all(pos < L)


def test_fcc_init_truncates_to_n():
    # 4 * 4^3 = 256, ask for 100 → first 100 lattice sites returned
    L = 6.0
    pos = init_positions_fcc(100, L)
    assert pos.shape == (100, 3)


def test_fcc_lattice_constant_matches_box():
    # 108 = 4 * 3^3 → n_cells = 3, a = L / 3
    L = 6.0
    pos = init_positions_fcc(108, L)
    # The first 4 atoms are the basis of the (0,0,0) cell
    a = L / 3.0
    expected = a * np.array(
        [[0.0, 0.0, 0.0],
         [0.5, 0.5, 0.0],
         [0.5, 0.0, 0.5],
         [0.0, 0.5, 0.5]]
    )
    np.testing.assert_allclose(pos[:4], expected, atol=1e-12)


# ---------------------------------------------------------------------------
# Velocities, kinetic energy, temperature
# ---------------------------------------------------------------------------


def test_kinetic_energy_known_value():
    v = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    # 0.5 * (1 + 4) = 2.5
    assert kinetic_energy(v) == 2.5


def test_instant_temperature_uses_dof_minus_three():
    # N=2, 3N - 3 = 3 dof, E_k = 2.5 → T = 5/3
    v = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    T = instant_temperature(v)
    assert abs(T - 5.0 / 3.0) < 1e-12


def test_init_velocities_zero_center_of_mass():
    v = init_velocities(N=64, T=1.5, seed=1234)
    np.testing.assert_allclose(np.mean(v, axis=0), 0.0, atol=1e-12)


def test_init_velocities_exact_temperature():
    T_target = 1.27
    v = init_velocities(N=128, T=T_target, seed=99)
    assert abs(instant_temperature(v) - T_target) < 1e-12


def test_rescale_velocities_hits_target():
    rng = np.random.default_rng(7)
    v = rng.normal(size=(50, 3))
    v -= v.mean(axis=0)
    v_resc = rescale_velocities(v, T_target=2.0)
    assert abs(instant_temperature(v_resc) - 2.0) < 1e-12


def test_rescale_velocities_rejects_zero_temperature():
    v = np.zeros((4, 3))
    with pytest.raises(ValueError):
        rescale_velocities(v, T_target=1.0)
