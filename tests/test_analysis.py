"""Tests for the statistical-mechanics observables.

Two of these tests are explicit *regression tests* against the original
L3 code:

* The MSD must equal the controlled squared displacement, NOT one third
  of it (the L3 implementation accidentally averaged over the three
  Cartesian components on top of the particles, returning MSD / 3).
* The diffusion coefficient extracted from a synthetic linear MSD must
  recover the input slope / 6.
"""
from __future__ import annotations

import numpy as np

from mdlj.analysis import (
    diffusion_coefficient,
    identify_equilibration,
    local_order_parameter,
    maxwell_boltzmann,
    mean_squared_displacement,
    radial_distribution_function,
    structure_factor,
)


# ---------------------------------------------------------------------------
# Mean squared displacement (regression: MSD ×3 bug)
# ---------------------------------------------------------------------------


def test_msd_uniform_translation_along_x():
    """All particles move together by 1 in x → MSD must equal exactly 1."""
    N = 25
    r0 = np.zeros((N, 3))
    r1 = r0 + np.array([1.0, 0.0, 0.0])
    msd = mean_squared_displacement([r0, r1])
    assert msd.shape == (2,)
    assert abs(msd[0]) < 1e-12
    assert abs(msd[1] - 1.0) < 1e-12, (
        "MSD bug regression: a unit translation along one axis must "
        "give MSD = 1, not 1/3."
    )


def test_msd_isotropic_unit_displacement():
    """Random unit-norm displacements applied to every particle → MSD = 1."""
    rng = np.random.default_rng(0)
    N = 200
    r0 = np.zeros((N, 3))
    direction = rng.normal(size=(N, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    r1 = r0 + direction
    msd = mean_squared_displacement([r0, r1])
    assert abs(msd[1] - 1.0) < 1e-12


def test_msd_grows_quadratic_for_constant_velocity():
    """Free-streaming particles → MSD(t) = (v t)^2 with v = 1 here."""
    N = 10
    times = np.arange(5)
    traj = [t * np.ones((N, 3)) for t in times]
    msd = mean_squared_displacement(traj)
    # |Δr|^2 = 3 t^2 because each particle moves by (t, t, t)
    expected = 3.0 * times ** 2
    np.testing.assert_allclose(msd, expected, atol=1e-12)


# ---------------------------------------------------------------------------
# Self-diffusion coefficient
# ---------------------------------------------------------------------------


def test_diffusion_coefficient_recovers_slope_over_six():
    times = np.linspace(0.0, 10.0, 200)
    D_true = 0.123
    msd = 6.0 * D_true * times                          # MSD = 6 D t
    D = diffusion_coefficient(times, msd)
    assert abs(D - D_true) < 1e-10


def test_diffusion_coefficient_ignores_initial_offset():
    times = np.linspace(0.0, 10.0, 200)
    D_true = 0.05
    msd = 6.0 * D_true * times + 0.42                   # constant offset
    D = diffusion_coefficient(times, msd)
    assert abs(D - D_true) < 1e-10


# ---------------------------------------------------------------------------
# Maxwell-Boltzmann reference
# ---------------------------------------------------------------------------


def test_maxwell_boltzmann_normalised():
    v = np.linspace(0.0, 20.0, 5000)
    T = 1.3
    f = maxwell_boltzmann(v, T)
    integral = np.trapz(f, v)
    assert abs(integral - 1.0) < 1e-3


def test_maxwell_boltzmann_mean_speed():
    # < v > = sqrt(8 T / pi) for a 3D Maxwell-Boltzmann distribution
    v = np.linspace(0.0, 20.0, 10000)
    T = 0.7
    f = maxwell_boltzmann(v, T)
    mean_v = np.trapz(v * f, v)
    expected = np.sqrt(8.0 * T / np.pi)
    assert abs(mean_v - expected) < 1e-2


# ---------------------------------------------------------------------------
# Equilibration heuristic
# ---------------------------------------------------------------------------


def test_identify_equilibration_returns_zero_for_flat_series():
    energies = np.full(50, -123.4)
    assert identify_equilibration(energies) == 0


def test_identify_equilibration_handles_empty_input():
    assert identify_equilibration(np.empty(0)) == 0


def test_identify_equilibration_finds_plateau():
    # Linear ramp then plateau at -10
    ramp = np.linspace(-5.0, -10.0, 50)
    plateau = np.full(50, -10.0)
    energies = np.concatenate([ramp, plateau])
    eq = identify_equilibration(energies, threshold=0.01)
    assert eq >= 30 and eq <= 60


# ---------------------------------------------------------------------------
# Lightweight smoke tests for g(r), S(k), local order
# (just check shapes/positivity — physical correctness is exercised end to
# end by the integration tests in test_integrator.py.)
# ---------------------------------------------------------------------------


def _random_positions(N=40, L=6.0, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, L, size=(N, 3))


def test_radial_distribution_function_shapes():
    pos = _random_positions()
    r, g = radial_distribution_function(pos, L=6.0, r_max=3.0, dr=0.1)
    assert r.shape == g.shape
    assert np.all(r > 0.0)
    assert np.all(g >= 0.0)


def test_structure_factor_shapes():
    pos = _random_positions()
    k, S = structure_factor(pos, L=6.0, k_max=10.0, n_k=20)
    assert k.shape == S.shape == (20,)


def test_local_order_parameter_count_matches_brute_force():
    pos = _random_positions(N=20, L=6.0)
    L = 6.0
    rc = 1.5
    counts = local_order_parameter(pos, L=L, r_cutoff=rc)
    # Brute-force reference
    expected = np.zeros(len(pos))
    for i in range(len(pos)):
        for j in range(len(pos)):
            if i == j:
                continue
            d = pos[i] - pos[j]
            d -= L * np.rint(d / L)
            if np.dot(d, d) < rc ** 2:
                expected[i] += 1
    np.testing.assert_allclose(counts, expected)
