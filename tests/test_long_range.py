"""Tests for the analytical long-range (tail) corrections."""
from __future__ import annotations

import numpy as np

from mdlj import SimulationParams, run_simulation
from mdlj.long_range import (
    apply_long_range_corrections,
    lrc_energy_per_particle,
    lrc_pressure,
)


# ---------------------------------------------------------------------------
# Closed-form sanity checks
# ---------------------------------------------------------------------------


def test_lrc_energy_negative_for_attractive_tail():
    # The discarded tail is purely attractive (LJ goes as -1/r^6), so the
    # correction must increase the magnitude of the negative potential energy.
    dU = lrc_energy_per_particle(rho=0.6, r_cutoff=2.5)
    assert dU < 0.0


def test_lrc_pressure_negative_for_attractive_tail():
    dP = lrc_pressure(rho=0.6, r_cutoff=2.5)
    assert dP < 0.0


def test_lrc_vanishes_when_cutoff_is_huge():
    # At r_c = 1e3 the leading correction goes as (1/r_c)^3 = 1e-9, with a
    # prefactor of order rho * 8 pi / 3 ~ 5 -> |dU| ~ 5e-9. We require it
    # to be smaller than 1e-7 to leave clear room above arithmetic noise.
    dU = lrc_energy_per_particle(rho=0.6, r_cutoff=1e3)
    dP = lrc_pressure(rho=0.6, r_cutoff=1e3)
    assert abs(dU) < 1e-7
    assert abs(dP) < 1e-7


def test_lrc_proportional_to_density():
    # U_LRC scales like rho, P_LRC like rho^2
    dU1 = lrc_energy_per_particle(rho=0.5, r_cutoff=2.5)
    dU2 = lrc_energy_per_particle(rho=1.0, r_cutoff=2.5)
    np.testing.assert_allclose(dU2, 2.0 * dU1)

    dP1 = lrc_pressure(rho=0.5, r_cutoff=2.5)
    dP2 = lrc_pressure(rho=1.0, r_cutoff=2.5)
    np.testing.assert_allclose(dP2, 4.0 * dP1)


def test_lrc_scales_with_epsilon():
    # Linear in epsilon
    dU1 = lrc_energy_per_particle(0.6, 2.5, epsilon=1.0)
    dU2 = lrc_energy_per_particle(0.6, 2.5, epsilon=3.0)
    np.testing.assert_allclose(dU2, 3.0 * dU1)


def test_lrc_known_value_at_default_state_point():
    """Hand-computed reference: rho = 0.6, r_c = 2.5, epsilon = sigma = 1."""
    dU = lrc_energy_per_particle(0.6, 2.5)
    dP = lrc_pressure(0.6, 2.5)
    s_rc3 = (1.0 / 2.5) ** 3
    s_rc9 = (1.0 / 2.5) ** 9
    dU_ref = (8.0 / 3.0) * np.pi * 0.6 * (s_rc9 / 3.0 - s_rc3)
    dP_ref = (16.0 / 3.0) * np.pi * 0.6 ** 2 * (2.0 * s_rc9 / 3.0 - s_rc3)
    assert abs(dU - dU_ref) < 1e-15
    assert abs(dP - dP_ref) < 1e-15


# ---------------------------------------------------------------------------
# apply_long_range_corrections wrapper
# ---------------------------------------------------------------------------


def test_apply_long_range_corrections_round_trip():
    out = apply_long_range_corrections(
        rho=0.6, T=1.3, P_raw=4.0, E_pot_per_particle_raw=-3.0, r_cutoff=2.5
    )
    assert "P_raw" in out and "P_corr" in out
    assert "Z_raw" in out and "Z_corr" in out
    assert out["P_corr"] < out["P_raw"]
    assert out["U_per_particle_corr"] < out["U_per_particle_raw"]
    assert abs(out["Z_raw"] - 4.0 / (0.6 * 1.3)) < 1e-12


# ---------------------------------------------------------------------------
# Driver integration: SimulationResult must expose corrected aggregates
# ---------------------------------------------------------------------------


def test_simulation_result_has_long_range_corrections():
    params = SimulationParams(
        n_particles=32,
        rho=0.6,
        T_target=1.3,
        n_therm_steps=50,
        n_prod_steps=80,
    )
    res = run_simulation(params, init="random")
    for attr in (
        "P_mean",
        "P_mean_lrc",
        "Z",
        "Z_lrc",
        "E_pot_mean_per_particle",
        "E_pot_mean_per_particle_lrc",
        "D",
    ):
        val = getattr(res, attr)
        assert np.isfinite(val), f"{attr} is not finite"
    assert res.P_mean_lrc < res.P_mean
