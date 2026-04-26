"""End-to-end tests on the velocity-Verlet integrator and the driver.

These are short integration runs (N small, very few steps) so the suite
stays under ~30 s on a laptop CPU. They check the global invariants of
the simulation:

* total momentum is conserved (no thermostat, no external field);
* total energy is conserved by the velocity-Verlet step;
* the Berendsen thermostat drives the instantaneous temperature towards
  its target;
* the SimulationResult container is well-populated by ``run_simulation``.
"""
from __future__ import annotations

import numpy as np

from mdlj import SimulationParams, run_simulation
from mdlj.forces import build_neighbor_list, compute_forces
from mdlj.integrator import berendsen_thermostat, total_energy, verlet_step
from mdlj.particles import (
    init_positions_random,
    init_velocities,
    instant_temperature,
)


# ---------------------------------------------------------------------------
# Berendsen thermostat
# ---------------------------------------------------------------------------


def test_berendsen_drives_temperature_towards_target():
    rng = np.random.default_rng(0)
    v = rng.normal(0.0, np.sqrt(0.5), size=(40, 3))
    v -= v.mean(axis=0)
    T_target = 1.5
    for _ in range(500):
        v = berendsen_thermostat(v, T_target, tau_T=0.1, dt=0.005)
    assert abs(instant_temperature(v) - T_target) < 1e-2


# ---------------------------------------------------------------------------
# NVE conservation laws (no thermostat)
# ---------------------------------------------------------------------------


def _nve_run(N=32, rho=0.5, T=1.0, n_steps=200, dt=8e-4, seed=42):
    """Run a short NVE integration and return (energies, momentum_norms)."""
    L = (N / rho) ** (1.0 / 3.0)
    pos = init_positions_random(N, L, r_min=0.9, seed=seed)
    vel = init_velocities(N, T=T, seed=seed + 1)

    r_cut = 2.5
    skin = 0.3
    nbrs = build_neighbor_list(pos, L, r_cut, skin)
    forces, E_pot, _ = compute_forces(pos, nbrs, 1.0, 1.0, L, r_cut)

    energies = np.empty(n_steps)
    momenta = np.empty(n_steps)

    for step in range(n_steps):
        energies[step] = total_energy(vel, E_pot)
        momenta[step] = np.linalg.norm(vel.sum(axis=0))

        pos, vel, forces, E_pot, _ = verlet_step(
            pos, vel, forces, dt, L, 1.0, 1.0, r_cut, nbrs
        )
        if step % 5 == 0:
            nbrs = build_neighbor_list(pos, L, r_cut, skin)
    return energies, momenta


def test_total_momentum_is_conserved():
    _, momenta = _nve_run(n_steps=100)
    # No external force → total momentum stays at its initial value (≈ 0)
    assert momenta.max() < 1e-10


def test_energy_drift_is_small_in_nve():
    energies, _ = _nve_run(n_steps=200)
    drift = abs(energies[-1] - energies[0]) / max(abs(energies[0]), 1e-12)
    # Velocity-Verlet on this short run: well below 1 %
    assert drift < 5e-3


# ---------------------------------------------------------------------------
# End-to-end driver
# ---------------------------------------------------------------------------


def test_run_simulation_populates_all_observables():
    params = SimulationParams(
        n_particles=32,
        rho=0.6,
        T_target=1.3,
        n_therm_steps=50,
        n_prod_steps=100,
    )
    res = run_simulation(params, init="random")

    # Geometry
    assert res.positions.shape == (32, 3)
    assert res.velocities.shape == (32, 3)

    # Time series
    assert res.therm_T.shape == (50,)
    assert res.E_kin.shape == res.E_pot.shape == res.E_tot.shape == (100,)
    assert res.T_inst.shape == res.P_inst.shape == (100,)

    # Aggregates
    assert np.isfinite(res.T_mean)
    assert np.isfinite(res.P_mean)
    assert np.isfinite(res.Z)

    # Observables collected at sampling intervals
    assert res.r_gr.size > 0 and res.g_r.size == res.r_gr.size
    assert res.t_msd.size > 0 and res.msd.size == res.t_msd.size
    assert res.v_samples.size > 0


def test_run_simulation_reaches_target_temperature():
    params = SimulationParams(
        n_particles=64,
        rho=0.6,
        T_target=1.3,
        n_therm_steps=400,
        n_prod_steps=200,
    )
    res = run_simulation(params, init="random")
    # After 400 thermalisation steps the production temperature should be
    # within ~15 % of the target on a tiny system.
    assert abs(res.T_mean - 1.3) / 1.3 < 0.15


def test_run_simulation_seeds_make_phase_diagram_points_independent():
    base = SimulationParams(
        n_particles=32,
        rho=0.6,
        T_target=1.0,
        n_therm_steps=20,
        n_prod_steps=20,
    )
    r1 = run_simulation(base, rho=0.6, T_target=1.0)
    r2 = run_simulation(base, rho=0.6, T_target=1.5)
    # Different (rho, T) → different initial positions through _seeds_for
    assert not np.allclose(r1.positions, r2.positions)
