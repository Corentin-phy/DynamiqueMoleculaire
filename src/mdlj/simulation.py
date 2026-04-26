"""
End-to-end simulation driver.

A single function, :func:`run_simulation`, performs initialisation,
thermalisation under the Berendsen thermostat, then NVE production while
collecting all observables.  The result is a self-contained
:class:`SimulationResult` dataclass that the calling script can save,
plot or further analyse.

The driver is shared by ``scripts/run_main.py`` (single state point) and
``scripts/run_phase_diagram.py`` (sweep over rho and T).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .analysis import (
    diffusion_coefficient,
    mean_squared_displacement,
    radial_distribution_function,
)
from .forces import build_neighbor_list, compute_forces
from .integrator import (
    berendsen_thermostat,
    pressure,
    total_energy,
    verlet_step,
)
from .long_range import lrc_energy_per_particle, lrc_pressure
from .params import SimulationParams
from .particles import (
    init_positions_fcc,
    init_positions_random,
    init_velocities,
    instant_temperature,
    kinetic_energy,
)


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass
class SimulationResult:
    """All time series and aggregates produced by a single MD run."""

    params: SimulationParams
    rho: float
    T_target: float

    # Final state ---------------------------------------------------------
    positions: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    velocities: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))

    # Thermalisation series ----------------------------------------------
    therm_steps: np.ndarray = field(default_factory=lambda: np.empty(0))
    therm_T: np.ndarray = field(default_factory=lambda: np.empty(0))
    therm_E_tot: np.ndarray = field(default_factory=lambda: np.empty(0))

    # Production series --------------------------------------------------
    prod_steps: np.ndarray = field(default_factory=lambda: np.empty(0))
    E_kin: np.ndarray = field(default_factory=lambda: np.empty(0))
    E_pot: np.ndarray = field(default_factory=lambda: np.empty(0))
    E_tot: np.ndarray = field(default_factory=lambda: np.empty(0))
    T_inst: np.ndarray = field(default_factory=lambda: np.empty(0))
    P_inst: np.ndarray = field(default_factory=lambda: np.empty(0))

    # MSD ----------------------------------------------------------------
    t_msd: np.ndarray = field(default_factory=lambda: np.empty(0))
    msd: np.ndarray = field(default_factory=lambda: np.empty(0))

    # g(r) (averaged over the production stage) --------------------------
    r_gr: np.ndarray = field(default_factory=lambda: np.empty(0))
    g_r: np.ndarray = field(default_factory=lambda: np.empty(0))

    # Velocity samples (for Maxwell-Boltzmann histogram) -----------------
    v_samples: np.ndarray = field(default_factory=lambda: np.empty(0))
    T_samples: np.ndarray = field(default_factory=lambda: np.empty(0))

    # Aggregates (raw, from the truncated/shifted simulation) -------------
    T_mean: float = float("nan")
    P_mean: float = float("nan")
    Z: float = float("nan")  # P / (rho T)
    E_pot_mean_per_particle: float = float("nan")

    # Tail-corrected aggregates (LJ analytical long-range corrections) ----
    P_mean_lrc: float = float("nan")
    Z_lrc: float = float("nan")
    E_pot_mean_per_particle_lrc: float = float("nan")

    # Self-diffusion coefficient (Einstein relation, MSD = 6 D t) ---------
    D: float = float("nan")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def _seeds_for(p: SimulationParams, rho: float, T: float) -> tuple[int, int]:
    """Derive a per-condition deterministic but condition-dependent seed pair.

    Hashing (rho, T) into the seeds gives reproducibility *and*
    independence between phase-diagram points — a fix over the original
    code which used the same seed for every point.
    """
    base = (
        hash((round(rho, 6), round(T, 6))) ^ p.seed_positions
    ) & 0xFFFFFFFF
    return int(base), int((base * 2654435761) & 0xFFFFFFFF)


def run_simulation(
    params: SimulationParams,
    rho: Optional[float] = None,
    T_target: Optional[float] = None,
    init: str = "random",
    collect_trajectory: bool = True,
    seeds: Optional[tuple[int, int]] = None,
    verbose: bool = False,
) -> SimulationResult:
    """Run a full thermalisation + NVE production cycle.

    Parameters
    ----------
    params : SimulationParams
        Numerical and physical settings.
    rho : float, optional
        Override the density. Defaults to ``params.rho``.
    T_target : float, optional
        Override the thermostat target. Defaults to ``params.T_target``.
    init : {"random", "fcc"}
        Initial configuration. Use "fcc" to study the solid phase.
    collect_trajectory : bool
        If True (default) the unwrapped trajectory is collected for MSD.
    seeds : (int, int), optional
        ``(seed_positions, seed_velocities)``. If None, derived from
        ``(rho, T_target)`` so that distinct phase-diagram points are
        statistically independent.
    verbose : bool
        Print step-by-step diagnostics.
    """
    rho = params.rho if rho is None else rho
    T_target = params.T_target if T_target is None else T_target

    L = (params.n_particles / rho) ** (1.0 / 3.0)
    r_max = 0.5 * L

    if seeds is None:
        seed_pos, seed_vel = _seeds_for(params, rho, T_target)
    else:
        seed_pos, seed_vel = seeds

    # ---- initialise -----------------------------------------------------
    if init == "fcc":
        pos = init_positions_fcc(params.n_particles, L)
    elif init == "random":
        pos = init_positions_random(
            params.n_particles, L, params.r_min_init, seed=seed_pos
        )
    else:
        raise ValueError(f"Unknown init mode: {init!r}")

    vel = init_velocities(params.n_particles, T=T_target, seed=seed_vel)

    neighbors = build_neighbor_list(pos, L, params.r_cutoff, params.skin)
    forces, E_pot, virial = compute_forces(
        pos, neighbors, params.epsilon, params.sigma, L, params.r_cutoff
    )

    res = SimulationResult(params=params, rho=rho, T_target=T_target)

    # ---- thermalisation -------------------------------------------------
    therm_T = np.empty(params.n_therm_steps)
    therm_E = np.empty(params.n_therm_steps)
    for step in range(params.n_therm_steps):
        therm_T[step] = instant_temperature(vel)
        therm_E[step] = total_energy(vel, E_pot)

        pos, vel, forces, E_pot, virial = verlet_step(
            pos, vel, forces, params.dt, L,
            params.epsilon, params.sigma, params.r_cutoff, neighbors,
        )
        vel = berendsen_thermostat(vel, T_target, params.tau_T, params.dt)

        if step % params.n_neighbor_rebuild == 0:
            neighbors = build_neighbor_list(pos, L, params.r_cutoff, params.skin)

    res.therm_steps = np.arange(params.n_therm_steps)
    res.therm_T = therm_T
    res.therm_E_tot = therm_E

    if verbose:
        print(
            f"[therm] T = {instant_temperature(vel):.3f} "
            f"(target {T_target:.3f})"
        )

    # ---- production (NVE) -----------------------------------------------
    n_prod = params.n_prod_steps
    E_kin = np.empty(n_prod)
    E_pot_arr = np.empty(n_prod)
    E_tot = np.empty(n_prod)
    T_inst = np.empty(n_prod)
    P_inst = np.empty(n_prod)

    # First g(r) sample fixes the radial grid
    r_gr, g_r = radial_distribution_function(pos, L, r_max, params.dr_gr)
    g_r_accum = np.zeros_like(g_r)
    n_g_samples = 0

    v_samples: List[np.ndarray] = []
    T_samples: List[float] = []

    # MSD: unwrap the trajectory step-by-step
    pos_unwrapped = np.zeros_like(pos)
    pos_prev = pos.copy()
    if collect_trajectory:
        traj = [pos_unwrapped.copy()]

    neighbors = build_neighbor_list(pos, L, params.r_cutoff, params.skin)

    for step in range(n_prod):
        E_kin[step] = kinetic_energy(vel)
        E_pot_arr[step] = E_pot
        E_tot[step] = total_energy(vel, E_pot)
        T_inst[step] = instant_temperature(vel)
        P_inst[step] = pressure(rho, T_inst[step], virial, L)

        pos, vel, forces, E_pot, virial = verlet_step(
            pos, vel, forces, params.dt, L,
            params.epsilon, params.sigma, params.r_cutoff, neighbors,
        )

        # Unwrap the trajectory through the minimum-image displacement
        delta = pos - pos_prev
        delta -= L * np.rint(delta / L)
        pos_unwrapped += delta
        pos_prev = pos.copy()

        if step % params.n_sample_every == 0:
            r_gr, g_r = radial_distribution_function(pos, L, r_max, params.dr_gr)
            g_r_accum += g_r
            n_g_samples += 1
            v_samples.append(np.linalg.norm(vel, axis=1))
            T_samples.append(instant_temperature(vel))
            if collect_trajectory:
                traj.append(pos_unwrapped.copy())
            neighbors = build_neighbor_list(pos, L, params.r_cutoff, params.skin)

    g_r_mean = g_r_accum / max(1, n_g_samples)

    # ---- finalise -------------------------------------------------------
    res.positions = pos
    res.velocities = vel
    res.prod_steps = np.arange(n_prod)
    res.E_kin = E_kin
    res.E_pot = E_pot_arr
    res.E_tot = E_tot
    res.T_inst = T_inst
    res.P_inst = P_inst
    res.r_gr = r_gr
    res.g_r = g_r_mean
    res.v_samples = np.concatenate(v_samples) if v_samples else np.empty(0)
    res.T_samples = np.asarray(T_samples)

    if collect_trajectory:
        res.t_msd = np.arange(len(traj)) * params.n_sample_every * params.dt
        res.msd = mean_squared_displacement(traj)

    # Aggregates from the second half of production (steady state)
    half = n_prod // 2
    res.T_mean = float(np.mean(T_inst[half:]))
    res.P_mean = float(np.mean(P_inst[half:]))
    res.Z = res.P_mean / (rho * res.T_mean) if res.T_mean > 0 else float("nan")
    res.E_pot_mean_per_particle = float(np.mean(E_pot_arr[half:])) / params.n_particles

    # Long-range tail corrections (analytical, post-hoc)
    dU = lrc_energy_per_particle(rho, params.r_cutoff, params.epsilon, params.sigma)
    dP = lrc_pressure(rho, params.r_cutoff, params.epsilon, params.sigma)
    res.E_pot_mean_per_particle_lrc = res.E_pot_mean_per_particle + dU
    res.P_mean_lrc = res.P_mean + dP
    res.Z_lrc = (
        res.P_mean_lrc / (rho * res.T_mean) if res.T_mean > 0 else float("nan")
    )

    # Self-diffusion coefficient (Einstein relation, MSD = 6 D t)
    if collect_trajectory and res.t_msd.size > 4:
        try:
            res.D = diffusion_coefficient(res.t_msd, res.msd)
        except Exception:
            res.D = float("nan")

    if verbose:
        print(
            f"[prod] T = {res.T_mean:.3f}  "
            f"P_raw = {res.P_mean:.3f}  P_lrc = {res.P_mean_lrc:.3f}  "
            f"Z_raw = {res.Z:.3f}  Z_lrc = {res.Z_lrc:.3f}  "
            f"D = {res.D:.4f}"
        )

    return res
