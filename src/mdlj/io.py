"""
Persistence helpers: dump time series and aggregates as plain-text
``.dat`` files (gnuplot- and pandas-friendly).
"""

from __future__ import annotations

import os
from typing import Iterable

import numpy as np

from .simulation import SimulationResult


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_thermalisation(res: SimulationResult, path: str) -> None:
    _ensure_dir(os.path.dirname(path))
    data = np.column_stack([res.therm_steps, res.therm_T, res.therm_E_tot])
    header = (
        f"Berendsen thermalisation\n"
        f"N = {res.params.n_particles}, rho = {res.rho:.3f}, "
        f"T_target = {res.T_target:.3f}, dt = {res.params.dt}, "
        f"tau_T = {res.params.tau_T}\n"
        f"step\tT_inst\tE_tot"
    )
    np.savetxt(path, data, header=header, delimiter="\t",
               fmt=["%d", "%.6f", "%.6f"])


def save_production(res: SimulationResult, path: str) -> None:
    _ensure_dir(os.path.dirname(path))
    data = np.column_stack(
        [res.prod_steps, res.E_kin, res.E_pot, res.E_tot, res.T_inst, res.P_inst]
    )
    header = (
        f"NVE production\n"
        f"N = {res.params.n_particles}, rho = {res.rho:.3f}, "
        f"T_target = {res.T_target:.3f}, dt = {res.params.dt}\n"
        f"step\tE_kin\tE_pot\tE_tot\tT_inst\tP"
    )
    np.savetxt(path, data, header=header, delimiter="\t",
               fmt=["%d"] + ["%.6f"] * 5)


def save_msd(res: SimulationResult, path: str) -> None:
    _ensure_dir(os.path.dirname(path))
    data = np.column_stack([res.t_msd, res.msd])
    header = (
        f"Mean squared displacement\n"
        f"N = {res.params.n_particles}, rho = {res.rho:.3f}, "
        f"T = {res.T_target:.3f}, dt = {res.params.dt}\n"
        f"t\tMSD"
    )
    np.savetxt(path, data, header=header, delimiter="\t", fmt="%.6f")


def save_velocity_distribution(
    v_centers: np.ndarray,
    f_sim: np.ndarray,
    f_mb: np.ndarray,
    res: SimulationResult,
    path: str,
) -> None:
    _ensure_dir(os.path.dirname(path))
    data = np.column_stack([v_centers, f_sim, f_mb])
    header = (
        f"Speed distribution\n"
        f"N = {res.params.n_particles}, rho = {res.rho:.3f}, "
        f"T_mean = {np.mean(res.T_samples):.4f}\n"
        f"v\tf_simulation\tf_Maxwell_Boltzmann"
    )
    np.savetxt(path, data, header=header, delimiter="\t", fmt="%.6f")


def save_gr(res: SimulationResult, path: str) -> None:
    _ensure_dir(os.path.dirname(path))
    data = np.column_stack([res.r_gr, res.g_r])
    header = (
        f"Radial distribution function g(r)\n"
        f"N = {res.params.n_particles}, rho = {res.rho:.3f}, "
        f"T_target = {res.T_target:.3f}, T_mean = {res.T_mean:.4f}\n"
        f"r\tg(r)"
    )
    np.savetxt(path, data, header=header, delimiter="\t", fmt="%.6f")


def save_phase_diagram(
    results: Iterable[SimulationResult], path: str, params=None
) -> None:
    """Tabular summary (one row per (rho, T) point)."""
    _ensure_dir(os.path.dirname(path))
    results = list(results)
    p = results[0].params if results and params is None else params
    with open(path, "w") as f:
        f.write("# Phase-diagram summary\n")
        if p is not None:
            f.write(
                f"# N = {p.n_particles}, dt = {p.dt}, "
                f"n_therm = {p.n_therm_steps}, n_prod = {p.n_prod_steps}\n"
            )
        f.write("# rho\tT_target\tT_mean\tP_mean\tZ\tphase\n")
        for r in results:
            phase = _classify_phase(r)
            f.write(
                f"{r.rho:.3f}\t{r.T_target:.3f}\t{r.T_mean:.4f}\t"
                f"{r.P_mean:.4f}\t{r.Z:.4f}\t{phase}\n"
            )


def _classify_phase(res: SimulationResult) -> str:
    """Coarse phase classification from the first peak of g(r).

    Caveat: the criterion only identifies SOLID when the simulation
    actually crystallised — i.e. when the run was started from an FCC
    configuration.  Random initial conditions never crystallise on
    accessible MD timescales, regardless of (rho, T).
    """
    mask = (res.r_gr > 0.9) & (res.r_gr < 3.0)
    if not np.any(mask):
        return "UNKNOWN"
    peak = float(np.max(res.g_r[mask]))
    if peak > 4.0:
        return "SOLID"
    if peak > 1.8:
        return "LIQUID"
    return "GAS"
