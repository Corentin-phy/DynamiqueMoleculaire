"""
Time integration (velocity-Verlet) and Berendsen thermostat.

Velocity-Verlet is symplectic and second-order accurate; in the NVE
ensemble it conserves total energy with no long-term drift.  The
Berendsen thermostat is enabled only during the *thermalisation* phase
because it does not sample any well-defined statistical ensemble.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from .forces import compute_forces
from .pbc import apply_pbc
from .particles import instant_temperature, kinetic_energy


def berendsen_thermostat(
    velocities: np.ndarray, T_target: float, tau_T: float, dt: float
) -> np.ndarray:
    """Rescale velocities according to the weak-coupling Berendsen scheme.

    ``v_new = v * sqrt(1 + (dt/tau_T) (T_target/T - 1))``

    Use only during thermalisation; switch off for production runs.
    """
    T_inst = instant_temperature(velocities)
    if T_inst <= 0.0:
        raise ValueError("Instantaneous temperature must be strictly positive.")
    lam = np.sqrt(1.0 + (dt / tau_T) * (T_target / T_inst - 1.0))
    return velocities * lam


def verlet_step(
    pos: np.ndarray,
    vel: np.ndarray,
    forces: np.ndarray,
    dt: float,
    L: float,
    epsilon: float,
    sigma: float,
    r_cutoff: float,
    neighbors: List[List[int]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Advance one velocity-Verlet step.

    Returns
    -------
    pos_new, vel_new, forces_new, E_pot_new, virial_new
    """
    acc = forces  # m = 1 in reduced units
    pos_new = pos + vel * dt + 0.5 * acc * dt ** 2
    pos_new = apply_pbc(pos_new, L)

    forces_new, E_pot_new, virial_new = compute_forces(
        pos_new, neighbors, epsilon, sigma, L, r_cutoff
    )
    acc_new = forces_new
    vel_new = vel + 0.5 * (acc + acc_new) * dt
    return pos_new, vel_new, forces_new, E_pot_new, virial_new


def total_energy(velocities: np.ndarray, E_pot: float) -> float:
    """Mechanical total energy E_k + E_p."""
    return kinetic_energy(velocities) + E_pot


def pressure(rho: float, T: float, virial: float, L: float) -> float:
    """Virial pressure  P = rho T + W / V."""
    V = L ** 3
    return rho * T + virial / V
