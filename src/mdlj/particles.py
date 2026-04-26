"""
Particle initialisation, kinetic energy, instantaneous temperature.

Two initialisation strategies are provided for positions:

* :func:`init_positions_random` — random placement with a hard-core
  rejection criterion. Suitable for fluid/gas runs.
* :func:`init_positions_fcc` — face-centred-cubic crystal. Mandatory to
  study the solid phase: a melted random configuration will not crystallise
  on accessible MD timescales.

Velocities are drawn from a Maxwell-Boltzmann distribution at the target
temperature, with the centre-of-mass velocity removed and the temperature
rescaled exactly to T_target.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .pbc import apply_pbc


# ---------------------------------------------------------------------------
# Position initialisation
# ---------------------------------------------------------------------------


def _is_valid_new_position(
    new_pos: np.ndarray,
    existing: np.ndarray,
    n_existing: int,
    r_min: float,
    L: float,
) -> bool:
    """Return True if ``new_pos`` is at least ``r_min`` from every existing point."""
    if n_existing == 0:
        return True
    delta = new_pos - existing[:n_existing]
    delta -= L * np.rint(delta / L)
    r2 = np.sum(delta ** 2, axis=1)
    return bool(np.all(r2 >= r_min ** 2))


def init_positions_random(
    N: int,
    L: float,
    r_min: float = 0.9,
    seed: Optional[int] = None,
    max_trials: int = 10_000,
) -> np.ndarray:
    """Place ``N`` particles randomly in [0, L)^3 without any pair closer than ``r_min``.

    Parameters
    ----------
    N : int
    L : float
    r_min : float
        Minimum allowed pair distance (PBC-aware).
    seed : int or None
        RNG seed. None → non-deterministic.
    max_trials : int
        Maximum rejection attempts per particle.

    Raises
    ------
    RuntimeError
        If a particle cannot be placed within ``max_trials`` attempts.
        Either reduce ``rho``, ``r_min`` or increase ``max_trials``.
    """
    rng = np.random.default_rng(seed)
    pos = np.zeros((N, 3))

    for n_placed in range(N):
        for _ in range(max_trials):
            new_pos = rng.uniform(0, L, size=3)
            if _is_valid_new_position(new_pos, pos, n_placed, r_min, L):
                pos[n_placed] = new_pos
                break
        else:
            raise RuntimeError(
                f"Could not place particle {n_placed + 1}/{N} after "
                f"{max_trials} trials. Lower the density or r_min, or "
                f"increase max_trials."
            )

    return apply_pbc(pos, L)


def init_positions_fcc(N: int, L: float) -> np.ndarray:
    """Place particles on a face-centred-cubic lattice.

    The smallest cubic FCC lattice with ``n_cells**3 * 4 >= N`` is built and
    then truncated to exactly ``N`` particles. Useful as a starting point
    for solid-phase studies.

    Notes
    -----
    The FCC primitive cell contains 4 atoms; the lattice constant is
    ``a = L / n_cells`` so the cube is exactly tiled.
    """
    n_cells = int(np.ceil((N / 4.0) ** (1.0 / 3.0)))
    a = L / n_cells

    basis = np.array(
        [[0.0, 0.0, 0.0],
         [0.5, 0.5, 0.0],
         [0.5, 0.0, 0.5],
         [0.0, 0.5, 0.5]]
    )

    positions = []
    for ix in range(n_cells):
        for iy in range(n_cells):
            for iz in range(n_cells):
                origin = np.array([ix, iy, iz])
                for b in basis:
                    positions.append((origin + b) * a)
                    if len(positions) == N:
                        return apply_pbc(np.asarray(positions), L)

    return apply_pbc(np.asarray(positions[:N]), L)


# ---------------------------------------------------------------------------
# Velocities, kinetic energy, temperature
# ---------------------------------------------------------------------------


def kinetic_energy(velocities: np.ndarray) -> float:
    """Total kinetic energy E_k = 0.5 * sum |v_i|^2 (mass = 1)."""
    return 0.5 * float(np.sum(velocities ** 2))


def instant_temperature(velocities: np.ndarray) -> float:
    """Instantaneous temperature T = 2 E_k / (3N - 3).

    The (-3) accounts for the suppressed centre-of-mass momentum.
    """
    N = velocities.shape[0]
    dof = 3 * N - 3
    if dof <= 0:
        raise ValueError("Need at least N >= 2 particles to define a temperature.")
    return 2.0 * kinetic_energy(velocities) / dof


def rescale_velocities(velocities: np.ndarray, T_target: float) -> np.ndarray:
    """Multiplicative rescaling so that ``instant_temperature == T_target``.

    Not a physical equation of motion — used only to seed the run at
    exactly the desired temperature.
    """
    T_inst = instant_temperature(velocities)
    if T_inst <= 0.0:
        raise ValueError("Instantaneous temperature must be strictly positive.")
    return velocities * np.sqrt(T_target / T_inst)


def init_velocities(
    N: int, T: float, seed: Optional[int] = None
) -> np.ndarray:
    """Maxwell-Boltzmann velocities, zero centre-of-mass, exact temperature."""
    rng = np.random.default_rng(seed)
    v = rng.normal(0.0, np.sqrt(T), size=(N, 3))
    v -= np.mean(v, axis=0)             # remove COM drift
    return rescale_velocities(v, T)
