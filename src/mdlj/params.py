"""
Simulation parameters.

A single immutable dataclass collects every physical and numerical knob,
which makes the simulation reproducible and trivially serialisable
(``dataclasses.asdict``).  Default values target a Lennard-Jones liquid
(rho ~ 0.6, T ~ 1.3) close to the triple point.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Tuple


@dataclass(frozen=True)
class SimulationParams:
    """All parameters required to define a molecular-dynamics run.

    Quantities are in Lennard-Jones reduced units
    (epsilon = sigma = m = k_B = 1).
    """

    # ---- system ----------------------------------------------------------
    n_particles: int = 500
    rho: float = 0.6                 # number density N/V
    r_min_init: float = 0.9          # minimum allowed initial pair distance

    # ---- Lennard-Jones potential ----------------------------------------
    epsilon: float = 1.0
    sigma: float = 1.0
    r_cutoff: float = 2.5            # in units of sigma

    # ---- integration ----------------------------------------------------
    dt: float = 8e-4                 # reduced time step
    n_therm_steps: int = 2000
    n_prod_steps: int = 5000

    # ---- thermostat (Berendsen, used during thermalisation only) --------
    T_target: float = 1.3
    tau_T: float = 0.1

    # ---- analysis -------------------------------------------------------
    dr_gr: float = 0.02              # bin width for g(r)
    n_neighbor_rebuild: int = 5      # rebuild neighbor list every N steps
    n_sample_every: int = 20         # sample g(r) / MSD every N prod steps
    skin: float = 0.3                # neighbor-list buffer

    # ---- phase-diagram exploration --------------------------------------
    rho_list: Tuple[float, ...] = (0.30, 0.60, 0.85)
    T_list: Tuple[float, ...] = (0.70, 1.00, 1.30, 1.60, 2.00)

    # ---- reproducibility ------------------------------------------------
    seed_positions: int = 42
    seed_velocities: int = 132

    # ---- derived --------------------------------------------------------
    @property
    def L(self) -> float:
        """Cubic-box edge length, derived from N and rho."""
        return (self.n_particles / self.rho) ** (1.0 / 3.0)

    @property
    def r_max_gr(self) -> float:
        """Largest meaningful radius for g(r) under the minimum-image convention."""
        return 0.5 * self.L

    def with_(self, **changes) -> "SimulationParams":
        """Return a new SimulationParams with selected fields replaced."""
        from dataclasses import replace
        return replace(self, **changes)

    def to_dict(self) -> dict:
        return asdict(self)


def default_params() -> SimulationParams:
    """Convenience constructor returning the default parameter set."""
    return SimulationParams()
