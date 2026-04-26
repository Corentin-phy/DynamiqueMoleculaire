"""
mdlj -- Molecular dynamics of a Lennard-Jones fluid.

A 3D NVE/NVT classical molecular dynamics package using the Lennard-Jones
potential, the velocity-Verlet integrator and the Berendsen thermostat.

All quantities are expressed in Lennard-Jones reduced units
(epsilon = sigma = m = k_B = 1).
"""

from .params import SimulationParams, default_params
from .pbc import apply_pbc, min_image_vec, min_image_distance
from .particles import (
    init_positions_random,
    init_positions_fcc,
    init_velocities,
    kinetic_energy,
    instant_temperature,
    rescale_velocities,
)
from .forces import build_neighbor_list, compute_forces, lj_potential
from .cell_list import build_neighbor_list_cells
from .integrator import verlet_step, berendsen_thermostat, total_energy, pressure
from .analysis import (
    radial_distribution_function,
    maxwell_boltzmann,
    structure_factor,
    mean_squared_displacement,
    diffusion_coefficient,
    identify_equilibration,
    local_order_parameter,
)
from .diagnostics import (
    check_positions_in_box,
    min_pair_distance,
    closest_pair,
    check_timestep_validity,
    energy_drift,
)
from .long_range import (
    lrc_energy_per_particle,
    lrc_pressure,
    apply_long_range_corrections,
)
from .simulation import run_simulation, SimulationResult

__version__ = "1.0.0"
__author__ = "Corentin Mary"
__all__ = [
    "SimulationParams",
    "default_params",
    "apply_pbc",
    "min_image_vec",
    "min_image_distance",
    "init_positions_random",
    "init_positions_fcc",
    "init_velocities",
    "kinetic_energy",
    "instant_temperature",
    "rescale_velocities",
    "build_neighbor_list",
    "build_neighbor_list_cells",
    "compute_forces",
    "lj_potential",
    "verlet_step",
    "berendsen_thermostat",
    "total_energy",
    "pressure",
    "radial_distribution_function",
    "maxwell_boltzmann",
    "structure_factor",
    "mean_squared_displacement",
    "diffusion_coefficient",
    "identify_equilibration",
    "local_order_parameter",
    "check_positions_in_box",
    "min_pair_distance",
    "closest_pair",
    "check_timestep_validity",
    "energy_drift",
    "lrc_energy_per_particle",
    "lrc_pressure",
    "apply_long_range_corrections",
    "run_simulation",
    "SimulationResult",
]
