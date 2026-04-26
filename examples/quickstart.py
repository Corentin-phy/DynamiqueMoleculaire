"""
Quickstart -- drive the simulation from Python.

Runs a small NVE simulation (N = 100, 200 thermalisation + 500 production
steps), prints the equilibrium aggregates (raw + tail-corrected) and the
self-diffusion coefficient, then saves the standard set of plots.
"""

from __future__ import annotations

import os
import sys

# Make the in-tree package importable when this script is run directly
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mdlj import SimulationParams, run_simulation
from mdlj.plotting import plot_energies, plot_gr, plot_msd


def main() -> None:
    params = SimulationParams(
        n_particles=100,
        rho=0.6,
        T_target=1.3,
        n_therm_steps=200,
        n_prod_steps=500,
    )

    result = run_simulation(params, init="random", verbose=True)

    print()
    print("--- equilibrium aggregates ---")
    print(f"  T_mean              = {result.T_mean:.3f}")
    print(f"  P (raw)             = {result.P_mean:.3f}")
    print(f"  P (tail-corrected)  = {result.P_mean_lrc:.3f}")
    print(f"  Z (raw)             = {result.Z:.3f}")
    print(f"  Z (tail-corrected)  = {result.Z_lrc:.3f}")
    print(f"  U/N (tail-corr.)    = {result.E_pot_mean_per_particle_lrc:.3f}")
    print(f"  D (Einstein)        = {result.D:.4f}")

    out_dir = "figures_quickstart"
    plot_energies(result, out_dir)
    plot_gr(result, out_dir)
    plot_msd(result, out_dir)
    print(f"\nFigures saved to {os.path.abspath(out_dir)}/")


if __name__ == "__main__":
    main()
