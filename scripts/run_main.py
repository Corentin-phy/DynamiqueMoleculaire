#!/usr/bin/env python3
"""
Single state-point molecular-dynamics run.

Generates every plot from the original L3 project plus the diagnostics
required to validate the run. Use ``--animate`` to display an interactive
3D animation at the end (requires a graphical backend).

Examples
--------
    python scripts/run_main.py
    python scripts/run_main.py --N 256 --rho 0.85 --T 0.7 --init fcc
    python scripts/run_main.py --steps 2000 5000 --animate
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

# Make the in-tree package importable when run as a plain script
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mdlj import (  # noqa: E402
    SimulationParams,
    diagnostics,
    plotting,
    run_simulation,
)
from mdlj.analysis import diffusion_coefficient, structure_factor  # noqa: E402
from mdlj.io import (  # noqa: E402
    save_gr,
    save_msd,
    save_production,
    save_thermalisation,
    save_velocity_distribution,
)
from mdlj.analysis import maxwell_boltzmann  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--N", type=int, default=500, help="number of particles")
    p.add_argument("--rho", type=float, default=0.6, help="reduced density")
    p.add_argument("--T", type=float, default=1.3, help="target temperature")
    p.add_argument("--dt", type=float, default=8e-4, help="time step (LJ)")
    p.add_argument("--steps", type=int, nargs=2, default=(2000, 5000),
                   metavar=("THERM", "PROD"),
                   help="thermalisation and production step counts")
    p.add_argument("--init", choices=("random", "fcc"), default="random",
                   help="initial configuration")
    p.add_argument("--out", default="results", help="output directory")
    p.add_argument("--fig", default="figures", help="figures directory")
    p.add_argument("--animate", action="store_true",
                   help="show 3D animation at the end (interactive)")
    p.add_argument("--seed", type=int, default=None,
                   help="RNG seed (None → derived from rho, T)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    params = SimulationParams(
        n_particles=args.N, rho=args.rho, T_target=args.T, dt=args.dt,
        n_therm_steps=args.steps[0], n_prod_steps=args.steps[1],
    )

    seeds = (args.seed, args.seed) if args.seed is not None else None

    print(f"Running MD: N = {args.N}, rho = {args.rho}, T = {args.T}, "
          f"init = {args.init}, dt = {args.dt}")
    print(f"Steps: {args.steps[0]} thermalisation + {args.steps[1]} production")

    res = run_simulation(
        params, init=args.init, seeds=seeds, verbose=True
    )

    # ---- save numerical results ----------------------------------------
    save_thermalisation(res, os.path.join(args.out, "thermalisation.dat"))
    save_production(res, os.path.join(args.out, "production.dat"))
    save_msd(res, os.path.join(args.out, "msd.dat"))
    save_gr(res, os.path.join(args.out, "gr.dat"))

    # Speed distribution + Maxwell-Boltzmann reference
    if res.v_samples.size > 0:
        T_eff = float(np.mean(res.T_samples)) if res.T_samples.size else res.T_target
        hist, bins = np.histogram(res.v_samples, bins=60, density=True)
        centers = 0.5 * (bins[:-1] + bins[1:])
        save_velocity_distribution(
            centers, hist, maxwell_boltzmann(centers, T_eff),
            res, os.path.join(args.out, "velocities.dat"),
        )

    # ---- plots ----------------------------------------------------------
    plotting.plot_thermalisation(res, args.fig)
    plotting.plot_energies(res, args.fig)
    plotting.plot_pressure(res, args.fig)
    plotting.plot_compressibility(res, args.fig)
    plotting.plot_gr(res, args.fig)
    plotting.plot_msd(res, args.fig)
    plotting.plot_maxwell_boltzmann(res, args.fig)
    plotting.plot_configuration_3d(res, args.fig)

    k, S_k = structure_factor(res.positions,
                              L=(args.N / args.rho) ** (1.0 / 3.0))
    plotting.plot_structure_factor(k, S_k, args.fig)

    # ---- diagnostics ----------------------------------------------------
    drift, drift_warn = diagnostics.energy_drift(res.E_tot)
    L = (args.N / args.rho) ** (1.0 / 3.0)
    d_min = diagnostics.min_pair_distance(res.positions, L)
    in_box = diagnostics.check_positions_in_box(res.positions, L)

    print("\n=== diagnostics ===")
    print(f"  T_mean (production)        : {res.T_mean:.4f} (target {res.T_target})")
    print(f"  P_mean (production)        : {res.P_mean:.4f}")
    print(f"  Z = P / (rho T)            : {res.Z:.4f}")
    print(f"  energy drift (max)         : {drift.max():.2%}"
          + ("  ⚠ above 5%" if drift_warn else ""))
    print(f"  closest pair distance      : {d_min:.4f}")
    print(f"  positions in [0, L)        : {in_box}")
    if res.t_msd.size > 4:
        D = diffusion_coefficient(res.t_msd, res.msd)
        print(f"  diffusion coefficient D    : {D:.4f} (LJ units)")

    print(f"\nResults written to {os.path.abspath(args.out)}")
    print(f"Figures written to {os.path.abspath(args.fig)}")

    if args.animate:
        _show_animation(res, params)

    return 0


def _show_animation(res, params: SimulationParams) -> None:
    """Optional interactive 3D animation (one Verlet step per frame)."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from mdlj.forces import build_neighbor_list, compute_forces
    from mdlj.integrator import verlet_step
    from mdlj.particles import instant_temperature

    L = (params.n_particles / res.rho) ** (1.0 / 3.0)
    pos = res.positions.copy()
    vel = res.velocities.copy()
    neighbors = build_neighbor_list(pos, L, params.r_cutoff, params.skin)
    forces, E_pot, virial = compute_forces(
        pos, neighbors, params.epsilon, params.sigma, L, params.r_cutoff
    )

    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(111, projection="3d")
    speeds = np.linalg.norm(vel, axis=1)
    v_scale = np.sqrt(3.0 * res.T_target)
    sc = ax.scatter(pos[:, 0], pos[:, 1], pos[:, 2], s=15,
                    c=speeds, cmap="plasma",
                    vmin=0, vmax=2.5 * v_scale)
    ax.set_xlim(0, L); ax.set_ylim(0, L); ax.set_zlim(0, L)

    state = {"pos": pos, "vel": vel, "forces": forces,
             "E_pot": E_pot, "virial": virial,
             "neighbors": neighbors, "step": 0}

    def animate(frame):
        for _ in range(4):
            state["step"] += 1
            if state["step"] % params.n_neighbor_rebuild == 0:
                state["neighbors"] = build_neighbor_list(
                    state["pos"], L, params.r_cutoff, params.skin
                )
            (state["pos"], state["vel"], state["forces"],
             state["E_pot"], state["virial"]) = verlet_step(
                state["pos"], state["vel"], state["forces"], params.dt, L,
                params.epsilon, params.sigma, params.r_cutoff,
                state["neighbors"],
            )
        sc._offsets3d = (state["pos"][:, 0], state["pos"][:, 1], state["pos"][:, 2])
        sc.set_array(np.linalg.norm(state["vel"], axis=1))
        ax.set_title(f"step {frame * 4}  |  T = {instant_temperature(state['vel']):.2f}",
                     fontsize=10)
        return (sc,)

    _anim = FuncAnimation(fig, animate, frames=200, interval=50, blit=False)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    raise SystemExit(main())
