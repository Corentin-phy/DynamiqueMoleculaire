#!/usr/bin/env python3
"""
Sweep the (rho, T) plane and produce a phase-diagram summary.

Each (rho, T) point is run with statistically independent seeds (derived
from the pair itself), so the points are no longer correlated as in the
original L3 implementation.

Examples
--------
    python scripts/run_phase_diagram.py
    python scripts/run_phase_diagram.py --rhos 0.3 0.6 0.85 --Ts 0.7 1.0 1.3 1.6 2.0
    python scripts/run_phase_diagram.py --N 256 --steps 1000 2000 --init fcc
"""

from __future__ import annotations

import argparse
import os
import sys

# Make the in-tree package importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mdlj import SimulationParams, plotting, run_simulation  # noqa: E402
from mdlj.io import save_gr, save_phase_diagram  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--N", type=int, default=500)
    p.add_argument("--rhos", type=float, nargs="+",
                   default=[0.30, 0.60, 0.85])
    p.add_argument("--Ts", type=float, nargs="+",
                   default=[0.70, 1.00, 1.30, 1.60, 2.00])
    p.add_argument("--dt", type=float, default=8e-4)
    p.add_argument("--steps", type=int, nargs=2, default=(2000, 5000),
                   metavar=("THERM", "PROD"))
    p.add_argument("--init", choices=("random", "fcc"), default="random")
    p.add_argument("--out", default="results")
    p.add_argument("--fig", default="figures")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    params = SimulationParams(
        n_particles=args.N, dt=args.dt,
        n_therm_steps=args.steps[0], n_prod_steps=args.steps[1],
    )

    print(f"Phase-diagram sweep: |rho| = {len(args.rhos)},"
          f" |T| = {len(args.Ts)}, init = {args.init}")
    print(f"  rhos: {args.rhos}")
    print(f"  Ts  : {args.Ts}")

    results = []
    for rho in args.rhos:
        for T in args.Ts:
            print(f"\n--- rho = {rho:.3f}, T = {T:.3f} ---")
            res = run_simulation(
                params, rho=rho, T_target=T,
                init=args.init, collect_trajectory=False, verbose=True,
            )
            results.append(res)
            # Per-condition g(r)
            save_gr(
                res,
                os.path.join(args.out, f"gr_rho{rho:.2f}_T{T:.2f}.dat"),
            )

    # ---- summary table -------------------------------------------------
    save_phase_diagram(
        results, os.path.join(args.out, "phase_diagram.dat"), params=params
    )

    # ---- plots ---------------------------------------------------------
    plotting.plot_phase_diagram_Z(results, args.fig)
    plotting.plot_phase_diagram_P(results, args.fig)
    for rho in sorted(set(r.rho for r in results)):
        plotting.plot_gr_multi_T(results, rho, args.fig)

    print("\n=== summary ===")
    print("rho\tT\tT_mean\tP\tZ")
    for r in results:
        print(f"{r.rho:.3f}\t{r.T_target:.3f}\t"
              f"{r.T_mean:.3f}\t{r.P_mean:.3f}\t{r.Z:.3f}")

    print(f"\nResults written to {os.path.abspath(args.out)}")
    print(f"Figures written to {os.path.abspath(args.fig)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
