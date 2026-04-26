"""
Plotting helpers — every public function returns the saved figure path,
saves to ``out_dir`` with ``dpi=300`` and never blocks (uses the Agg
backend if no display is available).
"""

from __future__ import annotations

import os
from typing import Iterable, Tuple

import matplotlib

# Pick a non-interactive backend if we're headless; user-facing scripts
# may override this before importing.
if not os.environ.get("DISPLAY") and matplotlib.get_backend() != "Agg":
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from .analysis import maxwell_boltzmann
from .simulation import SimulationResult


def _save(fig, out_dir: str, name: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Single-run plots
# ---------------------------------------------------------------------------


def plot_thermalisation(res: SimulationResult, out_dir: str) -> str:
    fig = plt.figure(figsize=(8, 5))
    plt.plot(res.therm_steps, res.therm_T, label="instantaneous T")
    plt.axhline(res.T_target, color="k", lw=0.7, ls="--", label="T target")
    plt.xlabel("Thermalisation step")
    plt.ylabel("Temperature")
    plt.title("Berendsen thermalisation")
    plt.legend()
    plt.tight_layout()
    return _save(fig, out_dir, "temperature.png")


def plot_energies(res: SimulationResult, out_dir: str) -> str:
    fig = plt.figure(figsize=(8, 5))
    plt.plot(res.prod_steps, res.E_kin, label=r"$E_{\rm kin}$")
    plt.plot(res.prod_steps, res.E_pot, label=r"$E_{\rm pot}$")
    plt.plot(res.prod_steps, res.E_tot, label=r"$E_{\rm tot}$")
    plt.xlabel("Production step")
    plt.ylabel("Energy")
    plt.title("Energies during NVE production")
    plt.legend()
    plt.tight_layout()
    return _save(fig, out_dir, "energies.png")


def plot_pressure(res: SimulationResult, out_dir: str) -> str:
    fig = plt.figure(figsize=(8, 5))
    plt.plot(res.prod_steps, res.P_inst)
    plt.xlabel("Production step")
    plt.ylabel("Pressure")
    plt.title("Pressure fluctuations")
    plt.grid()
    plt.tight_layout()
    return _save(fig, out_dir, "pressure.png")


def plot_compressibility(res: SimulationResult, out_dir: str) -> str:
    Z_t = res.P_inst / (res.rho * res.T_inst)
    fig = plt.figure(figsize=(8, 5))
    plt.plot(res.prod_steps, Z_t)
    plt.axhline(1.0, color="k", lw=0.7, ls="--", label="ideal gas (Z = 1)")
    plt.xlabel("Production step")
    plt.ylabel(r"$Z = P / (\rho k_B T)$")
    plt.title("Compressibility factor")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    return _save(fig, out_dir, "compressibility.png")


def plot_gr(res: SimulationResult, out_dir: str, name: str = "gr.png") -> str:
    fig = plt.figure(figsize=(8, 5))
    plt.plot(res.r_gr, res.g_r)
    plt.xlabel("r")
    plt.ylabel("g(r)")
    plt.title(rf"Radial distribution  ($\rho = {res.rho:.2f}$, $T = {res.T_target:.2f}$)")
    plt.grid()
    plt.tight_layout()
    return _save(fig, out_dir, name)


def plot_msd(res: SimulationResult, out_dir: str) -> str:
    fig = plt.figure(figsize=(8, 5))
    plt.plot(res.t_msd, res.msd)
    plt.xlabel("Time (LJ units)")
    plt.ylabel("MSD")
    plt.title("Mean squared displacement")
    plt.grid()
    plt.tight_layout()
    return _save(fig, out_dir, "msd.png")


def plot_maxwell_boltzmann(res: SimulationResult, out_dir: str) -> str:
    if res.v_samples.size == 0:
        return ""
    T_eff = float(np.mean(res.T_samples)) if res.T_samples.size else res.T_target
    hist, bins = np.histogram(res.v_samples, bins=60, density=True)
    centers = 0.5 * (bins[:-1] + bins[1:])
    v_theo = np.linspace(0.0, float(res.v_samples.max()), 200)

    fig = plt.figure(figsize=(8, 5))
    plt.bar(centers, hist, width=bins[1] - bins[0], alpha=0.5, label="simulation")
    plt.plot(v_theo, maxwell_boltzmann(v_theo, T_eff), "r-",
             label=f"Maxwell-Boltzmann (T = {T_eff:.2f})")
    plt.xlabel("|v|")
    plt.ylabel("f(|v|)")
    plt.title("Speed distribution")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    return _save(fig, out_dir, "maxwell.png")


def plot_structure_factor(
    k: np.ndarray, S_k: np.ndarray, out_dir: str
) -> str:
    fig = plt.figure(figsize=(8, 5))
    plt.plot(k, S_k)
    plt.axhline(1.0, color="k", lw=0.7, ls="--", label="S(k) = 1 (ideal)")
    plt.xlabel("k")
    plt.ylabel("S(k)")
    plt.title("Static structure factor")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    return _save(fig, out_dir, "structure_factor.png")


def plot_configuration_3d(res: SimulationResult, out_dir: str) -> str:
    L = (res.params.n_particles / res.rho) ** (1.0 / 3.0)
    speeds = np.linalg.norm(res.velocities, axis=1)
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(
        res.positions[:, 0], res.positions[:, 1], res.positions[:, 2],
        s=30, c=speeds, cmap="plasma",
    )
    plt.colorbar(sc, ax=ax, shrink=0.6, label="|v| (LJ units)")
    ax.set_xlim(0, L); ax.set_ylim(0, L); ax.set_zlim(0, L)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    ax.set_title(rf"Final configuration  ($\rho = {res.rho:.2f}$, $T = {res.T_target:.2f}$)")
    return _save(fig, out_dir, "configuration_3d.png")


# ---------------------------------------------------------------------------
# Phase-diagram plots
# ---------------------------------------------------------------------------


def plot_phase_diagram_Z(
    results: Iterable[SimulationResult], out_dir: str
) -> str:
    results = list(results)
    rhos = sorted({r.rho for r in results})
    fig = plt.figure(figsize=(8, 5))
    for rho in rhos:
        rs = sorted([r for r in results if r.rho == rho], key=lambda r: r.T_mean)
        T = [r.T_mean for r in rs]
        Z = [r.Z for r in rs]
        plt.plot(T, Z, "o-", label=fr"$\rho = {rho:.2f}$")
    plt.axhline(1.0, color="k", lw=0.7, ls="--")
    plt.xlabel("T")
    plt.ylabel(r"$Z = P / (\rho k_B T)$")
    plt.title("Compressibility factor vs temperature")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    return _save(fig, out_dir, "Z_vs_T.png")


def plot_phase_diagram_P(
    results: Iterable[SimulationResult], out_dir: str
) -> str:
    results = list(results)
    rhos = sorted({r.rho for r in results})
    fig = plt.figure(figsize=(8, 5))
    for rho in rhos:
        rs = sorted([r for r in results if r.rho == rho], key=lambda r: r.T_mean)
        T = [r.T_mean for r in rs]
        P = [r.P_mean for r in rs]
        plt.plot(T, P, "o-", label=fr"$\rho = {rho:.2f}$")
    plt.xlabel("T")
    plt.ylabel("P")
    plt.title("Pressure vs temperature")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    return _save(fig, out_dir, "P_vs_T.png")


def plot_gr_multi_T(
    results: Iterable[SimulationResult], rho: float, out_dir: str
) -> str:
    rs = sorted(
        [r for r in results if abs(r.rho - rho) < 1e-9],
        key=lambda r: r.T_target,
    )
    fig = plt.figure(figsize=(8, 5))
    for r in rs:
        plt.plot(r.r_gr, r.g_r, label=f"T = {r.T_target:.2f}")
    plt.xlabel("r")
    plt.ylabel("g(r)")
    plt.title(rf"$g(r)$ for $\rho = {rho:.2f}$ across temperatures")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    return _save(fig, out_dir, f"gr_rho{rho:.2f}.png")
