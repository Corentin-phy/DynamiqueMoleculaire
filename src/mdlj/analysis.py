"""
Statistical-mechanics observables: g(r), S(k), MSD, Maxwell-Boltzmann,
diffusion coefficient and a coarse "local order" indicator.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from .pbc import pairwise_min_image


# ---------------------------------------------------------------------------
# Radial distribution function g(r)
# ---------------------------------------------------------------------------


def radial_distribution_function(
    pos: np.ndarray, L: float, r_max: float, dr: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Radial distribution function g(r) on a single configuration.

    The histogram is built from unique pairs (i < j); the canonical
    factor of 2 then converts pair counts to the doubly-counted
    convention used in g(r).

    Returns
    -------
    r_centers : (Nbins,) array
    g_r : (Nbins,) array
    """
    N = len(pos)
    rho = N / L ** 3

    delta = pairwise_min_image(pos, L)            # (N, N, 3)
    r2 = np.sum(delta ** 2, axis=-1)              # (N, N)

    i_idx, j_idx = np.triu_indices(N, k=1)
    r_all = np.sqrt(r2[i_idx, j_idx])

    bins = np.arange(0.0, r_max + dr, dr)
    hist, _ = np.histogram(r_all, bins=bins)

    r_centers = 0.5 * (bins[:-1] + bins[1:])
    shell_volumes = 4.0 * np.pi * r_centers ** 2 * dr

    g_r = 2.0 * hist.astype(float) / (rho * shell_volumes * N)
    return r_centers, g_r


# ---------------------------------------------------------------------------
# Maxwell-Boltzmann (analytical reference)
# ---------------------------------------------------------------------------


def maxwell_boltzmann(v: np.ndarray, T: float) -> np.ndarray:
    """Maxwell-Boltzmann speed distribution f(|v|) for a 3D gas (m = 1)."""
    return 4.0 * np.pi * v ** 2 * (1.0 / (2.0 * np.pi * T)) ** 1.5 * np.exp(
        -v ** 2 / (2.0 * T)
    )


# ---------------------------------------------------------------------------
# Static structure factor S(k)
# ---------------------------------------------------------------------------


def structure_factor(
    pos: np.ndarray, L: float, k_max: float = 10.0, n_k: int = 50
) -> Tuple[np.ndarray, np.ndarray]:
    """Isotropic static structure factor

        S(k) = (1/N) sum_i sum_j cos(k * |r_ij|)

    Useful as a phase-identifier:
      - solid  : sharp peaks at characteristic k values
      - liquid : a broad first peak that decays towards 1
      - gas    : S(k) ~ 1
    """
    N = len(pos)
    k_vals = np.linspace(0.0, k_max, n_k)

    delta = pairwise_min_image(pos, L)
    r_ij = np.sqrt(np.sum(delta ** 2, axis=-1)).ravel()

    S_k = np.sum(
        np.cos(k_vals[:, np.newaxis] * r_ij[np.newaxis, :]), axis=1
    ) / N
    return k_vals, S_k


# ---------------------------------------------------------------------------
# Mean squared displacement (and diffusion coefficient)
# ---------------------------------------------------------------------------


def mean_squared_displacement(trajectory: Sequence[np.ndarray]) -> np.ndarray:
    """Mean squared displacement of the positions in ``trajectory``.

    The trajectory must contain *unwrapped* positions (i.e. the cumulative
    displacement obtained by removing the PBC jumps step by step).

    The MSD is the standard physical definition

        MSD(t) = < |r(t) - r(0)|^2 >

    that is, **the squared displacement is summed over the three Cartesian
    components and only then averaged over particles**.

    Notes
    -----
    The original (L3) implementation accidentally averaged over *both*
    components and particles, returning MSD/3.  This routine fixes that
    factor of three and the diffusion coefficient is now correct.
    """
    traj = np.asarray(trajectory)
    if traj.ndim != 3 or traj.shape[2] != 3:
        raise ValueError(
            "trajectory must be a sequence of (N, 3) arrays."
        )

    r0 = traj[0]
    # squared distance per particle, per frame: shape (T, N)
    sq = np.sum((traj - r0[np.newaxis, :, :]) ** 2, axis=2)
    return sq.mean(axis=1)


def diffusion_coefficient(
    times: np.ndarray, msd: np.ndarray, fit_range: Tuple[float, float] = (0.25, 0.75)
) -> float:
    """Self-diffusion coefficient D from a linear fit of MSD vs t.

    Einstein relation in 3D: ``MSD = 6 D t``.  The fit is performed on the
    central window ``fit_range`` (fractions of the trajectory) to avoid the
    initial ballistic regime and the late-time noise.
    """
    n = len(times)
    lo = int(fit_range[0] * n)
    hi = int(fit_range[1] * n)
    if hi - lo < 2:
        raise ValueError("Fit range too narrow.")
    slope, _ = np.polyfit(times[lo:hi], msd[lo:hi], 1)
    return slope / 6.0


# ---------------------------------------------------------------------------
# Equilibration heuristic
# ---------------------------------------------------------------------------


def identify_equilibration(
    energies: np.ndarray, threshold: float = 0.02, tail_frac: float = 0.2
) -> int:
    """Return the first step at which the energy stays within ``threshold``
    of its mean value over the last ``tail_frac`` of the trajectory.

    Robust for short trajectories: the reference window adapts to the
    series length instead of always taking the last 100 points.
    """
    energies = np.asarray(energies, dtype=float)
    n = len(energies)
    if n == 0:
        return 0

    tail_len = max(1, int(tail_frac * n))
    E_ref = float(np.mean(energies[-tail_len:]))
    if E_ref == 0.0:
        # Fall back to absolute threshold
        err = np.abs(energies)
    else:
        err = np.abs(energies - E_ref) / abs(E_ref)

    inside = np.where(err < threshold)[0]
    return int(inside[0]) if inside.size else n // 2


# ---------------------------------------------------------------------------
# Local order parameter (vectorised)
# ---------------------------------------------------------------------------


def local_order_parameter(
    pos: np.ndarray, L: float, r_cutoff: float = 1.5
) -> np.ndarray:
    """For every particle, count neighbours within ``r_cutoff`` (PBC-aware).

    ~12 → solid (close-packed), ~10 → liquid, < 5 → gas.

    Vectorised: O(N^2) NumPy instead of the original Python double loop.
    """
    delta = pairwise_min_image(pos, L)
    r2 = np.sum(delta ** 2, axis=-1)
    np.fill_diagonal(r2, np.inf)
    return np.sum(r2 < r_cutoff ** 2, axis=1).astype(float)
