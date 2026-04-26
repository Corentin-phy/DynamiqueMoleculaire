"""
Long-range (tail) corrections for a truncated Lennard-Jones potential.

Truncating the LJ pair potential at a finite cutoff ``r_c`` discards the
contribution of pairs at larger distances. Assuming ``g(r) = 1`` for
``r > r_c`` -- a clean assumption in the fluid phase -- the missing
contribution to the potential energy per particle and to the pressure
can be evaluated analytically:

.. math::

    \\frac{U_{\\text{LRC}}}{N}
    = \\frac{8 \\pi}{3} \\rho \\varepsilon \\sigma^3
      \\left[\\frac{1}{3}\\Big(\\frac{\\sigma}{r_c}\\Big)^9
             - \\Big(\\frac{\\sigma}{r_c}\\Big)^3\\right]

.. math::

    P_{\\text{LRC}}
    = \\frac{16 \\pi}{3} \\rho^2 \\varepsilon \\sigma^3
      \\left[\\frac{2}{3}\\Big(\\frac{\\sigma}{r_c}\\Big)^9
             - \\Big(\\frac{\\sigma}{r_c}\\Big)^3\\right]

These are the standard "tail corrections" found e.g. in Frenkel & Smit,
*Understanding Molecular Simulation*, eqs. (3.2.5)-(3.2.6). They are
applied *post hoc* to the raw NVE averages and never affect the dynamics
themselves.

Note on the force-shifted potential
-----------------------------------
The raw potential and pressure measured during the simulation use the
force-shifted form (continuous at ``r_c``), so they are slightly
different from the plain-truncated form on which these corrections are
derived. The systematic error introduced by mixing the two forms is of
order :math:`\\rho/r_c^9` and is absorbed in the noise of typical runs;
for high-precision work, switch to a plain (non-shifted) cutoff.
"""
from __future__ import annotations

import numpy as np


def lrc_energy_per_particle(
    rho: float, r_cutoff: float, epsilon: float = 1.0, sigma: float = 1.0
) -> float:
    """Tail correction to the potential energy per particle.

    Parameters
    ----------
    rho : float
        Number density.
    r_cutoff : float
        Cut-off distance.
    epsilon, sigma : float
        Lennard-Jones parameters (defaults: reduced units).

    Returns
    -------
    Per-particle correction. Multiply by ``N`` for the total.
    """
    s_rc = sigma / r_cutoff
    s_rc3 = s_rc ** 3
    s_rc9 = s_rc ** 9
    return (8.0 / 3.0) * np.pi * rho * epsilon * sigma ** 3 * (
        s_rc9 / 3.0 - s_rc3
    )


def lrc_pressure(
    rho: float, r_cutoff: float, epsilon: float = 1.0, sigma: float = 1.0
) -> float:
    """Tail correction to the pressure (standard LJ analytical formula)."""
    s_rc = sigma / r_cutoff
    s_rc3 = s_rc ** 3
    s_rc9 = s_rc ** 9
    return (16.0 / 3.0) * np.pi * rho ** 2 * epsilon * sigma ** 3 * (
        2.0 * s_rc9 / 3.0 - s_rc3
    )


def apply_long_range_corrections(
    rho: float,
    T: float,
    P_raw: float,
    E_pot_per_particle_raw: float,
    r_cutoff: float,
    epsilon: float = 1.0,
    sigma: float = 1.0,
) -> dict:
    """Return raw/corrected energy, pressure and compressibility factor Z.

    Convenience helper used by the simulation driver to expose both raw
    (truncated) and tail-corrected aggregates in :class:`SimulationResult`.
    """
    dU = lrc_energy_per_particle(rho, r_cutoff, epsilon, sigma)
    dP = lrc_pressure(rho, r_cutoff, epsilon, sigma)
    P_corr = P_raw + dP
    return {
        "P_raw": P_raw,
        "P_corr": P_corr,
        "U_per_particle_raw": E_pot_per_particle_raw,
        "U_per_particle_corr": E_pot_per_particle_raw + dU,
        "Z_raw": P_raw / (rho * T) if T > 0 else float("nan"),
        "Z_corr": P_corr / (rho * T) if T > 0 else float("nan"),
        "dU_per_particle": dU,
        "dP": dP,
    }
