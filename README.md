# Lennard-Jones Molecular Dynamics

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![NumPy](https://img.shields.io/badge/NumPy-vectorized-013243?logo=numpy)](https://numpy.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-3.7%2B-11557c?logo=matplotlib)](https://matplotlib.org/)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230)](https://github.com/astral-sh/ruff)

A 3D classical molecular-dynamics code for a Lennard-Jones fluid, written in
pure NumPy. Originally a third-year (L3) numerical-physics project at
Université Lyon 1, refactored into a small but production-grade Python
package.

The simulation explores the LJ phase diagram (gas / liquid / solid),
measures equilibrium and dynamical observables (g(r), MSD, S(k), Maxwell-
Boltzmann distribution, equation of state), and validates the integrator
through energy-conservation diagnostics.

<p align="center">
  <img src="docs/figures/configuration_3d.png" width="45%" alt="Final 3D configuration coloured by speed">
  <img src="docs/figures/gr_multi_T.png"      width="45%" alt="Radial distribution g(r) across temperatures">
</p>

---

## Highlights

- **Velocity-Verlet** symplectic integrator with **Berendsen** thermostat
- **Lennard-Jones** potential, *force-shifted* at the cutoff (continuous
  energy *and* force, no impulsive cutoff artefacts)
- **Periodic boundary conditions** with the minimum-image convention
- Vectorised NumPy implementation; **neighbour list** with skin buffer,
  with an O(N) **linked-cell** backend that auto-engages at large N
- Two initial configurations: random rejection sampling **or face-centred
  cubic** lattice — required to study the solid phase
- Full statistical-mechanics observables: $g(r)$, $S(k)$, $\langle |r(t)
  - r(0)|^2\rangle$, Maxwell-Boltzmann fit, virial pressure, compressibility
  factor $Z = P / (\rho k_B T)$, self-diffusion coefficient $D$
- **Long-range tail corrections** for energy and pressure (analytical,
  applied post-hoc to the truncated NVE averages)
- Numerical diagnostics: energy drift, time-step validity check, PBC
  audit
- Two CLIs: single-state-point run and full $(\rho, T)$ phase-diagram
  sweep

---

## Installation

Requires Python 3.10+.

```bash
git clone https://github.com/CorentinMary/DynamiqueMoleculaire.git
cd DynamiqueMoleculaire
make install
```

Or, for an editable install (recommended for development):

```bash
pip install -e ".[dev]"
```

---

## Quick start

```bash
# Single state point with default parameters (rho = 0.6, T = 1.3, N = 500)
make run

# Custom parameters
python scripts/run_main.py --N 256 --rho 0.85 --T 0.7 --init fcc

# Sweep the (rho, T) plane
make sweep

# Single-point simulation with a 3D animation at the end
make animate
```

All numerical results are written to `results/` (gnuplot-friendly tab-
separated text), all plots to `figures/` (300 dpi PNG).

---

## Theory in two equations

The Lennard-Jones potential

$$
U_{\rm LJ}(r) = 4\,\varepsilon\!\left[\left(\frac{\sigma}{r}\right)^{12} -
\left(\frac{\sigma}{r}\right)^{6}\right]
$$

is integrated by velocity-Verlet:

$$
\begin{aligned}
\mathbf r_{t+\Delta t} &= \mathbf r_t + \mathbf v_t\,\Delta t +
  \tfrac{1}{2}\,\mathbf a_t\,\Delta t^2 \\[4pt]
\mathbf v_{t+\Delta t} &= \mathbf v_t +
  \tfrac{1}{2}\,(\mathbf a_t + \mathbf a_{t+\Delta t})\,\Delta t.
\end{aligned}
$$

All quantities are reported in Lennard-Jones reduced units
($\varepsilon = \sigma = m = k_B = 1$).

---

## Reproducing the figures

The `docs/figures/` directory contains the same plots as in the original
project report. They can be reproduced exactly with:

```bash
make sweep ARGS="--N 500 --steps 2000 5000"
```

A few representative results from the default sweep:

| Compressibility factor $Z(T)$ | Maxwell-Boltzmann (validation) |
|---|---|
| ![Z vs T](docs/figures/Z_vs_T.png) | ![Maxwell-Boltzmann](docs/figures/maxwell.png) |

| Static structure factor $S(k)$ | Mean squared displacement |
|---|---|
| ![S(k)](docs/figures/structure_factor.png) | ![MSD](docs/figures/msd.png) |

The full report, with the physics derivations, methodological choices and
results discussion, is available at
[`docs/report_molecular_dynamics_LJ.pdf`](docs/report_molecular_dynamics_LJ.pdf).

---

## Repository layout

```
DynamiqueMoleculaire/
├── src/mdlj/                  Core package
│   ├── params.py              Immutable SimulationParams dataclass
│   ├── pbc.py                 Periodic boundaries, minimum image
│   ├── particles.py           Random / FCC initialisation, kinetics, T
│   ├── forces.py              LJ potential, neighbour list, forces
│   ├── integrator.py          Verlet step, Berendsen thermostat, P
│   ├── cell_list.py           O(N) linked-cell neighbour decomposition
│   ├── analysis.py            g(r), S(k), MSD, D, Maxwell-Boltzmann
│   ├── long_range.py          LJ tail corrections (energy + pressure)
│   ├── diagnostics.py         Energy drift, dt validity, PBC audit
│   ├── simulation.py          End-to-end driver, SimulationResult
│   ├── io.py                  Save / load .dat files
│   └── plotting.py            All matplotlib helpers
├── scripts/
│   ├── run_main.py            Single (rho, T) simulation CLI
│   └── run_phase_diagram.py   (rho, T) sweep CLI
├── tests/                     Pytest suite (PBC, LJ, integrator, MSD)
├── examples/quickstart.py     Minimal Python-API example
├── docs/
│   ├── report_molecular_dynamics_LJ.pdf
│   ├── latex/                 Source files of the report
│   └── figures/               Showcase plots
├── pyproject.toml             Installable package
├── requirements.txt
├── Makefile
├── LICENSE                    MIT
└── README.md
```

---

## Python API

For users who want to drive the simulation programmatically:

```python
from mdlj import SimulationParams, run_simulation

params = SimulationParams(n_particles=500, rho=0.6, T_target=1.3,
                          n_therm_steps=2000, n_prod_steps=5000)

result = run_simulation(params, init="random", verbose=True)

print(f"T = {result.T_mean:.3f}")
print(f"P (raw)        = {result.P_mean:.3f}")
print(f"P (tail-corr.) = {result.P_mean_lrc:.3f}")
print(f"Z (raw)        = {result.Z:.3f}")
print(f"Z (tail-corr.) = {result.Z_lrc:.3f}")
print(f"D              = {result.D:.4f}")
```

See [`examples/quickstart.py`](examples/quickstart.py) for a complete
end-to-end script.

---

## Numerical methods, in one paragraph

Forces are computed pairwise with a force-shifted Lennard-Jones
potential truncated at $r_c = 2.5\,\sigma$, so that both the potential
energy and the force vanish continuously at the cutoff and no spurious
impulse is delivered when a pair crosses it. Pairs are pre-screened by
a Verlet neighbour list with a skin buffer $\delta = 0.3\,\sigma$,
rebuilt every five steps. The integrator is velocity-Verlet, symplectic
and second-order accurate; energy drift typically stays below 0.5 % over
$5\,000$ production steps with $\Delta t = 8 \times 10^{-4}$ in reduced
units. Equilibration uses a Berendsen thermostat with coupling time
$\tau_T = 0.1$, after which the thermostat is switched off and the
production stage runs in the NVE ensemble.

---

## Tests

```bash
make test
```

The suite covers PBC correctness, LJ potential / force at known
distances, conservation of momentum after `init_velocities`, MSD on a
synthetic trajectory, and short-run energy conservation.

---

## License

[MIT](LICENSE) © Corentin Mary

If you use this code for teaching or research, a citation or an issue
saying so is appreciated.
