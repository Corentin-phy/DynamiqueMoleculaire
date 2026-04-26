# =============================================================================
#  Makefile — Lennard-Jones molecular dynamics
# =============================================================================
#  Python is interpreted, so this Makefile only orchestrates the project:
#  install dependencies, run the simulations, run the test suite, clean.
#
#  Quick start:
#    make install       install runtime dependencies
#    make run           single state-point simulation (default rho, T)
#    make sweep         full (rho, T) phase-diagram sweep
#    make test          run the pytest suite
#    make clean         remove pycache and build artefacts
#    make distclean     also remove generated results/figures
#    make help          show this help
# =============================================================================

PYTHON      ?= python3
PIP         ?= $(PYTHON) -m pip
SCRIPTS_DIR := scripts
RESULTS_DIR := results
FIGURES_DIR := figures

# Pass extra args:   make run ARGS="--N 256 --rho 0.85 --T 0.7 --init fcc"
ARGS ?=

.DEFAULT_GOAL := help
.PHONY: help install install-dev run sweep animate test lint clean distclean

## help: show this help message
help:
	@echo ""
	@echo "Lennard-Jones MD — available targets:"
	@echo "  make install      install runtime dependencies (numpy, matplotlib)"
	@echo "  make install-dev  install dev dependencies (pytest, ruff)"
	@echo "  make run          single state-point simulation"
	@echo "  make sweep        full (rho, T) phase-diagram sweep"
	@echo "  make animate      run a simulation and show 3D animation"
	@echo "  make test         run pytest"
	@echo "  make lint         run ruff"
	@echo "  make clean        remove __pycache__ and build files"
	@echo "  make distclean    also remove generated results/ and figures/"
	@echo ""
	@echo "Use ARGS=\"...\" to forward CLI flags, e.g."
	@echo "  make run ARGS=\"--N 256 --rho 0.85 --T 0.7 --init fcc\""
	@echo ""

install:
	$(PIP) install -r requirements.txt

install-dev:
	$(PIP) install -e ".[dev]"

run:
	$(PYTHON) $(SCRIPTS_DIR)/run_main.py $(ARGS)

sweep:
	$(PYTHON) $(SCRIPTS_DIR)/run_phase_diagram.py $(ARGS)

animate:
	$(PYTHON) $(SCRIPTS_DIR)/run_main.py --animate $(ARGS)

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src tests scripts

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	rm -rf build dist *.egg-info src/*.egg-info .pytest_cache .ruff_cache
	@echo "Cleaned build artefacts."

distclean: clean
	rm -rf $(RESULTS_DIR) $(FIGURES_DIR)
	@echo "Cleaned generated results/ and figures/ as well."
