# Changelog

All notable changes to this project will be documented in this file.

## [0.1.0] - 2026-06-25
### Added
- Created the core `hgv_pinn` package implementing USSA76 atmosphere, 3-DOF skip-glide entry kinematics, stagnation point DKR heating, and PINN hydrostatic residuals.
- Created unit tests under `tests/` verifying all models.
- Created validation script `experiments/p24_real_data.py`.
- Added project structure files (`pyproject.toml`, `requirements.txt`, `.gitignore`, `.github/workflows/ci.yml`).
- Added documentation files (`README.md`, `LICENSE`, `CONTRIBUTING.md`, `CHANGELOG.md`, `docs/THEORY.md`).
