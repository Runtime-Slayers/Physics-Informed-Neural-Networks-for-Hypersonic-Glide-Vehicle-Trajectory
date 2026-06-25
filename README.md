# Hypersonic Glide Vehicle Trajectory PINN

[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CI](https://github.com/Runtime-Slayers/Physics-Informed-Neural-Networks-for-Hypersonic-Glide-Vehicle-Trajectory/actions/workflows/ci.yml/badge.svg)](https://github.com/Runtime-Slayers/Physics-Informed-Neural-Networks-for-Hypersonic-Glide-Vehicle-Trajectory/actions)

This repository contains the **`hgv_pinn`** Python package — a physics-informed neural network (PINN) framework for hypersonic glide vehicle (HGV) trajectory skip-glide dynamics and atmospheric constraint verification.

---

## Technical Summary

Hypersonic flight profiles are highly sensitive to atmospheric densities. This package implements:
1. **USSA76 Model**: Exact piecewise lapse rate atmosphere (0–86 km).
2. **CCMC NRLMSISE-00 API**: Live space weather thermospheric density queries.
3. **3-DOF dynamics**: Flight path angle, downrange, skip-glide integration.
4. **DKR Heating**: Stagnation convective heating estimates.
5. **PINN Constraints**: Evaluates density gradient hydrostatic physics residuals:

$$\frac{d\rho}{dh} = -\frac{\rho \cdot M_0 \cdot g}{R \cdot T}$$

---

## Installation

```bash
# Clone the repository
git clone https://github.com/Runtime-Slayers/Physics-Informed-Neural-Networks-for-Hypersonic-Glide-Vehicle-Trajectory.git
cd Physics-Informed-Neural-Networks-for-Hypersonic-Glide-Vehicle-Trajectory

# Install package in editable mode
pip install -e .
```

---

## Quick Start

```python
from hgv_pinn import HGVTrajectorySolver, ussa76_density

# Solve 3-DOF entry trajectory
solver = HGVTrajectorySolver(mass=1200.0)
traj = solver.solve(h0=80000.0, v0=6500.0)

print(f"Total Skip-Glide range: {traj[-1]['range_km']:.1f} km")

# Query density at 40km altitude
rho, Temp, Pres = ussa76_density(40.0)
print(f"Density: {rho:.4e} kg/m3")
```

---

## Run Trajectory Experiment

Run the trajectory skip-glide solver and calculate the PINN physical residuals:
```bash
python experiments/p24_real_data.py
```

Plots and JSON logs will be written to `figures_p24/`.

---

## Run Tests

```bash
pytest tests/ -v
```

---

## Citations

```bibtex
@book{bertin2006hypersonic,
  title={Hypersonic aerothermodynamics},
  author={Bertin, John J and Cummings, Russell M},
  year={2006},
  publisher={American Institute of Aeronautics and Astronautics}
}

@article{ussa76,
  title={U.S. Standard Atmosphere, 1976},
  author={NOAA and NASA and USAF},
  journal={NOAA-S/T 76-1562, Washington, D.C.},
  year={1976}
}
```

---

## License
[MIT](LICENSE) © Runtime-Slayers