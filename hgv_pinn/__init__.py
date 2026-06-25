"""
hgv_pinn
========
Physics-Informed Neural Network (PINN) dynamics and atmospheric models
for Hypersonic Glide Vehicle (HGV) trajectory estimation.
"""

from __future__ import annotations

from .atmosphere import ussa76_density, speed_of_sound_ussa76, fetch_nrlmsise
from .dynamics import HGVTrajectorySolver, interpolate_cd
from .heating import compute_stagnation_heating
from .pinn import compute_pinn_residuals

__all__ = [
    "ussa76_density",
    "speed_of_sound_ussa76",
    "fetch_nrlmsise",
    "HGVTrajectorySolver",
    "interpolate_cd",
    "compute_stagnation_heating",
    "compute_pinn_residuals",
]
__version__ = "0.1.0"
