"""
hgv_pinn.heating
================
Aerodynamic heating models for hypersonic flight regimes.
"""

from __future__ import annotations

import numpy as np


def compute_stagnation_heating(
    rho: float | np.ndarray,
    v: float | np.ndarray,
    nose_radius_m: float = 0.15,
) -> float | np.ndarray:
    """Compute hypersonic stagnation heat flux using the Detra-Kemp-Riddell (DKR) approximation.

    Parameters
    ----------
    rho : float or ndarray
        Atmospheric air density in kg/m³.
    v : float or ndarray
        Vehicle flight velocity in m/s.
    nose_radius_m : float
        Nose radius of the blunt body in meters (default 0.15 m).

    Returns
    -------
    q_heat : float or ndarray
        Stagnation heat flux in W/m².
    """
    # Detra-Kemp-Riddell fit: q = C * sqrt(rho/Rn) * v^3.05
    coefficient = 1.83e-4
    return coefficient * np.sqrt(rho / nose_radius_m) * (v ** 3.05)
