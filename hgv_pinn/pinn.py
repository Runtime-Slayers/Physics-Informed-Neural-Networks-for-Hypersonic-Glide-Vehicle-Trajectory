"""
hgv_pinn.pinn
=============
Evaluates physics-informed constraints (differential equations) on atmospheric profiles.
"""

from __future__ import annotations

import numpy as np
from .atmosphere import USSA76_M0, USSA76_g0, USSA76_R


def compute_pinn_residuals(
    h_km: np.ndarray,
    rho: np.ndarray,
    T: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute PINN physics residuals for atmospheric density gradients.

    The differential constraint equation is:
        d(rho)/dh = - (rho * M * g) / (R * T)

    Parameters
    ----------
    h_km : ndarray
        Altitude array in kilometers.
    rho : ndarray
        Air density array in kg/m³.
    T : ndarray
        Temperature array in Kelvin.

    Returns
    -------
    drho_numerical : ndarray
        Numerical gradient of density with respect to altitude (per meter).
    drho_physics : ndarray
        Theoretical gradient of density from hydrostatic physics (per meter).
    residual : ndarray
        Difference representing the physics loss/residual.
    """
    h_km = np.asarray(h_km, dtype=float)
    rho = np.asarray(rho, dtype=float)
    T = np.asarray(T, dtype=float)

    # 1. Numerical gradient of density (h converted from km to meters)
    h_m = h_km * 1000.0
    drho_numerical = np.gradient(rho, h_m)

    # 2. Physics-based gradient
    drho_physics = -rho * USSA76_M0 * USSA76_g0 / (USSA76_R * T)

    # 3. Residual
    residual = drho_numerical - drho_physics
    return drho_numerical, drho_physics, residual
