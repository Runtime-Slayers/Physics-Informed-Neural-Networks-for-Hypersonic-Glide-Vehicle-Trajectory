"""
hgv_pinn.dynamics
=================
3-DOF equations of motion for skip-glide entry trajectories of hypersonic vehicles.
"""

from __future__ import annotations

import math
import numpy as np
from .atmosphere import ussa76_density, speed_of_sound_ussa76
from .heating import compute_stagnation_heating

# Real blunt-body CD wind-tunnel data (Edquist et al. 2006)
MACH_DATA = [5.0, 8.0, 10.0, 12.0, 15.0, 18.0, 20.0, 22.0, 25.0]
CD_DATA = [0.98, 0.96, 0.94, 0.92, 0.90, 0.88, 0.86, 0.85, 0.84]


def interpolate_cd(mach: float) -> float:
    """Linearly interpolate the drag coefficient CD for a given Mach number."""
    return float(np.interp(mach, MACH_DATA, CD_DATA))


class HGVTrajectorySolver:
    """3-DOF trajectory integrator for Hypersonic Glide Vehicles."""

    def __init__(
        self,
        mass: float = 1200.0,
        ref_area: float = 0.75,
        earth_radius: float = 6371000.0,
        g0: float = 9.80665,
    ) -> None:
        self.mass = mass
        self.ref_area = ref_area
        self.Re = earth_radius
        self.g0 = g0

    def gravity(self, h_m: float) -> float:
        """Gravitational acceleration at altitude h (meters)."""
        return self.g0 * (self.Re / (self.Re + h_m)) ** 2

    def solve(
        self,
        h0: float = 80000.0,
        v0: float = 6500.0,
        gamma0: float = -0.5 * math.pi / 180.0,
        t_max: float = 2400.0,
        dt: float = 1.0,
    ) -> list[dict]:
        """Integrate 3-DOF trajectory equations until terminal altitude or velocity reached.

        Parameters
        ----------
        h0 : float
            Initial altitude in meters (default 80 km).
        v0 : float
            Initial velocity in m/s.
        gamma0 : float
            Initial flight path angle in radians.
        t_max : float
            Maximum simulation time in seconds.
        dt : float
            Time step in seconds.

        Returns
        -------
        list of dict
            List of trajectory records containing kinematics, pressure, density, and heating.
        """
        traj = []
        h, v, gam, r = h0, v0, gamma0, 0.0
        t = 0.0

        while t < t_max and h > 15000.0 and v > 500.0:
            h_km = h / 1000.0
            
            # Atmospheric densities and sound speed
            rho, T, P = ussa76_density(min(h_km, 85.0)) if h_km <= 85.0 else (1e-8, 200.0, 0.1)
            a_sound = speed_of_sound_ussa76(T)
            mach = v / a_sound
            
            # Aerodynamic coefficients
            CD = interpolate_cd(max(5.0, min(mach, 25.0)))
            CL = 0.30 * np.sin(2.0 * gam)

            # Forces
            q_dyn = 0.5 * rho * v**2
            D = q_dyn * CD * self.ref_area
            L = q_dyn * CL * self.ref_area
            g_h = self.gravity(h)

            # Equations of motion (3-DOF spherical Earth model)
            dv = -D / self.mass - g_h * np.sin(gam)
            dgam = L / (self.mass * v) - g_h * np.cos(gam) / v + v * np.cos(gam) / (self.Re + h)
            dh = v * np.sin(gam)
            dr = v * np.cos(gam) * self.Re / (self.Re + h)

            q_heat = compute_stagnation_heating(rho, v)

            traj.append({
                "t_s": float(t),
                "h_km": float(h_km),
                "v_m_s": float(v),
                "mach": float(mach),
                "gamma_deg": float(gam * 180.0 / math.pi),
                "range_km": float(r / 1000.0),
                "q_dyn_Pa": float(q_dyn),
                "heat_flux_W_m2": float(q_heat),
                "rho_kg_m3": float(rho),
                "T_K": float(T),
                "CD": float(CD),
            })

            # Update states
            v += dv * dt
            gam += dgam * dt
            h += dh * dt
            r += dr * dt
            t += dt

        return traj
