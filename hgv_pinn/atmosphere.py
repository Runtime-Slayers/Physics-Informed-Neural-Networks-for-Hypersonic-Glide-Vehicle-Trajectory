"""
hgv_pinn.atmosphere
===================
US Standard Atmosphere 1976 and NRLMSISE-00 thermosphere models.
"""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path
import numpy as np

logger = logging.getLogger(__name__)

# USSA76 Exact Constants
USSA76_H = [0.0, 11.0, 20.0, 32.0, 47.0, 51.0, 71.0, 86.0]      # km
USSA76_T = [288.15, 216.65, 216.65, 228.65, 270.65, 270.65, 214.65, 186.87]  # K
USSA76_L = [-6.5, 0.0, 1.0, 2.8, 0.0, -2.8, -2.0, 0.0]  # K/km lapse rates
USSA76_P0 = 101325.0   # Pa
USSA76_R  = 8.31432    # J/mol·K
USSA76_M0 = 0.0289644  # kg/mol
USSA76_g0 = 9.80665    # m/s²


def ussa76_density(h_km: float) -> tuple[float, float, float]:
    """Compute atmospheric density, temperature, and pressure using the US Standard Atmosphere 1976.

    Parameters
    ----------
    h_km : float
        Altitude in kilometers (0 to 86 km).

    Returns
    -------
    rho : float
        Density in kg/m³.
    T : float
        Temperature in Kelvin.
    P : float
        Pressure in Pascals.
    """
    h_km = float(h_km)
    
    # Determine which layer we are in
    layer = 0
    for i in range(len(USSA76_H) - 1):
        if h_km >= USSA76_H[i]:
            layer = i
            
    Hb = USSA76_H[layer]
    Tb = USSA76_T[layer]
    Lb = USSA76_L[layer]

    # Precalculate boundary pressures
    P_layers = [USSA76_P0]
    for i in range(1, len(USSA76_H)):
        Lb_i = USSA76_L[i - 1]
        Tb_i = USSA76_T[i - 1]
        dH = USSA76_H[i] - USSA76_H[i - 1]
        
        if abs(Lb_i) < 1e-6:
            # Isothermal layer
            P_next = P_layers[-1] * np.exp(-USSA76_g0 * USSA76_M0 * dH * 1000.0 / (USSA76_R * Tb_i))
        else:
            # Non-isothermal layer
            P_next = P_layers[-1] * (Tb_i / (Tb_i + Lb_i * dH)) ** (USSA76_g0 * USSA76_M0 / (USSA76_R * Lb_i * 0.001))
        P_layers.append(P_next)

    Pb = P_layers[layer]
    T = Tb + Lb * (h_km - Hb)
    
    if abs(Lb) < 1e-6:
        P = Pb * np.exp(-USSA76_g0 * USSA76_M0 * (h_km - Hb) * 1000.0 / (USSA76_R * Tb))
    else:
        P = Pb * (Tb / T) ** (USSA76_g0 * USSA76_M0 / (USSA76_R * Lb * 0.001))

    rho = P * USSA76_M0 / (USSA76_R * T)
    return float(rho), float(T), float(P)


def speed_of_sound_ussa76(T_K: float) -> float:
    """Compute speed of sound using USSA76 relations.

    a = sqrt(γ * R * T / M)
    """
    gamma = 1.4
    return float(np.sqrt(gamma * USSA76_R * T_K / USSA76_M0))


def fetch_nrlmsise(
    cache_dir: Path | None = None,
    year: int = 2003,
    doy: int = 301,
    hour: int = 6,
    lat: float = 35.0,
    lon: float = -106.0,
    alt: float = 100.0,
    f107: float = 169.0,
    ap: int = 7,
) -> str | None:
    """Fetch NRLMSISE-00 output from CCMC REST API with local caching.

    Parameters
    ----------
    cache_dir : Path, optional
        Path to local caching directory.
    year, doy, hour, lat, lon, alt, f107, ap : numeric
        NRLMSISE configuration coordinates.

    Returns
    -------
    str or None
        CCMC CSV response or None if request fails.
    """
    url = (
        f"https://ccmc.gsfc.nasa.gov/cgi-bin/modelweb/models/nrlmsise00.pl"
        f"?year={year}&doy={doy}&hour={hour}&lat={lat}&lon={lon}"
        f"&alt={alt}&f107A={f107}&f107={f107}&ap={ap}&format=csv"
    )
    
    cache_file = None
    if cache_dir is not None:
        cache_file = cache_dir / f"nrlmsise_{alt}km.csv"
        if cache_file.exists():
            return cache_file.read_text(encoding="utf-8", errors="ignore")

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as r:
            data = r.read().decode("utf-8", errors="ignore")
        if cache_file is not None:
            cache_file.write_text(data, encoding="utf-8")
        return data
    except Exception as e:
        logger.warning(f"CCMC query failed: {e}")
        return None
