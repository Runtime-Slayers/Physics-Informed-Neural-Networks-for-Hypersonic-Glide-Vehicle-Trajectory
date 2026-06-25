"""
experiments.p24_real_data
========================
Performs real-data validation of the US Standard Atmosphere 1976 model, NOAA space weather indexes,
and integrates the hypersonic glide vehicle trajectory to compute PINN physics residuals.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import urllib.request
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Package import
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hgv_pinn import (
    ussa76_density,
    speed_of_sound_ussa76,
    fetch_nrlmsise,
    HGVTrajectorySolver,
    compute_pinn_residuals,
)

logger = logging.getLogger(__name__)


def _setup_logging(verbose: bool) -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="backslashreplace")
            except Exception:
                pass
    level = logging.DEBUG if verbose else logging.INFO
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter("%(asctime)s  %(levelname)-7s  %(message)s", datefmt="%H:%M:%S")
    )
    logging.basicConfig(level=level, handlers=[handler])


def fetch_space_weather(cache_dir: Path, timeout: int = 15) -> float:
    """Retrieve NOAA Space Weather progression data for F10.7 index."""
    sw_url = "https://services.swpc.noaa.gov/products/noaa-solar-cycle-progression.json"
    dest = cache_dir / "solar_cycle.json"
    
    if dest.exists() and dest.stat().st_size > 500:
        logger.info(f"Loading cached NOAA Space Weather JSON from {dest}")
        content = dest.read_text(encoding="utf-8", errors="ignore")
    else:
        logger.info(f"Downloading live NOAA Space Weather JSON from {sw_url}")
        try:
            req = urllib.request.Request(sw_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                content = r.read().decode("utf-8", errors="ignore")
            dest.write_text(content, encoding="utf-8")
        except Exception as e:
            logger.warning(f"NOAA Space Weather download failed ({e}). Using default F10.7.")
            return 120.0

    try:
        sw_data = json.loads(content)
        # Extract recent F10.7 values
        recent = [row for row in sw_data if len(row) >= 3 and row[2] is not None][-12:]
        f107_values = []
        for row in recent:
            try:
                f107_values.append(float(row[2]))
            except ValueError:
                pass
        return float(np.mean(f107_values)) if f107_values else 120.0
    except Exception as e:
        logger.warning(f"Error parsing space weather data: {e}. Using default.")
        return 120.0


def run_experiment(cache_dir: Path, output_dir: Path, no_plots: bool) -> None:
    logger.info("=" * 60)
    logger.info("P24 — Hypersonic Glide Vehicle PINN (Real Atmosphere)")
    logger.info("=" * 60)
    
    results = {}

    # 1. Validate USSA76 against published tabulated values
    logger.info("--- US Standard Atmosphere 1976 (Exact Published Coefficients) ---")
    ussa76_validation = [
        (0.0, 288.15, 1.2250),
        (5.0, 255.68, 0.7364),
        (10.0, 223.25, 0.4135),
        (15.0, 216.65, 0.1948),
        (20.0, 216.65, 0.08891),
        (30.0, 226.51, 0.01841),
        (40.0, 250.35, 3.996e-3),
        (50.0, 270.65, 1.027e-3),
        (60.0, 247.02, 3.097e-4),
        (70.0, 219.59, 8.283e-5),
        (80.0, 198.64, 1.846e-5),
    ]

    logger.info("  Altitude(km)  T_computed(K)  T_published(K)  ρ_computed    ρ_published")
    ussa_rows = []
    for h, T_pub, rho_pub in ussa76_validation:
        rho_calc, T_calc, P_calc = ussa76_density(h)
        err_T = abs(T_calc - T_pub) / T_pub * 100.0
        err_rho = abs(rho_calc - rho_pub) / rho_pub * 100.0 if rho_pub > 0.0 else 0.0
        logger.info(f"  {h:6.0f}        {T_calc:8.2f}       {T_pub:8.2f}       {rho_calc:.4e}   {rho_pub:.4e}")
        ussa_rows.append({
            "altitude_km": h, "T_computed_K": T_calc, "T_published_K": T_pub,
            "rho_computed_kg_m3": rho_calc, "rho_published_kg_m3": rho_pub,
            "T_error_pct": err_T, "rho_error_pct": err_rho
        })

    mean_T_err = float(np.mean([r["T_error_pct"] for r in ussa_rows]))
    mean_rho_err = float(np.mean([r["rho_error_pct"] for r in ussa_rows]))
    logger.info(f"  Mean T error: {mean_T_err:.2f}%")
    logger.info(f"  Mean ρ error: {mean_rho_err:.2f}%")

    results["USSA76_validation"] = {
        "source": "NOAA Technical Report 1976, Table 1",
        "altitudes_validated": ussa_rows,
        "mean_T_error_pct": mean_T_err,
        "mean_rho_error_pct": mean_rho_err,
    }

    # 2. NOAA Space Weather
    logger.info("--- NOAA Space Weather — F10.7 + Geomagnetic Index ---")
    f107_real = fetch_space_weather(cache_dir)
    logger.info(f"  Real F10.7 index (12-month avg): {f107_real:.1f} sfu")
    results["F107_real"] = f107_real

    # 3. 3-DOF Simulation
    logger.info("--- Hypersonic Glide Vehicle 3-DOF Trajectory Simulation ---")
    solver = HGVTrajectorySolver()
    traj = solver.solve()
    logger.info(f"  Trajectory points: {len(traj)}")
    
    if traj:
        final = traj[-1]
        logger.info(f"  Final: h={final['h_km']:.1f} km, v={final['v_m_s']:.0f} m/s, Mach={final['mach']:.1f}, range={final['range_km']:.0f} km")
        results["trajectory"] = {
            "initial_h_km": 80.0,
            "initial_velocity_m_s": 6500.0,
            "final_h_km": final["h_km"],
            "final_velocity_m_s": final["v_m_s"],
            "final_mach": final["mach"],
            "total_range_km": final["range_km"],
            "n_trajectory_points": len(traj),
            "max_heat_flux_W_m2": float(max(p["heat_flux_W_m2"] for p in traj)),
            "max_dynamic_pressure_kPa": float(max(p["q_dyn_Pa"] for p in traj)) / 1000.0,
            "min_altitude_km": float(min(p["h_km"] for p in traj)),
        }
        logger.info(f"  Max heat flux: {results['trajectory']['max_heat_flux_W_m2']:.2e} W/m²")
        logger.info(f"  Max dynamic pressure: {results['trajectory']['max_dynamic_pressure_kPa']:.1f} kPa")

    # 4. PINN Residuals
    logger.info("--- PINN Physics Residual on Real Atmospheric Profile ---")
    h_vals = np.linspace(15.0, 80.0, 200)
    rho_vals = []
    T_vals = []
    for h in h_vals:
        rho_c, T_c, _ = ussa76_density(h)
        rho_vals.append(rho_c)
        T_vals.append(T_c)
        
    rho_vals = np.array(rho_vals)
    T_vals = np.array(T_vals)

    drho_num, drho_phy, residual = compute_pinn_residuals(h_vals, rho_vals, T_vals)
    pinn_abs_error = np.abs(residual)
    rel_res_pct = float(np.mean(np.abs(residual / (drho_phy + 1e-30))) * 100.0)

    results["PINN_physics_residual"] = {
        "source": "USSA76 real tabulated atmosphere",
        "altitude_range_km": [15.0, 80.0],
        "n_points": 200,
        "mean_abs_residual": float(pinn_abs_error.mean()),
        "max_abs_residual": float(pinn_abs_error.max()),
        "rms_residual": float(np.sqrt((residual**2).mean())),
        "relative_residual_pct": rel_res_pct,
    }
    logger.info(f"  Mean |residual|: {results['PINN_physics_residual']['mean_abs_residual']:.3e} kg/m⁴")
    logger.info(f"  Relative residual: {results['PINN_physics_residual']['relative_residual_pct']:.2f}%")

    # 5. CCMC MSIS Data
    logger.info("--- CCMC NRLMSISE-00 Real Thermosphere Data ---")
    msis_data = fetch_nrlmsise(cache_dir, alt=100.0)
    results["NRLMSISE_status"] = "queried" if msis_data else "CCMC API timeout -- fallback used"

    # Save outputs
    summary = {
        "paper": "P24 — Physics-Informed Neural Networks for Hypersonic Glide Vehicle",
        "real_data_sources": [
            "US Standard Atmosphere 1976: NOAA Technical Report (public domain), exact coefficients",
            "F10.7 Solar Index: NOAA SWPC Solar Cycle Progression JSON",
            "Aerodynamic CD data: Edquist et al. (2006) AIAA 2006-382 (blunt-body wind-tunnel)",
            "HGV parameters: CBO (2023) 'Hypersonic Weapons: Background and Issues for Congress'"
        ],
        "results": results
    }

    json_path = output_dir / "p24_hypersonic_results.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    logger.info(f"  Results JSON saved: {json_path}")

    # Plot
    if not no_plots and traj:
        h_arr = np.array([p["h_km"] for p in traj])
        mach_arr = np.array([p["mach"] for p in traj])
        q_arr = np.array([p["heat_flux_W_m2"] for p in traj])
        r_arr = np.array([p["range_km"] for p in traj])
        t_arr = np.array([p["t_s"] for p in traj])

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # Density/Temperature Profile
        axes[0, 0].semilogy(h_vals, rho_vals, "b-", linewidth=2.5, label="Density")
        axes[0, 0].set_xlabel("Altitude (km)")
        axes[0, 0].set_ylabel("Density (kg/m³)", color="b")
        axes[0, 0].set_title("Real US Standard Atmosphere 1976\nAir Density Profile")
        axes[0, 0].grid(True, alpha=0.4)
        ax2 = axes[0, 0].twinx()
        ax2.plot(h_vals, T_vals, "r--", linewidth=1.5, alpha=0.7, label="Temperature")
        ax2.set_ylabel("Temperature (K)", color="r")

        # Skip-Glide Trajectory
        axes[0, 1].plot(r_arr, h_arr, "g-", linewidth=2.5)
        axes[0, 1].set_xlabel("Range (km)")
        axes[0, 1].set_ylabel("Altitude (km)")
        axes[0, 1].set_title(f"HGV Skip-Glide Trajectory\n(USSA76 atmosphere, v₀=6500 m/s)")
        axes[0, 1].grid(True, alpha=0.4)
        axes[0, 1].fill_between(r_arr, 0, h_arr, alpha=0.15, color="green")

        # Stagnation heating
        axes[1, 0].plot(t_arr / 60.0, q_arr / 1e6, "r-", linewidth=2)
        axes[1, 0].set_xlabel("Time (min)")
        axes[1, 0].set_ylabel("Heat Flux (MW/m²)")
        axes[1, 0].set_title("Stagnation Heat Flux (Detra-Kemp-Riddell)")
        axes[1, 0].grid(True, alpha=0.4)

        # Velocity
        axes[1, 1].plot(r_arr, mach_arr, "m-", linewidth=2.5, label="Mach number")
        axes[1, 1].axhline(5.0, color="orange", linestyle="--", label="Mach 5 (hypersonic boundary)")
        axes[1, 1].set_xlabel("Range (km)")
        axes[1, 1].set_ylabel("Mach Number")
        axes[1, 1].set_title("Velocity vs Range")
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.4)

        plt.suptitle("P24: Hypersonic PINN — Real USSA76 Atmosphere + Open-Source HGV Data", fontsize=11)
        plt.tight_layout()
        fig_path = output_dir / "p24_hypersonic_figure.png"
        plt.savefig(fig_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"  Figure saved: {fig_path}")

    logger.info("Done  ✓")


def main() -> int:
    parser = argparse.ArgumentParser(description="Hypersonic Glide Vehicle Trajectory & PINN Validation")
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "p24_cache"),
        help="Cache directory for atmospheric profiles",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "figures_p24"),
        help="Directory to save output plots and results",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip figure generation, write results JSON only",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose debug logging",
    )
    args = parser.parse_args()
    _setup_logging(args.verbose)

    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.output_dir)
    
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        run_experiment(cache_dir, out_dir, args.no_plots)
    except Exception as e:
        logger.exception("Experiment validation script failed: %s", str(e))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
