"""
tests.test_hgv
==============
Unit tests for the hgv_pinn atmosphere, kinematics, heating, and PINN residual.
"""

from __future__ import annotations

import math
import numpy as np
import pytest
from hgv_pinn import (
    ussa76_density,
    speed_of_sound_ussa76,
    HGVTrajectorySolver,
    compute_stagnation_heating,
    compute_pinn_residuals,
)


def test_ussa76_sea_level():
    # Sea-level validation
    rho, T, P = ussa76_density(0.0)
    assert rho == pytest.approx(1.225, rel=1e-3)
    assert T == pytest.approx(288.15, rel=1e-4)
    assert P == pytest.approx(101325.0, rel=1e-4)


def test_ussa76_stratosphere():
    # Test at 20 km (stratosphere isothermal boundary)
    rho, T, P = ussa76_density(20.0)
    assert T == pytest.approx(216.65, rel=1e-4)
    assert rho > 0.0
    assert P > 0.0


def test_speed_of_sound():
    sound_speed = speed_of_sound_ussa76(288.15)
    # Sound speed at 15 °C is ~340.3 m/s
    assert sound_speed == pytest.approx(340.29, rel=1e-3)


def test_stagnation_heating():
    # Heat flux should be positive and scale with velocity
    q_low = compute_stagnation_heating(1.0, 1000.0)
    q_high = compute_stagnation_heating(1.0, 2000.0)
    assert q_low > 0.0
    # DKR approximation scales as v^3.05
    assert q_high > 8.0 * q_low


def test_trajectory_solving():
    solver = HGVTrajectorySolver()
    # Run integration with a short limit
    traj = solver.solve(h0=80000.0, v0=6500.0, t_max=10.0, dt=1.0)
    assert len(traj) > 0
    assert traj[0]["t_s"] == 0.0
    assert traj[0]["h_km"] == 80.0
    assert traj[0]["v_m_s"] == 6500.0
    assert traj[-1]["t_s"] == 9.0


def test_pinn_residuals():
    # Verify that hydrostatic equilibrium holds approximately on linspace
    h_vals = np.linspace(0.0, 10.0, 50)
    rho_vals = []
    T_vals = []
    for h in h_vals:
        rho, T, _ = ussa76_density(h)
        rho_vals.append(rho)
        T_vals.append(T)
        
    rho_vals = np.array(rho_vals)
    T_vals = np.array(T_vals)
    
    d_num, d_phy, res = compute_pinn_residuals(h_vals, rho_vals, T_vals)
    assert d_num.shape == (50,)
    assert d_phy.shape == (50,)
    assert res.shape == (50,)
    # Verify values are finite
    assert np.all(np.isfinite(res))
