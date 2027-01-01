import numpy as np
from physics_core import solve_star_family, cfl_quark_eos_params
from cooling_sim import simulate_thermal_cooling
from gw_waveform import simulate_binary_inspiral
from magnetar_spindown import simulate_magnetar_spindown
from two_fluid_dm import solve_dm_admixed_quark_star
from interior_profile import compute_radial_interior_profile

def test_tov_causality_and_mass_ceiling():
    df = solve_star_family(B_MeV=56.0, Delta_MeV=115.0, ms_MeV=95.0, num_points=45)
    assert not df.empty
    assert bool(df["Causal"].all())
    assert float(df["Mass_Msun"].max()) >= 2.08

def test_cfl_pairing_boost_non_negative():
    _, boost_zero = cfl_quark_eos_params(60.0, 20.0, 120.0)
    _, boost_pos = cfl_quark_eos_params(60.0, 120.0, 90.0)
    assert boost_zero == 0.0
    assert boost_pos > 0.0

def test_thermal_cooling_monotonic():
    age, temp, lum, m_used, r_used = simulate_thermal_cooling(1.4, 56.0, 115.0, 95.0)
    assert len(age) == len(temp) == len(lum)
    assert temp[-1] < temp[0]
    assert lum[-1] < lum[0]

def test_gw_inspiral_phase_shift():
    gw_df = simulate_binary_inspiral(1.4, 1.4, lambda_qs=250.0, lambda_ns=750.0, n_pts=400)
    assert float(gw_df["Phase_Offset_rad"].iloc[-1]) > 0.0

def test_magnetar_spindown_braking():
    mag_df = simulate_magnetar_spindown(1.4, 11.4, B_gauss=1e14, P0_ms=2.0)
    assert float(mag_df["Period_ms"].iloc[-1]) > float(mag_df["Period_ms"].iloc[0])

def test_two_fluid_dm_compactness():
    pure = solve_dm_admixed_quark_star(56.0, 115.0, 95.0, dm_fraction_pct=0.0, num_points=30)
    dm = solve_dm_admixed_quark_star(56.0, 115.0, 95.0, dm_fraction_pct=8.0, m_chi_GeV=15.0, num_points=30)
    assert float(dm["Radius_km"].max()) < float(pure["Radius_km"].max())

def test_radial_interior_profile():
    prof_df, m_tot, r_tot = compute_radial_interior_profile(1.4, 56.0, 115.0, 95.0, has_crust=True)
    assert not prof_df.empty
    assert prof_df["Pressure_dyn_cm2"].iloc[0] > prof_df["Pressure_dyn_cm2"].iloc[-1]
    assert abs(m_tot - 1.4) < 0.05
