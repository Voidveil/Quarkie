import numpy as np
import pandas as pd
from physics_core import G, c, M_sun, year_sec

def simulate_magnetar_spindown(M_sol=1.4, R_km=11.4, B_gauss=1e14, P0_ms=2.0, ellipticity=1e-6, b_decay_yr=1e4):
    """Integrates pulsar/magnetar rotational spin-down P(t), E_dot(t), and braking index n(t)."""
    R_cm = R_km * 1e5
    M_g = M_sol * M_sun
    # Relativistic moment of inertia approximation for strange quark stars (~0.42 M R^2)
    I_zz = 0.42 * M_g * (R_cm ** 2)

    t_yr = np.geomspace(1e-3, 1e6, 500)
    t_sec = t_yr * year_sec

    omega = 2.0 * np.pi / (P0_ms * 1e-3)
    records = []

    for i in range(len(t_sec)):
        dt = (t_sec[i] - t_sec[i - 1]) if i > 0 else t_sec[0]
        # Magnetar magnetic field decay (Hall + Ohmic timescale)
        B_t = B_gauss * np.exp(-t_yr[i] / max(b_decay_yr, 100.0)) + 1e11

        # Magnetic dipole torque (n=3) + GW quadrupole ellipticity torque (n=5)
        k_dip = ((B_t ** 2) * (R_cm ** 6)) / (6.0 * I_zz * (c ** 3))
        k_gw = (32.0 * G * I_zz * (ellipticity ** 2)) / (5.0 * (c ** 5))

        domega_dip = -k_dip * (omega ** 3)
        domega_gw = -k_gw * (omega ** 5)
        domega_dt = domega_dip + domega_gw

        # Instantaneous effective braking index n = (omega * d2omega/dt2) / (domega/dt)^2
        n_eff = (3.0 * abs(domega_dip) + 5.0 * abs(domega_gw)) / max(abs(domega_dt), 1e-30)

        if i > 0:
            omega = max(omega + domega_dt * dt, 1e-3)

        P_sec = 2.0 * np.pi / omega
        P_dot = -(P_sec / omega) * domega_dt
        e_dot = I_zz * omega * abs(domega_dt)
        tau_c_yr = (P_sec / max(2.0 * P_dot, 1e-30)) / year_sec

        records.append({
            "Age_yr": t_yr[i],
            "Period_ms": P_sec * 1e3,
            "Spin_Freq_Hz": omega / (2.0 * np.pi),
            "P_dot": P_dot,
            "B_Surface_G": B_t,
            "SpinDown_Luminosity_erg_s": e_dot,
            "Char_Age_yr": tau_c_yr,
            "Braking_Index_n": n_eff
        })

    return pd.DataFrame(records)
