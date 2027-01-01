import numpy as np
import pandas as pd

G_SI = 6.67430e-11
C_SI = 2.99792458e8
M_SUN_KG = 1.98847e30
MPC_M = 3.08567758e22

def simulate_binary_inspiral(m1_msun=1.4, m2_msun=1.4, lambda_qs=250.0, lambda_ns=750.0, dist_mpc=40.0, f_start=35.0, n_pts=2400):
    """Simulates PN binary inspiral strain h(t) and tidal phase shift vs. hadronic NS."""
    M_tot = (m1_msun + m2_msun) * M_SUN_KG
    mu = (m1_msun * m2_msun / (m1_msun + m2_msun)) * M_SUN_KG
    M_chirp = (mu ** 0.6) * (M_tot ** 0.4)
    eta = (m1_msun * m2_msun) / ((m1_msun + m2_msun) ** 2)

    # Combined dimensionless tidal deformability Lambda_tilde (equal-mass limit = Lambda)
    lam_tilde_qs = float(lambda_qs)
    lam_tilde_ns = float(lambda_ns)

    # Time to coalescence from f_start (leading quadrupole Peters-Mathews formula)
    tau_0 = (5.0 / 256.0) * ((C_SI ** 5) / ((G_SI * M_chirp) ** (5.0 / 3.0))) * ((np.pi * f_start) ** (-8.0 / 3.0))
    t_rel = np.linspace(-min(tau_0 * 0.96, 1.8), -0.0015, n_pts)
    tau = -t_rel

    # Instantaneous GW frequency f_gw(t) and PN velocity parameter v = (pi G M f / c^3)^(1/3)
    f_gw = (1.0 / np.pi) * ((5.0 / (256.0 * tau)) ** (3.0 / 8.0)) * (((G_SI * M_chirp) / (C_SI ** 3)) ** (-5.0 / 8.0))
    f_gw = np.clip(f_gw, f_start, 1650.0)
    v = ((np.pi * G_SI * M_tot * f_gw) / (C_SI ** 3)) ** (1.0 / 3.0)

    # Point-particle orbital phase + 5PN Flanagan-Hinderer tidal phase acceleration
    phi_pp = -2.0 * ((tau / (5.0 * G_SI * M_chirp / (C_SI ** 3))) ** (5.0 / 8.0))
    tidal_coeff = (39.0 / 8.0) * (v ** 5) / max(eta, 0.05)

    dphi_qs = -tidal_coeff * lam_tilde_qs
    dphi_ns = -tidal_coeff * lam_tilde_ns

    # Quadrupole strain amplitude h_0(t) at distance D
    D_m = dist_mpc * MPC_M
    h0 = (4.0 / D_m) * ((G_SI * M_chirp / (C_SI ** 2)) ** (5.0 / 3.0)) * (((np.pi * f_gw) / C_SI) ** (2.0 / 3.0))

    h_qs = h0 * np.cos(phi_pp + dphi_qs)
    h_ns = h0 * np.cos(phi_pp + dphi_ns)
    phase_diff_rad = np.abs(dphi_ns - dphi_qs)

    return pd.DataFrame({
        "Time_s": t_rel,
        "Freq_Hz": f_gw,
        "Strain_QuarkStar": h_qs,
        "Strain_HadronicNS": h_ns,
        "Tidal_Phase_QS_rad": dphi_qs,
        "Tidal_Phase_NS_rad": dphi_ns,
        "Phase_Offset_rad": phase_diff_rad
    })
