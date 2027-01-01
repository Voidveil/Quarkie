import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from physics_core import G, c, M_sun, k_B, sigma_SB, year_sec, solve_star_family
from logger_utils import get_quarkie_logger

def simulate_thermal_cooling(M_target=1.4, B_MeV=60.0, Delta_MeV=0.0, ms_MeV=100.0, max_years=1e5):
    df = solve_star_family(B_MeV, Delta_MeV, ms_MeV)
    stable = df[df["Stable"]]
    if stable["Mass_Msun"].max() < M_target:
        M_target = stable["Mass_Msun"].max() * 0.95

    R_km = np.interp(M_target, stable["Mass_Msun"], stable["Radius_km"])
    R_cm = R_km * 1e5
    M_g = M_target * M_sun
    redshift = np.sqrt(max(1.0 - (2.0 * G * M_g) / (R_cm * c**2), 0.1))
    volume = (4.0 / 3.0) * np.pi * (R_cm**3)
    area = 4.0 * np.pi * (R_cm**2)
    Delta_erg = Delta_MeV * 1.60218e-6

    def cooling_rhs(t_sec, logT):
        T = np.exp(logT[0])
        T9 = T / 1e9
        if Delta_MeV > 0:
            supp = np.exp(-min(Delta_erg / (k_B * T), 60.0))
            cv_specific = 1.0e20 * T9 * (0.05 + 0.95 * supp)
            eps_nu = 2.2e26 * (T9**6) * supp
        else:
            cv_specific = 1.0e20 * T9
            eps_nu = 2.2e26 * (T9**6)

        C_total = cv_specific * volume
        L_nu = eps_nu * volume * (redshift**2)
        T_surf = 1.2e6 * (T9**0.55)
        L_phot = area * sigma_SB * (T_surf**4) * (redshift**2)
        dT_dt = -(L_nu + L_phot) / max(C_total, 1e10)
        return [dT_dt / T]

    t_eval = np.geomspace(10.0, max_years * year_sec, 300)
    sol = solve_ivp(cooling_rhs, (10.0, max_years * year_sec), [np.log(5e10)], t_eval=t_eval, method="Radau")
    ages_yr = sol.t / year_sec
    T_core = np.exp(sol.y[0])
    T_surf_inf = 1.2e6 * ((T_core / 1e9)**0.55) * redshift
    L_xray_inf = area * sigma_SB * (T_surf_inf**4)
    return ages_yr, T_surf_inf, L_xray_inf, M_target, R_km

if __name__ == "__main__":
    logger, log_path = get_quarkie_logger("cooling_sim", "thermal")
    scenarios = [
        ("Unpaired Strange Quark Star (Δ = 0 MeV)", 60.0, 0.0, "#dc2626"),
        ("Weak CFL Superconductor (Δ = 15 MeV)", 60.0, 15.0, "#d97706"),
        ("Strong CFL Superconductor (Δ = 80 MeV)", 60.0, 80.0, "#16a34a"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    for label, B_val, delta_val, col in scenarios:
        age, T_s, L_x, m_used, r_used = simulate_thermal_cooling(1.4, B_val, delta_val)
        logger.info(f"{label} -> M={m_used:.2f} M_sun, R={r_used:.2f} km, T_surf(10k yr)={np.interp(1e4, age, T_s):.2e} K")
        ax1.loglog(age, T_s, lw=2.5, color=col, label=label)
        ax2.loglog(age, L_x, lw=2.5, color=col, label=label)

    ax1.set_title("Surface Temperature Cooling Curve (100,000 Years)")
    ax1.set_xlabel("Age (Years)")
    ax1.set_ylabel("Redshifted Surface Temperature T∞ (K)")
    ax1.set_xlim(1e-2, 1e5)
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(fontsize=9)

    ax2.set_title("X-Ray Thermal Luminosity Fade Over Time")
    ax2.set_xlabel("Age (Years)")
    ax2.set_ylabel("Photon Luminosity L∞ (erg/s)")
    ax2.set_xlim(1e-2, 1e5)
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig("quarkie_cooling.png", dpi=200)
    logger.info(f"Saved thermal cooling plot & log: {log_path}")
    plt.show()
