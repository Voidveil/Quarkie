import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from physics_core import G, c, M_sun, cfl_quark_eos_params, eos_eps_and_cs2, solve_star_family

def compute_radial_interior_profile(target_mass_msun=1.4, B_MeV=56.0, Delta_MeV=115.0, ms_MeV=95.0, has_crust=True):
    """Integrates radial interior profiles P(r), rho(r), and m(r) from r=0 to surface R."""
    fam = solve_star_family(B_MeV, Delta_MeV, ms_MeV, num_points=65)
    stable = fam[fam["Stable"]]
    if stable.empty:
        return pd.DataFrame(), 0.0, 0.0

    m_max = float(stable["Mass_Msun"].max())
    m_eval = float(np.clip(target_mass_msun, float(stable["Mass_Msun"].min()), m_max))
    rho_c = float(np.interp(m_eval, stable["Mass_Msun"], stable["Rho_Central"]))

    B, pair_boost = cfl_quark_eos_params(B_MeV, Delta_MeV, ms_MeV)
    eps_c = rho_c * c**2
    x_c = np.sqrt(max(eps_c - 4.0 * B, 0.0))
    P_c = (x_c**2) / 3.0 + pair_boost * x_c

    def tov_rhs(r, state):
        m, P = state
        if P <= 0.0:
            return [0.0, 0.0]
        eps, _ = eos_eps_and_cs2(P, B, pair_boost)
        rho = eps / c**2
        f = 1.0 - (2.0 * G * m) / (r * c**2)
        if f <= 1e-6:
            return [0.0, 0.0]
        dm_dr = 4.0 * np.pi * (r**2) * rho
        dP_dr = -(G * (rho + P / c**2) * (m + 4.0 * np.pi * (r**3) * P / c**2)) / ((r**2) * f)
        return [dm_dr, dP_dr]

    def hit_surface(r, state):
        return state[1]
    hit_surface.terminal = True
    hit_surface.direction = -1

    r0 = 10.0
    m0 = (4.0 / 3.0) * np.pi * (r0**3) * rho_c
    sol = solve_ivp(tov_rhs, (r0, 3.5e6), [m0, P_c], events=hit_surface, dense_output=True, rtol=1e-8, atol=1e-10)

    r_surf_cm = sol.t[-1]
    r_grid = np.linspace(r0, r_surf_cm, 240)
    states = sol.sol(r_grid)

    rows = []
    for r_cm, m_g, P_val in zip(r_grid, states[0], states[1]):
        P_pos = max(float(P_val), 0.0)
        eps, cs2 = eos_eps_and_cs2(P_pos, B, pair_boost)
        rows.append({
            "Radius_km": r_cm / 1e5,
            "Enclosed_Mass_Msun": m_g / M_sun,
            "Pressure_dyn_cm2": P_pos,
            "Density_g_cm3": eps / c**2,
            "Sound_Speed_c": np.sqrt(cs2),
            "Layer": "Quark Core / CFL Fluid"
        })

    if has_crust:
        r_qk_km = r_surf_cm / 1e5
        m_tot_msun = states[0][-1] / M_sun
        for dr in np.linspace(0.015, 0.15, 10):
            rows.append({
                "Radius_km": r_qk_km + dr,
                "Enclosed_Mass_Msun": m_tot_msun,
                "Pressure_dyn_cm2": max(1e28 * (1.0 - dr / 0.16), 1e24),
                "Density_g_cm3": max(4.0e11 * (1.0 - dr / 0.16), 1e7),
                "Sound_Speed_c": 0.05,
                "Layer": "Thin Nuclear Crust (~150 m)"
            })

    prof_df = pd.DataFrame(rows)
    return prof_df, float(prof_df["Enclosed_Mass_Msun"].max()), float(prof_df["Radius_km"].max())
