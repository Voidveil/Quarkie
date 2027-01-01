import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
from physics_core import solve_star_family

CANDIDATE_TARGETS = [
    ("HESS J1731-347", 0.77, 10.40, 0.86, 0.78, np.nan),
    ("PSR J0740+6620", 2.08, 12.39, 1.30, 0.98, np.nan),
    ("PSR J0437-4715", 1.418, 11.36, 0.95, 0.63, np.nan),
    ("PSR J0030+0451", 1.44, 13.02, 1.24, 1.06, np.nan),
    ("GW170817", 1.40, 11.90, 1.40, 1.40, 580.0),
    ("3C 58", 1.40, 11.00, 1.50, 1.50, np.nan),
]

def eval_bayesian_universe(args):
    B_val, Delta_val, ms_val, num_points = args
    df = solve_star_family(B_val, Delta_val, ms_val, num_points=num_points)
    if df.empty or not df["Causal"].all():
        return {
            "B_MeV": B_val, "Delta_MeV": Delta_val, "ms_MeV": ms_val,
            "M_max": 0.0, "R_14": np.nan, "Lambda_14": np.nan,
            "LogLikelihood": -999.0, "Status": "Excluded"
        }

    stable = df[df["Stable"]]
    m_max = float(stable["Mass_Msun"].max())
    if m_max < 1.4:
        return {
            "B_MeV": B_val, "Delta_MeV": Delta_val, "ms_MeV": ms_val,
            "M_max": m_max, "R_14": np.nan, "Lambda_14": np.nan,
            "LogLikelihood": -500.0, "Status": "Excluded"
        }

    r_14 = float(np.interp(1.4, stable["Mass_Msun"], stable["Radius_km"]))
    lam_14 = float(np.interp(1.4, stable["Mass_Msun"], stable["Tidal_Lambda"]))

    chi2_mass = max(0.0, (2.08 - m_max) / 0.07) ** 2
    chi2_tidal = ((lam_14 - 190.0) / 190.0) ** 2 if lam_14 > 580.0 else 0.0
    chi2_r0030 = ((r_14 - 13.02) / 1.15) ** 2
    chi2_r0437 = ((r_14 - 11.36) / 0.80) ** 2

    log_like = -0.5 * (chi2_mass + chi2_tidal + 0.5 * (chi2_r0030 + chi2_r0437))
    viable = (m_max >= 2.01) and (lam_14 <= 580.0)

    return {
        "B_MeV": B_val, "Delta_MeV": Delta_val, "ms_MeV": ms_val,
        "M_max": m_max, "R_14": r_14, "Lambda_14": lam_14,
        "LogLikelihood": log_like,
        "Status": "Viable Island" if viable else "Excluded"
    }

def eval_inverse_chi2_candidate(args):
    gen, idx, B_val, D_val, ms_val, has_crust, num_points = args
    df_eos = solve_star_family(B_val, D_val, ms_val, num_points=num_points)
    if df_eos.empty or not bool(df_eos["Causal"].all()):
        return None

    stable = df_eos[df_eos["Stable"]].copy()
    if has_crust:
        stable["Radius_km"] += 0.15

    m_max = float(stable["Mass_Msun"].max())
    if m_max < 2.01:
        return None

    r_14 = float(np.interp(1.4, stable["Mass_Msun"], stable["Radius_km"]))
    lam_14 = float(np.interp(1.4, stable["Mass_Msun"], stable["Tidal_Lambda"]))
    f_kepler = 1045.0 * np.sqrt(1.4 / ((r_14 / 10.0) ** 3))
    if f_kepler < 716.4:
        return None

    total_chi2 = 0.0
    strong_matches = 0
    for _, m_obs, r_obs, r_ep, r_em, lam_max in CANDIDATE_TARGETS:
        m_eval = min(m_obs, m_max)
        r_pred = float(np.interp(m_eval, stable["Mass_Msun"], stable["Radius_km"]))
        lam_pred = float(np.interp(m_eval, stable["Mass_Msun"], stable["Tidal_Lambda"]))

        r_err = r_ep if r_pred >= r_obs else r_em
        z_r = abs(r_pred - r_obs) / max(r_err, 0.1)

        tidal_ok = True
        if not np.isnan(lam_max) and lam_pred > lam_max:
            tidal_ok = False
            z_r += (lam_pred - lam_max) / 120.0

        total_chi2 += z_r ** 2
        if z_r <= 1.0 and tidal_ok:
            strong_matches += 1

    return {
        "Generation": gen,
        "B_MeV": round(float(B_val), 3),
        "Delta_MeV": round(float(D_val), 3),
        "ms_MeV": round(float(ms_val), 3),
        "Has_Crust": bool(has_crust),
        "Total_Chi2": round(float(total_chi2), 4),
        "Strong_Matches": int(strong_matches),
        "M_max": round(m_max, 3),
        "R_14": round(r_14, 3),
        "Lambda_14": round(lam_14, 1),
        "f_Kepler_Hz": round(float(f_kepler), 1)
    }
