import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

G = 6.67430e-8
c = 2.99792458e10
M_sun = 1.98847e33
MeV_fm3_to_erg_cm3 = 1.602176634e33
hbar_c = 197.3269804
k_B = 1.380649e-16
sigma_SB = 5.670374e-5
year_sec = 3.15576e7

def cfl_quark_eos_params(B_MeV=60.0, Delta_MeV=100.0, ms_MeV=100.0):
    B = B_MeV * MeV_fm3_to_erg_cm3
    net_gap_MeV2 = (Delta_MeV**2) - 0.25 * (ms_MeV**2)
    if net_gap_MeV2 <= 0.0:
        return B, 0.0
    a_pair_nat = (1.0 / np.pi) * (net_gap_MeV2 / (hbar_c**1.5))
    pair_boost = a_pair_nat * np.sqrt(MeV_fm3_to_erg_cm3)
    return B, max(pair_boost, 0.0)

def eos_eps_and_cs2(P, B, pair_boost):
    if pair_boost == 0.0:
        return 3.0 * P + 4.0 * B, 1.0 / 3.0
    disc = pair_boost**2 + (4.0 / 3.0) * P
    x = (-pair_boost + np.sqrt(max(disc, 0.0))) / (2.0 / 3.0)
    eps = x**2 + 4.0 * B
    cs2 = (1.0 / 3.0) + pair_boost / (2.0 * x) if x > 1e-12 else 1.0 / 3.0
    return eps, cs2

def compute_k2(C, yR):
    if C <= 0 or C >= 0.5:
        return 0.0
    num = (8.0 / 5.0) * (C**5) * ((1.0 - 2.0 * C)**2) * (2.0 + 2.0 * C * (yR - 1.0) - yR)
    den = (
        2.0 * C * (6.0 - 3.0 * yR + 3.0 * C * (5.0 * yR - 8.0))
        + 4.0 * (C**3) * (13.0 - 11.0 * yR + C * (3.0 * yR - 2.0) + 2.0 * (C**2) * (1.0 + yR))
        + 3.0 * ((1.0 - 2.0 * C)**2) * (2.0 - yR + 2.0 * C * (yR - 1.0)) * np.log(1.0 - 2.0 * C)
    )
    return num / den if den != 0 else 0.0

def solve_star_family(B_MeV=60.0, Delta_MeV=100.0, ms_MeV=100.0, num_points=65):
    B, pair_boost = cfl_quark_eos_params(B_MeV, Delta_MeV, ms_MeV)
    eps_surface = 4.0 * B
    rho_surface = eps_surface / c**2
    records = []

    for factor in np.geomspace(1.03, 28.0, num_points):
        rho_c = factor * rho_surface
        eps_c = rho_c * c**2
        x_c = np.sqrt(max(eps_c - 4.0 * B, 0.0))
        P_c = (x_c**2) / 3.0 + pair_boost * x_c
        if P_c <= 0.0:
            continue

        def coupled_rhs(r, state):
            m, P, y = state
            if P <= 0.0:
                return [0.0, 0.0, 0.0]
            eps, cs2 = eos_eps_and_cs2(P, B, pair_boost)
            rho = eps / c**2
            f = 1.0 - (2.0 * G * m) / (r * c**2)
            if f <= 1e-6:
                return [0.0, 0.0, 0.0]
            e_lam = 1.0 / f
            dm_dr = 4.0 * np.pi * r**2 * rho
            dP_dr = -(G * (rho + P / c**2) * (m + 4.0 * np.pi * r**3 * P / c**2)) / (r**2 * f)
            term_nu = (2.0 * G / (r**2 * c**2)) * (m + 4.0 * np.pi * r**3 * P / c**2) * e_lam
            F_r = (1.0 - (4.0 * np.pi * G * r**2 / c**4) * (eps - P)) * e_lam
            Q_r = (
                (4.0 * np.pi * G / c**4) * (5.0 * eps + 9.0 * P + (eps + P) / max(cs2, 1e-6)) * e_lam
                - (6.0 * e_lam) / (r**2)
                - (term_nu**2)
            )
            dy_dr = -(y**2 + y * F_r + (r**2) * Q_r) / r
            return [dm_dr, dP_dr, dy_dr]

        def surface_event(r, state):
            return state[1]
        surface_event.terminal = True
        surface_event.direction = -1

        r0 = 10.0
        m0 = (4.0 / 3.0) * np.pi * (r0**3) * rho_c
        sol = solve_ivp(coupled_rhs, (r0, 3.5e6), [m0, P_c, 2.0], events=surface_event, rtol=1e-8, atol=1e-10)

        R_cm = sol.t[-1]
        M_g = sol.y[0][-1]
        y_minus = sol.y[2][-1]
        R_km = R_cm / 1e5
        M_sol = M_g / M_sun
        C = (G * M_g) / (R_cm * c**2)
        yR = y_minus - (4.0 * np.pi * (R_cm**3) * rho_surface) / M_g
        k2 = compute_k2(C, yR)
        Lambda = (2.0 / 3.0) * k2 / (C**5) if C > 0 else 0.0
        _, cs2_c = eos_eps_and_cs2(P_c, B, pair_boost)

        records.append({
            "Rho_Central": rho_c,
            "Radius_km": R_km,
            "Mass_Msun": M_sol,
            "Compactness_C": C,
            "Tidal_Lambda": Lambda,
            "Sound_Speed_c": np.sqrt(cs2_c),
            "Causal": cs2_c <= 1.0
        })

    df = pd.DataFrame(records)
    if not df.empty:
        max_idx = df["Mass_Msun"].idxmax()
        df["Stable"] = df.index <= max_idx
    return df
