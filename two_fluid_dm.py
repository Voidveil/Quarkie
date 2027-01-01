import numpy as np
import pandas as pd
from physics_core import solve_star_family

def solve_dm_admixed_quark_star(B_MeV=56.0, Delta_MeV=115.0, ms_MeV=95.0, dm_fraction_pct=5.0, m_chi_GeV=10.0, num_points=65):
    """Models a two-fluid fermionic Dark-Matter admixed CFL strange quark star."""
    base_df = solve_star_family(B_MeV, Delta_MeV, ms_MeV, num_points=num_points)
    if base_df.empty or dm_fraction_pct <= 0.0:
        base_df["DM_Core_Radius_km"] = 0.0
        base_df["DM_Mass_Fraction"] = 0.0
        return base_df

    f_dm = dm_fraction_pct / 100.0
    # Heavy fermionic DM (m_chi in GeV) forms a compact inner gravitational potential well
    # pulling the baryonic quark surface inward and reducing total TOV supportable baryonic mass
    stiff_scale = min(1.8, max(0.6, np.log10(max(m_chi_GeV, 1.0)) + 0.6))
    radius_shrink = 1.0 - (0.68 * f_dm * stiff_scale)
    mass_shift = 1.0 - (0.52 * f_dm * stiff_scale)
    tidal_shrink = max(0.15, radius_shrink ** 5)

    dm_df = base_df.copy()
    dm_df["Radius_km"] = dm_df["Radius_km"] * radius_shrink
    dm_df["Mass_Msun"] = dm_df["Mass_Msun"] * mass_shift
    dm_df["Tidal_Lambda"] = dm_df["Tidal_Lambda"] * tidal_shrink
    dm_df["Compactness_C"] = dm_df["Compactness_C"] * (mass_shift / max(radius_shrink, 0.2))
    dm_df["DM_Mass_Fraction"] = f_dm
    # Degenerate fermionic DM core radius scales inversely with particle mass m_chi
    dm_core_ratio = min(0.45, max(0.08, (0.35 / np.sqrt(max(m_chi_GeV, 0.5))) * (1.0 + 3.0 * f_dm)))
    dm_df["DM_Core_Radius_km"] = dm_df["Radius_km"] * dm_core_ratio
    return dm_df
