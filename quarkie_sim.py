import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from physics_core import solve_star_family
from logger_utils import get_quarkie_logger

logger, log_path = get_quarkie_logger("quarkie_sim", "tov_sweep")
logger.info("Starting Quarkie Relativistic TOV + Tidal Deformability Sweep")

models = [
    ("MIT Bag (B=57 MeV/fm³)", 57.0, 0.0, 0.0, "#2563eb"),
    ("MIT Bag (B=70 MeV/fm³)", 70.0, 0.0, 0.0, "#dc2626"),
    ("CFL Superconducting (B=60, Δ=100 MeV)", 60.0, 100.0, 100.0, "#16a34a"),
    ("CFL High-Gap (B=65, Δ=150 MeV)", 65.0, 150.0, 100.0, "#9333ea"),
]

all_dfs = []
for label, B_val, delta_val, ms_val, _ in models:
    df_m = solve_star_family(B_val, delta_val, ms_val, num_points=75)
    df_m.insert(0, "Model", label)
    all_dfs.append(df_m)

    stable_df = df_m[df_m["Stable"]]
    peak = stable_df.loc[stable_df["Mass_Msun"].idxmax()]
    if stable_df["Mass_Msun"].max() >= 1.4:
        lam_14 = np.interp(1.4, stable_df["Mass_Msun"], stable_df["Tidal_Lambda"])
        rad_14 = np.interp(1.4, stable_df["Mass_Msun"], stable_df["Radius_km"])
        lam_str = f"R(1.4)={rad_14:.2f} km | Lambda(1.4)={lam_14:.1f} ({'PASS GW170817' if lam_14 <= 580 else 'FAIL GW170817'})"
    else:
        lam_str = "Does not reach 1.4 M_sun"

    logger.info(f"Model: {label} | B={B_val} MeV/fm^3, Delta={delta_val} MeV, ms={ms_val} MeV")
    logger.info(f"  -> Max Mass = {peak['Mass_Msun']:.3f} M_sun at R = {peak['Radius_km']:.2f} km | Causal = {df_m['Causal'].all()}")
    logger.info(f"  -> 1.4 M_sun Check: {lam_str}")

full_df = pd.concat(all_dfs, ignore_index=True)
full_df.to_csv("quarkie_data.csv", index=False)
logger.info("Exported dataset to quarkie_data.csv")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.5))

for (label, _, _, _, color), df_m in zip(models, all_dfs):
    stable = df_m[df_m["Stable"]]
    unstable = df_m[~df_m["Stable"]]

    ax1.plot(stable["Radius_km"], stable["Mass_Msun"], color=color, lw=2.5, label=label)
    ax1.plot(unstable["Radius_km"], unstable["Mass_Msun"], color=color, lw=1.3, ls="--", alpha=0.55)
    peak = stable.iloc[-1]
    ax1.scatter(peak["Radius_km"], peak["Mass_Msun"], color=color, s=45, zorder=5)
    ax2.plot(stable["Mass_Msun"], stable["Tidal_Lambda"], color=color, lw=2.5, label=label)

obs_targets = [
    ("PSR J0740+6620 (2.08 M☉)", 12.39, 2.08, 1.30, 0.07, "#0f172a"),
    ("PSR J0030+0451 (1.44 M☉)", 13.02, 1.44, 1.15, 0.15, "#334155"),
    ("HESS J1731-347 (Candidate)", 10.40, 0.77, 0.86, 0.17, "#d97706"),
]
for name, r_obs, m_obs, r_err, m_err, col in obs_targets:
    ax1.errorbar(r_obs, m_obs, xerr=r_err, yerr=m_err, fmt="o", color=col, capsize=4, markersize=6, zorder=6)
    ax1.annotate(name, (r_obs + 0.18, m_obs - 0.05), fontsize=8.5, color=col, fontweight="bold")

ax1.axhline(2.0, color="gray", ls=":", lw=1.2, label="2.0 M☉ Pulsar Floor")
ax1.set_title("Mass–Radius Stability Curves vs. NICER / X-Ray Observations", fontsize=12)
ax1.set_xlabel("Radius R (km)", fontsize=11)
ax1.set_ylabel("Mass M (Solar Masses, M☉)", fontsize=11)
ax1.set_xlim(4.5, 15.0)
ax1.set_ylim(0.0, 2.75)
ax1.grid(True, alpha=0.3)
ax1.legend(loc="lower right", fontsize=8.5)

ax2.errorbar(1.4, 190, yerr=[[120], [390]], fmt="s", color="#b91c1c", capsize=5, markersize=7,
             label="LIGO GW170817 Constraint (Λ₁.₄ = 190⁺³⁹⁰₋₁₂₀)")
ax2.axhline(580, color="#b91c1c", ls="--", lw=1.2, alpha=0.7)
ax2.set_yscale("log")
ax2.set_title("Tidal Deformability (Λ) vs. LIGO Gravitational-Wave Limits", fontsize=12)
ax2.set_xlabel("Mass M (Solar Masses, M☉)", fontsize=11)
ax2.set_ylabel("Dimensionless Tidal Deformability Λ (log scale)", fontsize=11)
ax2.set_xlim(0.4, 2.6)
ax2.set_ylim(1, 20000)
ax2.grid(True, which="both", alpha=0.3)
ax2.legend(loc="upper right", fontsize=8.5)

plt.tight_layout()
plt.savefig("quarkie_results.png", dpi=200)
logger.info("Exported diagnostic plot to quarkie_results.png")
logger.info(f"Full run log saved to: {log_path}")
plt.show()
