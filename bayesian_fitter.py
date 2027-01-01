import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from parallel_engine import run_parallel_batch, GPU_AVAILABLE, GPU_NAME
from logger_utils import get_quarkie_logger

def run_adaptive_island_search(n_broad=600, n_retest=200, core_fraction=0.75, seed=42):
    logger, log_path = get_quarkie_logger("bayesian_parallel", "adaptive_scan")
    logger.info(f"Hardware Acceleration: GPU={GPU_AVAILABLE} ({GPU_NAME}) | CPU Cap={int(core_fraction*100)}%")

    rng = np.random.default_rng(seed)
    broad_params = list(zip(
        rng.uniform(50.0, 95.0, n_broad),
        rng.uniform(0.0, 180.0, n_broad),
        rng.uniform(80.0, 145.0, n_broad)
    ))

    logger.info(f"Stage 1 (Broad Sweep): Testing {n_broad} parameter universes...")
    df_broad, t1, workers, total_cores = run_parallel_batch(broad_params, num_points=35, core_fraction=core_fraction)
    df_broad["Stage"] = "Stage 1: Broad Sweep"
    logger.info(f"Stage 1 finished in {t1:.2f}s using {workers}/{total_cores} CPU cores ({n_broad/max(t1,0.01):.1f} models/sec)")

    top_hits = df_broad[df_broad["LogLikelihood"] > -25.0].head(max(15, int(n_broad * 0.15)))
    if not top_hits.empty:
        retest_params = []
        for _ in range(n_retest):
            anchor = top_hits.iloc[rng.integers(0, len(top_hits))]
            b_jit = float(np.clip(anchor["B_MeV"] + rng.normal(0.0, 2.0), 48.0, 95.0))
            d_jit = float(np.clip(anchor["Delta_MeV"] + rng.normal(0.0, 6.0), 0.0, 185.0))
            m_jit = float(np.clip(anchor["ms_MeV"] + rng.normal(0.0, 4.0), 80.0, 150.0))
            retest_params.append((b_jit, d_jit, m_jit))

        logger.info(f"Stage 2 (High-Res Retest): Refining {n_retest} candidate universes around Viable Island...")
        df_retest, t2, _, _ = run_parallel_batch(retest_params, num_points=70, core_fraction=core_fraction)
        df_retest["Stage"] = "Stage 2: High-Res Retest"
        logger.info(f"Stage 2 finished in {t2:.2f}s")
        full_df = pd.concat([df_broad, df_retest], ignore_index=True)
    else:
        full_df = df_broad

    full_df.to_csv("quarkie_bayesian_samples.csv", index=False)
    valid = full_df[full_df["LogLikelihood"] > -50.0]
    best = valid.iloc[0]

    viable_count = int(full_df["Passes_All"].sum())
    logger.info(f"Total Viable Island Models Confirmed: {viable_count} / {len(full_df)}")
    logger.info(
        f"Best Confirmed Candidate ({best['Stage']}): B={best['B_MeV']:.2f} MeV/fm^3, "
        f"Delta={best['Delta_MeV']:.2f} MeV, ms={best['ms_MeV']:.2f} MeV | "
        f"M_max={best['M_max']:.3f} M_sun, R(1.4)={best['R_14']:.2f} km, Lambda(1.4)={best['Lambda_14']:.1f}"
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6))
    sc1 = ax1.scatter(valid["B_MeV"], valid["Delta_MeV"], c=valid["LogLikelihood"], cmap="viridis", s=45, edgecolor="k", alpha=0.85)
    ax1.scatter(best["B_MeV"], best["Delta_MeV"], color="red", marker="*", s=240, label="Best Confirmed Island Peak")
    plt.colorbar(sc1, ax=ax1, label="Combined Log-Likelihood")
    ax1.set_title("2-Stage Adaptive Search: Viable EoS Island (B vs. Δ)", fontsize=11.5)
    ax1.set_xlabel("MIT Bag Constant B (MeV/fm³)")
    ax1.set_ylabel("CFL Superconducting Gap Δ (MeV)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    sc2 = ax2.scatter(valid["R_14"], valid["Lambda_14"], c=valid["M_max"], cmap="plasma", s=45, edgecolor="k", alpha=0.85)
    ax2.axhline(580, color="red", ls="--", lw=1.3, label="LIGO GW170817 Upper Limit (Λ₁.₄ ≤ 580)")
    plt.colorbar(sc2, ax=ax2, label="Max Stable Mass M_max (M☉)")
    ax2.set_title("Observable Correlations: R(1.4) vs. Tidal Deformability Λ(1.4)", fontsize=11.5)
    ax2.set_xlabel("Radius at 1.4 M☉ (km)")
    ax2.set_ylabel("Tidal Deformability Λ at 1.4 M☉")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig("quarkie_bayesian_island.png", dpi=200)
    logger.info(f"Saved island map & log to: {log_path}")
    plt.show()

if __name__ == "__main__":
    run_adaptive_island_search(n_broad=600, n_retest=200, core_fraction=0.75)
