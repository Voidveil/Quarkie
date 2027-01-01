import os
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from worker_tasks import eval_inverse_chi2_candidate
from candidate_tester import evaluate_model_against_candidates
from parallel_engine import get_safe_worker_count
from logger_utils import get_quarkie_logger

def run_inverse_chi2_optimizer(pop_per_gen=360, generations=3, core_fraction=0.75, seed=42, progress_callback=None):
    workers, total_cores = get_safe_worker_count(fraction=core_fraction)
    rng = np.random.default_rng(seed)
    all_records = []
    t_start = time.perf_counter()

    b_low, b_high = 48.0, 88.0
    d_low, d_high = 10.0, 180.0
    m_low, m_high = 80.0, 145.0
    elites = pd.DataFrame()

    for gen in range(1, generations + 1):
        num_pts = 40 if gen == 1 else (55 if gen == 2 else 75)
        tasks = []
        for i in range(pop_per_gen):
            if gen == 1 or elites.empty:
                b_s = rng.uniform(b_low, b_high)
                d_s = rng.uniform(d_low, d_high)
                m_s = rng.uniform(m_low, m_high)
                c_s = bool(rng.integers(0, 2))
            else:
                anc = elites.iloc[rng.integers(0, len(elites))]
                shrink = 0.5 ** (gen - 1)
                b_s = float(np.clip(anc["B_MeV"] + rng.normal(0.0, 4.0 * shrink), 48.0, 92.0))
                d_s = float(np.clip(anc["Delta_MeV"] + rng.normal(0.0, 14.0 * shrink), 0.0, 185.0))
                m_s = float(np.clip(anc["ms_MeV"] + rng.normal(0.0, 8.0 * shrink), 80.0, 150.0))
                c_s = bool(anc["Has_Crust"]) if rng.random() > 0.2 else not bool(anc["Has_Crust"])
            tasks.append((gen, i, b_s, d_s, m_s, c_s, num_pts))

        gen_rows = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for done_i, res in enumerate(pool.map(eval_inverse_chi2_candidate, tasks), start=1):
                if res is not None:
                    gen_rows.append(res)
                if progress_callback is not None and (done_i % 15 == 0 or done_i == pop_per_gen):
                    overall = ((gen - 1) * pop_per_gen + done_i) / (generations * pop_per_gen)
                    progress_callback(overall, f"Gen {gen}/{generations}: Evaluated {done_i}/{pop_per_gen} models on {workers} threads...")

        if gen_rows:
            gen_df = pd.DataFrame(gen_rows).sort_values("Total_Chi2", ascending=True)
            all_records.append(gen_df)
            elites = gen_df.head(max(12, int(len(gen_df) * 0.12)))

    elapsed = time.perf_counter() - t_start
    if not all_records:
        return pd.DataFrame(), elapsed, workers, total_cores

    full_df = pd.concat(all_records, ignore_index=True).sort_values("Total_Chi2", ascending=True).reset_index(drop=True)
    return full_df, elapsed, workers, total_cores

if __name__ == "__main__":
    logger, log_path, dbg_path = get_quarkie_logger("inverse_optimizer", "chi2_opt")
    logger.info("Starting 3-Generation 75%-CPU Inverse Chi-Squared Optimizer across all 6 Candidates...")

    opt_df, dt, w_used, c_tot = run_inverse_chi2_optimizer(pop_per_gen=360, generations=3, core_fraction=0.75)
    opt_df.to_csv("quarkie_optimal_fit.csv", index=False)

    best = opt_df.iloc[0]
    logger.info(f"Optimization complete in {dt:.2f}s using {w_used}/{c_tot} workers ({len(opt_df)} viable models scored)")
    logger.info(
        f"GLOBAL OPTIMAL QUARK STAR: B={best['B_MeV']} MeV/fm^3, Delta={best['Delta_MeV']} MeV, "
        f"ms={best['ms_MeV']} MeV, Crust={best['Has_Crust']} -> Total Chi2 = {best['Total_Chi2']} "
        f"({best['Strong_Matches']}/6 Strong Matches <=1 sigma)"
    )

    report_df, chi2, m_pk, f_kep = evaluate_model_against_candidates(
        best["B_MeV"], best["Delta_MeV"], best["ms_MeV"], has_crust=bool(best["Has_Crust"])
    )
    print("\n=== GLOBAL OPTIMAL QUARK STAR PARAMETERS ===")
    print(best.to_string())
    print("\n=== FULL 6-CANDIDATE SCORECARD AT OPTIMAL FIT ===")
    print(report_df.to_string(index=False))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    for g in sorted(opt_df["Generation"].unique()):
        sub = opt_df[opt_df["Generation"] == g]
        ax1.scatter(sub["B_MeV"], sub["Delta_MeV"], label=f"Gen {g} (min chi2={sub['Total_Chi2'].min():.2f})", alpha=0.75, s=30)
    ax1.scatter(best["B_MeV"], best["Delta_MeV"], color="red", marker="*", s=240, edgecolor="k", label=f"Global Best (chi2={best['Total_Chi2']:.2f})")
    ax1.set_title("Inverse Chi-Squared Convergence in (B, Delta) Space")
    ax1.set_xlabel("MIT Bag Constant B (MeV/fm^3)")
    ax1.set_ylabel("CFL Pairing Gap Delta (MeV)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    gen_best = opt_df.groupby("Generation")["Total_Chi2"].min()
    ax2.plot(gen_best.index, gen_best.values, marker="o", lw=2.5, color="#10b981")
    ax2.set_title("Minimum Multi-Candidate Chi-Squared Across Generations")
    ax2.set_xlabel("Evolutionary Generation")
    ax2.set_ylabel("Best Total Chi-Squared (6 Astronomical Targets)")
    ax2.set_xticks(gen_best.index)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("quarkie_optimizer_convergence.png", dpi=200)
    logger.info("Saved quarkie_optimizer_convergence.png")

