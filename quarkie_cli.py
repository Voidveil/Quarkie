import argparse
import json
import sys
import numpy as np
import pandas as pd

from two_fluid_dm import solve_dm_admixed_quark_star
from candidate_tester import BASE_CANDIDATES, load_local_dataset, evaluate_model_against_candidates
from inverse_optimizer import run_inverse_chi2_optimizer
from provenance import build_experiment_snapshot
from logger_utils import get_quarkie_logger, log_telemetry_event


def cmd_solve(args):
    logger, _, _ = get_quarkie_logger("quarkie_cli", "cli_solve")
    df = solve_dm_admixed_quark_star(
        args.B, args.Delta, args.ms,
        dm_fraction_pct=(args.dm_pct if args.dm_pct > 0 else 0.0),
        m_chi_GeV=args.m_chi,
        num_points=args.points,
    )
    if df.empty or not df["Stable"].any():
        logger.error("No stable TOV star configurations found for the given parameters.")
        return 1

    stable = df[df["Stable"]].copy()
    if args.crust:
        stable["Radius_km"] += 0.15

    m_max = float(stable["Mass_Msun"].max())
    r_14 = float(np.interp(1.4, stable["Mass_Msun"], stable["Radius_km"])) if m_max >= 1.4 else float("nan")
    lam_14 = float(np.interp(1.4, stable["Mass_Msun"], stable["Tidal_Lambda"])) if m_max >= 1.4 else float("nan")
    max_cs = float(df["Sound_Speed_c"].max())
    causal_ok = bool(df["Causal"].all())

    cat_df = load_local_dataset("candidates_extended") if args.catalog == "extended" else pd.DataFrame(BASE_CANDIDATES)
    report_df, chi2, _, f_kep = evaluate_model_against_candidates(args.B, args.Delta, args.ms, has_crust=args.crust, catalog_df=cat_df)

    logger.info(f"Solved B={args.B}, Delta={args.Delta}, ms={args.ms} -> M_max={m_max:.3f} M_sun, R(1.4)={r_14:.2f} km, Chi2={chi2:.3f}")
    log_telemetry_event("CLI_SOLVE", "Headless CLI solve completed", {"M_max": m_max, "chi2": chi2})

    if args.out_csv:
        df.to_csv(args.out_csv, index=False)
    if args.out_json:
        snap = build_experiment_snapshot(
            args.B, args.Delta, args.ms, 1.4, 0.0, args.crust,
            args.dm_pct > 0, args.dm_pct, args.m_chi,
            m_max, r_14, lam_14, max_cs, causal_ok, chi2, f_kep, report_df
        )
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(snap, f, indent=2)

    print(f"M_max={m_max:.4f} M_sun | R(1.4)={r_14:.3f} km | Lambda(1.4)={lam_14:.1f} | Causal={causal_ok} | Chi2={chi2:.3f}")
    return 0


def cmd_optimize(args):
    logger, _, _ = get_quarkie_logger("quarkie_cli", "cli_opt")
    opt_df, dt, w_used, c_tot = run_inverse_chi2_optimizer(
        pop_per_gen=args.pop, generations=args.gens, core_fraction=args.cpu_frac
    )
    if opt_df.empty:
        logger.error("Inverse optimizer returned no viable models.")
        return 1
    best = opt_df.iloc[0]
    logger.info(f"CLI Optimize finished in {dt:.2f}s ({w_used}/{c_tot} workers): Best Chi2={best['Total_Chi2']}")
    if args.out_csv:
        opt_df.to_csv(args.out_csv, index=False)
    print(best.to_string())
    return 0


def build_parser():
    p = argparse.ArgumentParser(description="Quarkie Headless CLI for Relativistic Quark Star Modeling")
    sub = p.add_subparsers(dest="command", required=True)

    ps = sub.add_parser("solve", help="Solve TOV + Tidal curve and evaluate against observational catalog")
    ps.add_argument("--B", type=float, default=56.0, help="MIT Bag Constant B (MeV/fm^3)")
    ps.add_argument("--Delta", type=float, default=115.0, help="CFL Pairing Gap Delta (MeV)")
    ps.add_argument("--ms", type=float, default=95.0, help="Strange Quark Mass ms (MeV)")
    ps.add_argument("--points", type=int, default=65, help="Number of central density points")
    ps.add_argument("--crust", action="store_true", help="Include ~150m normal nuclear crust")
    ps.add_argument("--dm-pct", type=float, default=0.0, help="Dark matter mass fraction (percent)")
    ps.add_argument("--m-chi", type=float, default=10.0, help="DM fermion mass (GeV)")
    ps.add_argument("--catalog", choices=["base", "extended"], default="base")
    ps.add_argument("--out-csv", type=str, default="", help="Optional CSV output path")
    ps.add_argument("--out-json", type=str, default="", help="Optional reproducible JSON snapshot path")
    ps.set_defaults(func=cmd_solve)

    po = sub.add_parser("optimize", help="Run parallel evolutionary inverse chi-squared optimizer")
    po.add_argument("--pop", type=int, default=120, help="Population per generation")
    po.add_argument("--gens", type=int, default=2, help="Number of generations")
    po.add_argument("--cpu-frac", type=float, default=0.75, help="CPU worker fraction")
    po.add_argument("--out-csv", type=str, default="", help="Optional CSV output path")
    po.set_defaults(func=cmd_optimize)
    return p


if __name__ == "__main__":
    parser = build_parser()
    parsed = parser.parse_args()
    sys.exit(parsed.func(parsed))
