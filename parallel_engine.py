import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
from physics_core import solve_star_family

try:
    import cupy as cp
    GPU_AVAILABLE = cp.cuda.is_available()
    GPU_NAME = cp.cuda.runtime.getDeviceProperties(0)["name"].decode("utf-8") if GPU_AVAILABLE else None
except Exception:
    GPU_AVAILABLE = False
    GPU_NAME = None

def get_safe_worker_count(fraction=0.75, min_free_cores=2):
    total_cores = os.cpu_count() or 4
    by_fraction = int(total_cores * fraction)
    by_reserve = total_cores - min_free_cores
    return max(1, min(by_fraction, by_reserve)), total_cores

def _evaluate_single_universe(args):
    idx, B_val, D_val, ms_val, num_points = args
    df = solve_star_family(B_val, D_val, ms_val, num_points=num_points)
    if df.empty:
        return None

    stable = df[df["Stable"]]
    m_max = float(stable["Mass_Msun"].max())
    r_peak = float(stable.loc[stable["Mass_Msun"].idxmax(), "Radius_km"])
    causal_ok = bool(df["Causal"].all())

    if not causal_ok or m_max < 1.4:
        return {
            "Sample_ID": idx, "B_MeV": B_val, "Delta_MeV": D_val, "ms_MeV": ms_val,
            "M_max": m_max, "R_peak": r_peak, "R_14": np.nan, "Lambda_14": np.nan,
            "LogLikelihood": -999.0, "Passes_All": False, "Status": "Excluded"
        }

    r_14 = float(np.interp(1.4, stable["Mass_Msun"], stable["Radius_km"]))
    lam_14 = float(np.interp(1.4, stable["Mass_Msun"], stable["Tidal_Lambda"]))
    r_077 = float(np.interp(0.77, stable["Mass_Msun"], stable["Radius_km"]))

    ll_mass = 0.0 if m_max >= 2.08 else -0.5 * ((2.08 - m_max) / 0.07)**2
    sigma_lam = 390.0 if lam_14 >= 190.0 else 120.0
    ll_tidal = -0.5 * ((lam_14 - 190.0) / sigma_lam)**2
    ll_hess = -0.5 * ((r_077 - 10.4) / 0.86)**2
    total_ll = float(ll_mass + ll_tidal + ll_hess)

    passed = bool((m_max >= 2.01) and (lam_14 <= 580.0) and causal_ok)
    return {
        "Sample_ID": idx, "B_MeV": B_val, "Delta_MeV": D_val, "ms_MeV": ms_val,
        "M_max": m_max, "R_peak": r_peak, "R_14": r_14, "Lambda_14": lam_14,
        "LogLikelihood": total_ll, "Passes_All": passed,
        "Status": "Viable Island" if passed else "Excluded"
    }

def run_parallel_batch(param_tuples, num_points=40, core_fraction=0.75, progress_callback=None):
    workers, total_cores = get_safe_worker_count(fraction=core_fraction)
    tasks = [(i, b, d, ms, num_points) for i, (b, d, ms) in enumerate(param_tuples)]
    total = len(tasks)
    results = []
    t0 = time.perf_counter()

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_evaluate_single_universe, t) for t in tasks]
        for done_count, fut in enumerate(as_completed(futures), start=1):
            res = fut.result()
            if res is not None:
                results.append(res)
            if progress_callback is not None:
                progress_callback(done_count, total)

    elapsed = time.perf_counter() - t0
    df = pd.DataFrame(results)
    if not df.empty:
        df = df.sort_values("LogLikelihood", ascending=False).reset_index(drop=True)
    return df, elapsed, workers, total_cores
