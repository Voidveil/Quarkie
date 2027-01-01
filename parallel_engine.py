import os
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from worker_tasks import eval_bayesian_universe

def get_safe_worker_count(fraction=0.75):
    total_cores = os.cpu_count() or 4
    safe_workers = max(1, min(int(total_cores * fraction), total_cores - 2, 16))
    return safe_workers, total_cores

def run_parallel_batch(param_list, num_points=45, core_fraction=0.75, progress_callback=None):
    workers, total_cores = get_safe_worker_count(fraction=core_fraction)
    tasks = [(b, d, m, num_points) for (b, d, m) in param_list]
    total = len(tasks)
    results = []

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for idx, res in enumerate(executor.map(eval_bayesian_universe, tasks), start=1):
            results.append(res)
            if progress_callback is not None and (idx % 10 == 0 or idx == total):
                progress_callback(idx, total)

    elapsed = time.perf_counter() - t0
    return pd.DataFrame(results), elapsed, workers, total_cores
