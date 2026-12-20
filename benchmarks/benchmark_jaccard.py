"""Frozen serial Jaccard workloads; compare identical data and random draws."""
import argparse
import hashlib
import json
import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from coactivity import TemporalAnalyzer

CASES = [("small", 1440, 12, 200), ("long", 5760, 24, 1000), ("primary", 2880, 48, 4000)]

def run_case(name, steps, accounts, draws, repeats):
    rng = np.random.default_rng(20261220)
    values = rng.random((steps, accounts)) < 0.08
    latent = rng.random(steps) < 0.08
    for i in range(3):
        values[:, i] = latent | (rng.random(steps) < 0.015)
    values[:, -2:] = False
    frame = pd.DataFrame(values, index=pd.date_range("2026-01-01", periods=steps, freq="min"))
    durations, totals, digests = [], [], []
    for _ in range(repeats):
        total_start = time.perf_counter()
        analyzer = TemporalAnalyzer(frame, max_lag_minutes=0)
        start = time.perf_counter()
        p, q = analyzer.jaccard_perm_pvals(perms=draws, random_state=19, fdr_method="by")
        durations.append(time.perf_counter() - start)
        totals.append(time.perf_counter() - total_start)
        digests.append(hashlib.sha256(p.to_numpy().tobytes() + q.to_numpy().tobytes()).hexdigest())
    assert len(set(digests)) == 1
    return {"case":name,"steps":steps,"accounts":accounts,"permutations":draws,"seed":19,
            "kernel_seconds":durations,"kernel_median_seconds":statistics.median(durations),
            "end_to_end_seconds":totals,"end_to_end_median_seconds":statistics.median(totals),
            "pq_sha256":digests[0],"tested_pairs":int(np.isfinite(p.to_numpy()[np.triu_indices(accounts,1)]).sum())}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    out = {"python":platform.python_version(),"platform":platform.system(),"machine":platform.machine(),
           "numpy":np.__version__,"pandas":pd.__version__,"scipy":scipy.__version__,
           "blas_threads":{k:os.environ.get(k) for k in ["OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"]},"cases":[]}
    for case in CASES:
        result = run_case(*case,args.repeats)
        out["cases"].append(result)
        Path(args.output).write_text(json.dumps(out,indent=2)+"\n")
        print(json.dumps(result),flush=True)
