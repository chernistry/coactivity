"""Small, isolated sparse/dense legacy workloads including process peak RSS.

Runtime and memory gates compare identical software environments; fixture
accuracy is not evidence of accuracy on external event data.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from coactivity import TemporalAnalyzer


def measure(density):
    rng = np.random.default_rng(314159)
    frame = pd.DataFrame(rng.random((720, 16)) < density,
                         index=pd.date_range("2030-01-01", periods=720, freq="min"))
    start = time.perf_counter()
    result = TemporalAnalyzer(frame, max_lag_minutes=0).jaccard_perm_result(perms=199, random_state=71)
    graph = result.to_graph()
    elapsed = time.perf_counter()-start
    digest = hashlib.sha256(result.pvalues.to_numpy().tobytes()+result.qvalues.to_numpy().tobytes()).hexdigest()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(density=density, rows=720, actors=16, draws=199, seed=71,
                elapsed_seconds=elapsed, process_peak_rss_bytes=int(rss if sys.platform == "darwin" else rss*1024),
                pq_sha256=digest, graph_nodes=len(graph), graph_edges=graph.number_of_edges())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output")
    parser.add_argument("--worker", type=float)
    args = parser.parse_args()
    if args.worker is not None:
        print(json.dumps(measure(args.worker), sort_keys=True))
        return
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    cases = []
    for density in (0.02, 0.7):
        proc = subprocess.run([sys.executable, __file__, "--worker", str(density)],
                              check=True, capture_output=True, text=True, env=env)
        cases.append(json.loads(proc.stdout))
    report = dict(python=platform.python_version(), platform=platform.system(),
                  numpy=np.__version__, pandas=pd.__version__, cases=cases,
                  budgets=dict(max_runtime_ratio=1.5, small_case_absolute_seconds=0.1,
                               max_rss_ratio=1.5, discrete_counts="exact", pq_arrays="bitwise_legacy"))
    payload = json.dumps(report, indent=2)+"\n"
    if args.output:
        Path(args.output).write_text(payload)
    print(payload)


if __name__ == "__main__":
    main()
