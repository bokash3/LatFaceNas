"""Sensitivity for the third PC-CUDA session (rounds_graphs.csv): recorded rounds 1-2 ran 1.5-1.9x slower in the
CPU-launch-bound paths (ort_cuda, ort_trt) while every CUDA Graph path was unaffected; the readiness gate timed a CUDA
Graph anchor and could not see it. Paired MACs tau differences (graph minus no graph) with all 15 rounds and without
rounds 1-2 (and without 1-2 and 7-8). 2,000 bootstrap resamples of architectures, seed 2025. Not pre-specified."""
import csv, json, os
from collections import defaultdict
import numpy as np
ROOT = os.environ.get("LATFACENAS_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
def taub(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    dx = np.sign(x[:, None] - x[None, :]); dy = np.sign(y[:, None] - y[None, :]); iu = np.triu_indices(len(x), 1)
    dx, dy = dx[iu], dy[iu]; return float(np.sum(dx * dy) / np.sqrt(np.sum(dx != 0) * np.sum(dy != 0)))
R = [r for r in csv.DictReader(open(os.path.join(ROOT, "results/stage2/compiled_pc_cuda/rounds_graphs.csv"), encoding="utf-8")) if r["pool"] != "anchor" and int(r["round"]) >= 1]
lat = defaultdict(dict); info = {}
for r in R:
    lat[(r["arch_id"], r["mode"])][int(r["round"])] = float(r["latency_ms"]); info[r["arch_id"]] = (r["pool"], float(r["macs_m"]))
for label, drop in (("all 15 rounds", []), ("without rounds 1-2", [1, 2]), ("without rounds 1-2 and 7-8", [1, 2, 7, 8])):
    keep = [k for k in range(1, 16) if k not in drop]
    print(f"== {label}")
    for pool in ("frozen42", "validation"):
        ids = sorted(a for a, (p, _) in info.items() if pool in p); macs = np.array([info[a][1] for a in ids])
        Y = {m: np.array([np.median([lat[(a, m)][k] for k in keep]) for a in ids]) for m in ("cudagraph", "ort_cuda", "ort_cuda_graph", "ort_trt", "ort_trt_graph")}
        rng = np.random.default_rng(2025); B = [rng.integers(0, len(ids), len(ids)) for _ in range(2000)]
        line = "  ".join(f"{m} {taub(macs, Y[m]):.3f}" for m in Y)
        print(f"  {pool:10s} MACs tau: {line}")
        for g, b in (("ort_cuda_graph", "ort_cuda"), ("ort_trt_graph", "ort_trt")):
            d = [taub(macs[s], Y[g][s]) - taub(macs[s], Y[b][s]) for s in B]
            print(f"     {g} - {b}: {taub(macs, Y[g]) - taub(macs, Y[b]):+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]")
