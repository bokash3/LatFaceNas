"""
Out-of-sample latency-proxy fidelity on the second-stage validation pools (manuscript Table 1b).
For each target: Kendall tau-b between measured median latency and (a) the latency predictor's prediction,
(b) MACs, (c) block count; 95% intervals from 2,000 bootstrap resamples of architectures (seed 2025); MAPE of the predictor.
Predictions are those stored with the search fronts (the clamped prediction the search used).
Run from the repository root:  python analyses/fidelity_new_pools.py
"""
import csv, json, os
import numpy as np
ROOT = os.environ.get("LATFACENAS_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CFG = {"pc_cuda": ("summary.csv", "exec_median_ms", "PC-torch-cuda"), "pc_cpu": ("summary.csv", "exec_median_ms", "PC-torch-cpu"),
       "phone_gpu": ("final.csv", "median_ms", "Phone-GPU"), "phone_cpu": ("final.csv", "median_ms", "Phone-CPU")}

def taub(x, y):
    dx = np.sign(x[:, None] - x[None, :]); dy = np.sign(y[:, None] - y[None, :])
    iu = np.triu_indices(len(x), 1); dx, dy = dx[iu], dy[iu]
    n0 = len(dx); s = np.sum(dx * dy); nx = np.sum(dx != 0); ny = np.sum(dy != 0)
    return s / np.sqrt(nx * ny) if nx and ny else np.nan

print("Out-of-sample latency-proxy fidelity on the second-stage pools (Kendall tau-b vs measured median latency; "
      "95% CI by architecture bootstrap, 2,000 resamples, seed 2025)")
for t, (fn, col, key) in CFG.items():
    R = os.path.join(ROOT, "results", "stage2")
    meas = {r["arch_id"]: float(r[col]) for r in csv.DictReader(open(os.path.join(R, "latency", t, fn), encoding="utf-8-sig"))}
    pool = json.load(open(os.path.join(R, "latency", "pools", f"{t}.json"), encoding="utf-8-sig"))
    pred, macs, blocks = {}, {}, {}
    for path in pool["fronts"].values():
        for e in json.load(open(os.path.join(ROOT, path), encoding="utf-8-sig"))["pareto"]:
            p = e.get("predicted_latency_ms_by_target", {}).get(key, e.get("predicted_latency_ms"))
            pred.setdefault(e["arch_id"], p); macs[e["arch_id"]] = e["macs_m"]; blocks[e["arch_id"]] = e["n_blocks"]
    ids = sorted(meas)
    y = np.array([meas[a] for a in ids]); S = {"model": np.array([pred[a] for a in ids]), "MACs": np.array([macs[a] for a in ids]), "blocks": np.array([blocks[a] for a in ids], float)}
    rng = np.random.default_rng(2025); B = [rng.integers(0, len(ids), len(ids)) for _ in range(2000)]
    out = []
    for k, x in S.items():
        bs = np.array([taub(x[b], y[b]) for b in B])
        lo, hi = np.nanpercentile(bs, [2.5, 97.5]); out.append(f"{k} {taub(x, y):.3f} [{lo:.2f},{hi:.2f}]")
    mape = np.mean(np.abs(S["model"] - y) / y) * 100
    print(f"  {t:9s} n={len(ids)} | " + " | ".join(out) + f" | model MAPE {mape:.1f}%")
