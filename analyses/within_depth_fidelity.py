"""
Exploratory: does the latency predictor rank architectures of EQUAL block count (where block count is tied
and cannot rank them)? For every validation pool, all pairs of finalists with the same total block count are
scored: concordant if the signal orders them as measured median latency does. Reports the share of
concordant pairs (ties in the signal count as half) and a stratified Kendall tau over these pairs,
with 95% intervals from 2,000 bootstrap resamples of architectures (seed 2025).
Run from the repository root:  python analyses/within_depth_fidelity.py
"""
import csv, json, os
import numpy as np
ROOT = os.environ.get("LATFACENAS_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CFG = {"pc_cuda": ("summary.csv", "exec_median_ms", "PC-torch-cuda"), "pc_cpu": ("summary.csv", "exec_median_ms", "PC-torch-cpu"),
       "phone_gpu": ("final.csv", "median_ms", "Phone-GPU"), "phone_cpu": ("final.csv", "median_ms", "Phone-CPU")}

def within(x, y, g):
    i, j = np.triu_indices(len(x), 1); m = g[i] == g[j]; i, j = i[m], j[m]
    dy = np.sign(y[i] - y[j]); dx = np.sign(x[i] - x[j]); keep = dy != 0
    dy, dx = dy[keep], dx[keep]
    if len(dy) == 0: return np.nan, np.nan, 0
    conc = np.mean(np.where(dx == 0, 0.5, (dx == dy).astype(float)))
    tau = np.sum(dx * dy) / np.sqrt(np.sum(dx != 0) * len(dy)) if np.sum(dx != 0) else np.nan
    return conc, tau, len(dy)

print("Within-equal-depth ranking on the validation pools (pairs with the same total block count)")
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
    y = np.array([meas[a] for a in ids]); g = np.array([blocks[a] for a in ids])
    S = {"predictor": np.array([pred[a] for a in ids], float), "MACs": np.array([macs[a] for a in ids], float)}
    rng = np.random.default_rng(2025); B = [rng.integers(0, len(ids), len(ids)) for _ in range(2000)]
    parts = []
    for k, x in S.items():
        c, tau, n = within(x, y, g)
        bs = np.array([within(x[b], y[b], g[b])[1] for b in B]); lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        parts.append(f"{k}: concordant {c*100:.1f}%  tau {tau:.3f} [{lo:.2f},{hi:.2f}]")
    _, _, n = within(S["MACs"], y, g)
    print(f"  {t:9s} n={len(ids)} same-depth pairs={n} | " + " | ".join(parts))
