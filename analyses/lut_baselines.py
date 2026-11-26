"""
Exploratory (not specified in the analysis plan): two simple latency baselines fitted on the 42-architecture profiling
pool and tested on the validation pools, next to the article's predictor, MACs and block count.
  MACs+blocks : ordinary least squares on [1, MACs, total blocks].
  LUT         : additive lookup table, latency = c0 + sum over blocks of c[stage, k, t] (45 block types),
                fitted to end-to-end latency by non-negative least squares (no per-operator measurements exist,
                so the table is learned from whole-network latencies rather than measured operator by operator).
Fidelity: Kendall tau-b with the measured median latency of each validation pool; 95% CI from 2,000 bootstrap
resamples of architectures (seed 2025); leave-one-out tau-b on the 42-pool for the fitted baselines.
Predictor values are those stored with the search fronts (as in fidelity_new_pools.py).
usage: python lut_baselines.py
"""
import csv, json, os
import numpy as np
from scipy.optimize import nnls
from common import arch_id, macs as macs_of
ROOT = os.environ.get("LATFACENAS_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CFG = {"pc_cuda": ("summary.csv", "exec_median_ms", "PC-torch-cuda", "pc_torch_cuda_ms"),
       "pc_cpu": ("summary.csv", "exec_median_ms", "PC-torch-cpu", "pc_torch_cpu_ms"),
       "phone_gpu": ("final.csv", "median_ms", "Phone-GPU", "phone_gpu_ms"),
       "phone_cpu": ("final.csv", "median_ms", "Phone-CPU", "phone_cpu_ms")}
TYPES = [(s, k, t) for s in range(5) for k in (3, 5, 7) for t in (2, 4, 6)]

def taub(x, y):
    dx = np.sign(x[:, None] - x[None, :]); dy = np.sign(y[:, None] - y[None, :])
    iu = np.triu_indices(len(x), 1); dx, dy = dx[iu], dy[iu]
    s = np.sum(dx * dy); nx = np.sum(dx != 0); ny = np.sum(dy != 0)
    return s / np.sqrt(nx * ny) if nx and ny else np.nan

def f_mb(a): return np.array([1.0, macs_of(a), sum(a["depths"])])
def f_lut(a):
    v = np.zeros(1 + len(TYPES)); v[0] = 1.0
    for s in range(5):
        for j in range(a["depths"][s]): v[1 + TYPES.index((s, a["k"][s][j], a["t"][s][j]))] += 1
    return v
def fit(kind, X, y): return np.linalg.lstsq(X, y, rcond=None)[0] if kind == "mb" else nnls(X, y)[0]

frozen = json.load(open(os.path.join(ROOT, "frozen", "diverse_archs.json"), encoding="utf-8-sig"))["pareto"]
lt = {r["arch_id"]: r for r in csv.DictReader(open(os.path.join(ROOT, "results", "latency_table.csv"), encoding="utf-8-sig"))}
fa = [e["arch"] for e in frozen]; fid = [arch_id(a) for a in fa]
assert all(i in lt for i in fid) and len(set(fid)) == 42, "frozen pool and latency table disagree"
print("Latency baselines fitted on the 42-pool, tested on the validation pools (Kendall tau-b with measured median latency)")
for t, (fn, col, key, ltcol) in CFG.items():
    y42 = np.array([float(lt[i][ltcol]) for i in fid])
    loo = {}
    for kind, ff in (("mb", f_mb), ("lut", f_lut)):
        X = np.array([ff(a) for a in fa]); p = np.zeros(42)
        for i in range(42):
            m = np.arange(42) != i; p[i] = X[i] @ fit(kind, X[m], y42[m])
        loo[kind] = taub(p, y42)
    R = os.path.join(ROOT, "results", "stage2")
    meas = {r["arch_id"]: float(r[col]) for r in csv.DictReader(open(os.path.join(R, "latency", t, fn), encoding="utf-8-sig"))}
    pool = json.load(open(os.path.join(R, "latency", "pools", f"{t}.json"), encoding="utf-8-sig"))
    arch = {e["arch_id"]: e["arch"] for e in pool["pareto"]}
    pred = {}
    for path in pool["fronts"].values():
        for e in json.load(open(os.path.join(ROOT, path), encoding="utf-8-sig"))["pareto"]:
            pred.setdefault(e["arch_id"], e.get("predicted_latency_ms_by_target", {}).get(key, e.get("predicted_latency_ms")))
    ids = sorted(meas); y = np.array([meas[i] for i in ids])
    Xmb = np.array([f_mb(arch[i]) for i in ids]); Xl = np.array([f_lut(arch[i]) for i in ids])
    wmb = fit("mb", np.array([f_mb(a) for a in fa]), y42); wl = fit("lut", np.array([f_lut(a) for a in fa]), y42)
    S = {"predictor": np.array([pred[i] for i in ids]), "MACs": np.array([macs_of(arch[i]) for i in ids]),
         "blocks": np.array([sum(arch[i]["depths"]) for i in ids], float), "MACs+blocks": Xmb @ wmb, "LUT": Xl @ wl}
    unseen = sum(1 for i in ids for s in range(5) for j in range(arch[i]["depths"][s])
                 if np.all(np.array([f_lut(a) for a in fa])[:, 1 + TYPES.index((s, arch[i]["k"][s][j], arch[i]["t"][s][j]))] == 0))
    rng = np.random.default_rng(2025); Bs = [rng.integers(0, len(ids), len(ids)) for _ in range(2000)]
    parts = []
    for k, x in S.items():
        bs = np.array([taub(x[b], y[b]) for b in Bs]); lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        parts.append(f"{k} {taub(x, y):.3f} [{lo:.2f},{hi:.2f}]")
    print(f"  {t:9s} n={len(ids)} | " + " | ".join(parts))
    print(f"  {'':9s} LOO tau-b on the 42-pool: MACs+blocks {loo['mb']:.3f}, LUT {loo['lut']:.3f}; "
          f"LUT block types with non-zero cost: {(wl[1:] > 0).sum()}/45; validation blocks of a type absent from the 42-pool: {unseen}")
