"""
Post hoc (not pre-specified): round-to-round stability of the latency measurements and of the proxy rankings.

(a) Second-stage validation pools (15 recorded rounds per target): Kendall tau-b of predictor / MACs / block count
    against EACH round's latency (median and range over rounds), next to the value against the 15-round median
    (= Table 1b); mean pairwise tau-b between the rankings of different rounds (test-retest).
(b) Anchor drift in every session (second-stage pools and the 42-architecture profiling sessions): the fixed anchor
    architecture is timed at the start, middle and end of every round; per-round anchor mean, its CV across rounds,
    total change first->last round, linear trend in % of the mean per round, and Spearman rho(round, anchor) with a permutation p.
(c) 42-architecture profiling pool (5 rounds PC, 3 rounds phone): per-round tau-b of MACs and block count.
"""
import csv, json, os
from collections import defaultdict
import numpy as np

def spearmanr(x, y, n_perm=10000):
    """Spearman rho with a two-sided permutation p-value (numpy only; seed 2025)"""
    rk = lambda v: np.argsort(np.argsort(v)).astype(float)
    a, b = rk(np.asarray(x, float)), rk(np.asarray(y, float))
    r = np.corrcoef(a, b)[0, 1]
    g = np.random.default_rng(2025)
    null = np.array([np.corrcoef(a, g.permutation(b))[0, 1] for _ in range(n_perm)])
    return r, (np.sum(np.abs(null) >= abs(r) - 1e-12) + 1) / (n_perm + 1)

ROOT = os.environ.get("LATFACENAS_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REV = os.path.join(ROOT, "results", "stage2")
TG = {"pc_cuda": "PC-torch-cuda", "pc_cpu": "PC-torch-cpu", "phone_gpu": "Phone-GPU", "phone_cpu": "Phone-CPU"}

def taub(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    dx = np.sign(x[:, None] - x[None, :]); dy = np.sign(y[:, None] - y[None, :])
    iu = np.triu_indices(len(x), 1); dx, dy = dx[iu], dy[iu]
    nx, ny = np.sum(dx != 0), np.sum(dy != 0)
    return np.sum(dx * dy) / np.sqrt(nx * ny)

def rows(p): return list(csv.DictReader(open(p, encoding="utf-8-sig")))

EXCL = {"pc_cpu": [12]}   # documented power interruption at the start of recorded round 12 (PROTOCOL.md section 10)

def anchor_stats(path, col, drop=()):
    per = defaultdict(list)
    for r in rows(path):
        if int(r["round"]) not in drop: per[int(r["round"])].append(float(r[col]))
    k = sorted(per); a = np.array([np.mean(per[i]) for i in k])
    within = np.array([(per[i][-1] - per[i][0]) / per[i][0] * 100 for i in k if len(per[i]) >= 2])
    slope = np.polyfit(np.array(k, float), a, 1)[0] / a.mean() * 100
    rho, p = spearmanr(k, a) if len(k) >= 4 else (np.nan, np.nan)
    return len(k), a.mean(), a.std(ddof=1) / a.mean() * 100, (a[-1] - a[0]) / a[0] * 100, slope, rho, p, np.median(np.abs(within))

print("(a) Second-stage validation pools: tau-b against each round's latency (median [min, max] over rounds) | vs 15-round median")
for t, key in TG.items():
    if t.startswith("pc_"):
        S = rows(os.path.join(REV, "latency", t, "summary.csv")); cols = [f"exec_r{i}_ms" for i in range(1, 16)]; medc = "exec_median_ms"
    else:
        S = rows(os.path.join(REV, "latency", t, "final.csv")); cols = [f"r{i}_ms" for i in range(1, 16)]; medc = "median_ms"
    pool = json.load(open(os.path.join(REV, "latency", "pools", f"{t}.json"), encoding="utf-8-sig"))
    pred, macs, blocks = {}, {}, {}
    for path in pool["fronts"].values():
        for e in json.load(open(os.path.join(ROOT, path), encoding="utf-8-sig"))["pareto"]:
            pred.setdefault(e["arch_id"], e.get("predicted_latency_ms_by_target", {}).get(key, e.get("predicted_latency_ms")))
            macs[e["arch_id"]] = e["macs_m"]; blocks[e["arch_id"]] = e["n_blocks"]
    ids = [r["arch_id"] for r in S]
    Y = np.array([[float(r[c]) for c in cols] for r in S]); med = np.array([float(r[medc]) for r in S])
    line = []
    for name, d in (("predictor", pred), ("MACs", macs), ("blocks", blocks)):
        x = [d[a] for a in ids]; per = np.array([taub(x, Y[:, j]) for j in range(Y.shape[1])])
        line.append(f"{name} {np.median(per):.3f} [{per.min():.3f}, {per.max():.3f}] | {taub(x, med):.3f}")
    rr = [taub(Y[:, i], Y[:, j]) for i in range(Y.shape[1]) for j in range(i + 1, Y.shape[1])]
    print(f"  {t:9s} n={len(ids)}: " + "  ||  ".join(line) + f"  ||  round-vs-round tau mean {np.mean(rr):.3f} (min {np.min(rr):.3f})")
    if t in EXCL:
        keep = [j for j in range(Y.shape[1]) if j + 1 not in EXCL[t]]; line = []
        for name, d in (("predictor", pred), ("MACs", macs), ("blocks", blocks)):
            x = [d[a] for a in ids]; per = np.array([taub(x, Y[:, j]) for j in keep])
            line.append(f"{name} {np.median(per):.3f} [{per.min():.3f}, {per.max():.3f}]")
        rr = [taub(Y[:, i], Y[:, j]) for i in keep for j in keep if i < j]
        print(f"  {'':9s} without round {EXCL[t]}: " + "  ||  ".join(line) + f"  ||  round-vs-round tau mean {np.mean(rr):.3f} (min {np.min(rr):.3f})")

print("\n(b) Anchor drift (anchor timed at start/mid/end of each round)")
print("  session                    rounds  mean ms   CV%   first->last%  trend %/round  Spearman rho (p)  median |start->end| within round %")
for t in TG:
    for label, path, col in ((f"stage2 {t}", os.path.join(REV, "latency", t, "anchor.csv"), "exec_ms" if t.startswith("pc_") else "latency_ms"),
                             (f"42-pool {t}", os.path.join(ROOT, "data", "profiling", t, "anchor.csv"), "exec_ms" if t.startswith("pc_") else "latency_ms")):
        if not os.path.exists(path): continue
        n, m, cv, fl, sl, rho, p, w = anchor_stats(path, col)
        print(f"  {label:26s} {n:5d}  {m:8.3f}  {cv:5.1f}  {fl:+11.1f}  {sl:+12.2f}   {rho:+.2f} ({p:.2f})       {w:.1f}")
        if label.startswith("stage2") and t in EXCL:
            n, m, cv, fl, sl, rho, p, w = anchor_stats(path, col, EXCL[t])
            print(f"  {label + ' w/o r12':26s} {n:5d}  {m:8.3f}  {cv:5.1f}  {fl:+11.1f}  {sl:+12.2f}   {rho:+.2f} ({p:.2f})       {w:.1f}")

print("\n(c) 42-architecture profiling pool: per-round tau-b vs that round's latency")
for t in TG:
    R_ = rows(os.path.join(ROOT, "data", "profiling", t, "rounds.csv"))
    col = "exec_ms" if t.startswith("pc_") else "latency_ms"
    per = defaultdict(dict); mac, blk = {}, {}
    for r in R_:
        per[int(r["round"])][r["arch_id"]] = float(r[col]); mac[r["arch_id"]] = float(r["macs_m"]); blk[r["arch_id"]] = float(r["blocks"])
    tm, tb = [], []
    for k in sorted(per):
        ids = sorted(per[k]); y = [per[k][a] for a in ids]
        tm.append(taub([mac[a] for a in ids], y)); tb.append(taub([blk[a] for a in ids], y))
    print(f"  {t:9s} rounds={len(per)} n={len(per[1])}: MACs " + " ".join(f"{v:.3f}" for v in tm) +
          f"  (range {max(tm)-min(tm):.3f}) | blocks " + " ".join(f"{v:.3f}" for v in tb) + f"  (range {max(tb)-min(tb):.3f})")
