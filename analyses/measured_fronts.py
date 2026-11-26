"""
Pre-specified comparison (stage2/PROTOCOL.md section 4) on MEASURED latency for one target.

For each seed s in {1337, 2027, 3141} and each endpoint e:
  front_MACs(s)  = measured Pareto set of the macs_s<s> finalists   (measured median latency, endpoint accuracy)
  front_model(s) = measured Pareto set of the model_<t>_s<s> finalists
  HV with reference r = (1.1 x max measured latency over the pool, min endpoint accuracy over the pool - 0.1)
  diff(s) = HV(model) - HV(MACs); pooled = mean over seeds
  95% intervals: 5,000 joint resamples of the 15 recorded rounds (seed 2025), same resample for every architecture
  coverage: share of each measured front not dominated by the other front
Claim rule: model better on t if diff(s) > 0 for all 3 seeds AND pooled interval > 0, on >= 2 primary endpoints;
reverse claim symmetric; otherwise "no difference".
Secondary: tie-rule re-ranking regret (MACs vs predicted latency) over the whole pool, every endpoint.

usage: python measured_fronts.py <target> [--exclude-rounds 12,...]   (pc_cuda | pc_cpu | phone_gpu | phone_cpu)
--exclude-rounds: documented deviation only (e.g. a power interruption); report both analyses.
"""
import json, os, sys
import numpy as np, pandas as pd

ROOT = os.environ.get("LATFACENAS_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
R = os.path.join(ROOT, "results")
T = sys.argv[1] if len(sys.argv) > 1 else "pc_cuda"
SEEDS = (1337, 2027, 3141)
PRIMARY = ["lfw_heldout", "cfp_fp", "agedb_30", "xqlfw", "calfw", "cplfw"]
ALL_EP = PRIMARY + ["lfw_full"]
TG = {"pc_cuda": "PC-torch-cuda", "pc_cpu": "PC-torch-cpu", "phone_gpu": "Phone-GPU", "phone_cpu": "Phone-CPU"}
B = 5000

pool = json.load(open(os.path.join(R, "stage2", "latency", "pools", f"{T}.json"), encoding="utf-8"))["pareto"]
src = {e["arch_id"]: set(e["sources"]) for e in pool}
lat_dir = os.path.join(R, "stage2", "latency", T)
if T.startswith("pc_"):
    S = pd.read_csv(os.path.join(lat_dir, "summary.csv"), encoding="utf-8-sig")
    cols = [f"exec_r{i}_ms" for i in range(1, 16)]
else:
    S = pd.read_csv(os.path.join(lat_dir, "final.csv"), encoding="utf-8-sig")
    cols = [f"r{i}_ms" for i in range(1, 16)]
S = S.set_index("arch_id")
EXCL = [int(v) for v in sys.argv[sys.argv.index("--exclude-rounds") + 1].split(",")] if "--exclude-rounds" in sys.argv else []
cols = [c for i, c in enumerate(cols, 1) if i not in EXCL]
NR = len(cols)
if EXCL: print(f"[deviation] excluded recorded rounds: {EXCL} -> {NR} rounds used")
X = S[cols].astype(float)                     # architectures x rounds
ids = list(X.index)
assert set(ids) == set(src), "pool and measurement disagree"
E = pd.read_csv(os.path.join(R, "stage2", "endpoint_accuracy.csv")).set_index("arch_id").loc[ids]

def members(kind, s):
    name = f"macs_s{s}" if kind == "macs" else f"model_{T}_s{s}"
    return np.array([name in src[i] for i in ids])

def nd(L, A):
    o = np.lexsort((-A, L)); best = -np.inf; keep = []
    for k in o:
        if A[k] > best + 1e-12: keep.append(k); best = A[k]
    return np.array(keep)

def hv(L, A, ref):
    k = nd(L, A); L, A = L[k], A[k]
    m = (L < ref[0]) & (A > ref[1]); L, A = L[m], A[m]
    if len(L) == 0: return 0.0
    nxt = np.append(L[1:], ref[0])
    return float(np.sum((nxt - L) * (A - ref[1])))

def dominated_share(La, Aa, Lb, Ab):
    """share of front a (its own Pareto set) dominated by some member of front b's Pareto set"""
    ka, kb = nd(La, Aa), nd(Lb, Ab)
    d = 0
    for i in ka:
        if np.any((Lb[kb] <= La[i]) & (Ab[kb] >= Aa[i]) & ((Lb[kb] < La[i]) | (Ab[kb] > Aa[i]))): d += 1
    return d / len(ka)

rng = np.random.default_rng(2025)
RS = rng.integers(0, NR, size=(B, NR))
Xv = X.values
med = np.median(Xv, 1)
BM = np.stack([np.median(Xv[:, r], 1) for r in RS])     # B x n

M = {(k, s): members(k, s) for k in ("macs", "model") for s in SEEDS}
print(f"target {T}: {len(ids)} architectures measured | front sizes: " +
      ", ".join(f"{k}_s{s}={M[(k,s)].sum()}" for k in ("macs", "model") for s in SEEDS))
print("\n== HV(model) - HV(MACs) on MEASURED latency, in % of HV(MACs); [95% CI over round resamples]")
verdict = {}
for e in ALL_EP:
    A = E[e].values.astype(float)
    ref = (1.1 * med.max(), A.min() - 0.1)   # reference fixed from the point estimate (pre-specified)
    pt, bs = [], []
    for s in SEEDS:
        a, b = M[("model", s)], M[("macs", s)]
        hm, hb = hv(med[a], A[a], ref), hv(med[b], A[b], ref)
        pt.append((hm - hb) / hb * 100)
        bs.append(np.array([(hv(BM[j, a], A[a], ref) - hv(BM[j, b], A[b], ref)) / hv(BM[j, b], A[b], ref) * 100 for j in range(B)]))
    bs = np.array(bs)                          # seeds x B
    pooled = bs.mean(0); lo, hi = np.percentile(pooled, [2.5, 97.5])
    per = [np.percentile(x, [2.5, 97.5]) for x in bs]
    sign = "+" if all(x > 0 for x in pt) and lo > 0 else ("-" if all(x < 0 for x in pt) and hi < 0 else "0")
    if e in PRIMARY: verdict[e] = sign
    cov = []
    for s in SEEDS:
        a, b = M[("model", s)], M[("macs", s)]
        cov.append((1 - dominated_share(med[a], A[a], med[b], A[b]), 1 - dominated_share(med[b], A[b], med[a], A[a])))
    tag = "" if e in PRIMARY else "   (continuity only)"
    print(f"  {e:12s} " + "  ".join(f"s{s}: {p:+6.1f} [{c[0]:+6.1f},{c[1]:+6.1f}]" for s, p, c in zip(SEEDS, pt, per)) +
          f"  | pooled {np.mean(pt):+6.1f} [{lo:+6.1f},{hi:+6.1f}] -> {sign}{tag}")
    print(f"  {'':12s} coverage (non-dominated share) model/MACs: " + "  ".join(f"s{s}: {c[0]:.2f}/{c[1]:.2f}" for s, c in zip(SEEDS, cov)))
npos = sum(v == "+" for v in verdict.values()); nneg = sum(v == "-" for v in verdict.values())
rule = "LATENCY MODEL BETTER" if npos >= 2 else ("MACs BETTER" if nneg >= 2 else "NO DIFFERENCE")
print(f"\n== Claim rule on {T}: '+' on {npos} primary endpoints, '-' on {nneg} -> {rule}")

# secondary: tie-rule regret over the whole pool
predf = os.path.join(R, "stage2", "search")
pl = {}
for f in os.listdir(predf):
    if f.endswith(".json"):
        for e in json.load(open(os.path.join(predf, f), encoding="utf-8-sig"))["pareto"]:
            pl[e["arch_id"]] = e["predicted_latency_ms_by_target"][TG[T]]
st = json.load(open(os.path.join(R, "stage03", f"{T}.json"), encoding="utf-8-sig"))["pareto"]
for e in st: pl.setdefault(e["arch_id"], e["predicted_latency_ms"])
pred = np.array([pl[i] for i in ids]); macs = S["macs_m"].astype(float).values
print("\n== Secondary: tie-rule regret over the whole pool (mean over 60 thresholds; MACs | latency model)")
for e in ALL_EP:
    acc = E[e].values.astype(float); th = np.linspace(acc.min(), acc.max(), 60); res = []
    for key in (macs, pred):
        r = []
        for t in th:
            el = np.where(acc >= t - 1e-9)[0]; pick = el[np.argmin(key[el])]; best = med[el].min()
            v = (med[pick] - best) / best * 100
            r.append(v if (BM[:, pick] > BM[:, el].min(1) + 1e-12).mean() >= 0.95 else 0.0)
        res.append((np.mean(r), int(np.sum(np.array(r) > 0))))
    print(f"  {e:12s} MACs {res[0][0]:5.2f}% ({res[0][1]}/60)  |  model {res[1][0]:5.2f}% ({res[1][1]}/60)")

# reproducibility vs stage05 (seed-1337 finalists measured in the original session)
p5 = os.path.join(R, "stage05", T, "summary.csv" if T.startswith("pc_") else "final.csv")
if os.path.exists(p5):
    O = pd.read_csv(p5, encoding="utf-8-sig").set_index("arch_id")
    oc = "exec_median_ms" if "exec_median_ms" in O.columns else [c for c in O.columns if "median" in c][0]
    com = [i for i in O.index if i in X.index]
    from scipy.stats import kendalltau
    ratio = med[[ids.index(i) for i in com]] / O.loc[com, oc].values
    print(f"\n== Reproducibility vs stage05 ({len(com)} common architectures): new/old median ratio "
          f"mean {ratio.mean():.3f} (range {ratio.min():.3f}-{ratio.max():.3f}); rank tau "
          f"{kendalltau(med[[ids.index(i) for i in com]], O.loc[com, oc].values).statistic:.2f}")
