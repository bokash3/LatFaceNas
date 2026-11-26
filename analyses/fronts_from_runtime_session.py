"""
Exploratory (PROTOCOL.md section 12): the pre-specified claim rule of measured_fronts.py applied to the PC-CUDA fronts
with latencies from a runtime session of stage2/compiled_runtime_pc_cuda.py (another execution path or another GPU).

Same rule as section 4: HV reference = (1.1 x max median latency over the pool, min endpoint accuracy - 0.1); per-seed
HV(predictor-guided) - HV(MACs-guided) in % of HV(MACs-guided); 95% interval from 5,000 joint resamples of the recorded
rounds (seed 2025); "+" if all three seeds > 0 and pooled interval > 0, on >= 2 of the 6 primary endpoints.
Fronts, endpoint accuracies and memberships are those of the article (results/stage2/latency/pools/pc_cuda.json,
results/stage2/endpoint_accuracy.csv); only the latencies change. Burn-in round 0 is excluded.

usage: python analyses/fronts_from_runtime_session.py --rounds results/stage2/compiled_pc_cuda/rounds_full.csv
       [--modes supernet_eager,standalone_eager,cudagraph,ort_cuda,ort_trt]
"""
import argparse, csv, json, os
from collections import defaultdict
import numpy as np

ROOT = os.environ.get("LATFACENAS_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SEEDS = (1337, 2027, 3141)
PRIMARY = ["lfw_heldout", "cfp_fp", "agedb_30", "xqlfw", "calfw", "cplfw"]
B = 5000

def nd(L, A):
    o = np.lexsort((-A, L)); best = -np.inf; keep = []
    for k in o:
        if A[k] > best + 1e-12: keep.append(k); best = A[k]
    return np.array(keep)

def hv(L, A, ref):
    k = nd(L, A); L, A = L[k], A[k]
    m = (L < ref[0]) & (A > ref[1]); L, A = L[m], A[m]
    if len(L) == 0: return 0.0
    return float(np.sum((np.append(L[1:], ref[0]) - L) * (A - ref[1])))

ap = argparse.ArgumentParser()
ap.add_argument("--rounds", required=True)
ap.add_argument("--modes", default=None)
args = ap.parse_args()

pool = json.load(open(os.path.join(ROOT, "results", "stage2", "latency", "pools", "pc_cuda.json"), encoding="utf-8-sig"))["pareto"]
src = {e["arch_id"]: set(e["sources"]) for e in pool}
ids = sorted(src)
acc = {r["arch_id"]: r for r in csv.DictReader(open(os.path.join(ROOT, "results", "stage2", "endpoint_accuracy.csv"), encoding="utf-8"))}
lat = defaultdict(dict)
for r in csv.DictReader(open(args.rounds, encoding="utf-8")):
    if r["pool"] == "anchor" or int(r["round"]) < 1 or r["arch_id"] not in src: continue
    lat[r["mode"]].setdefault(r["arch_id"], {})[int(r["round"])] = float(r["latency_ms"])
modes = args.modes.split(",") if args.modes else [m for m in ["supernet_eager", "standalone_eager", "cudagraph", "ort_cuda", "ort_cuda_graph", "ort_trt", "ort_trt_graph"] if m in lat]
M = {(k, s): np.array([(f"macs_s{s}" if k == "macs" else f"model_pc_cuda_s{s}") in src[i] for i in ids]) for k in ("macs", "model") for s in SEEDS}
print(f"session {os.path.basename(args.rounds)}: {len(ids)} PC-CUDA finalists; fronts and accuracies of the article, latencies of this session")
for mode in modes:
    rounds = sorted({rd for a in ids for rd in lat[mode].get(a, {})})
    if any(len(lat[mode].get(a, {})) != len(rounds) for a in ids):
        print(f"\n== {mode}: incomplete rounds, skipped"); continue
    X = np.array([[lat[mode][a][rd] for rd in rounds] for a in ids]); NR = X.shape[1]
    med = np.median(X, 1)
    rng = np.random.default_rng(2025); RS = rng.integers(0, NR, size=(B, NR))
    BM = np.stack([np.median(X[:, r], 1) for r in RS])
    print(f"\n== {mode} ({NR} rounds): HV(predictor-guided) - HV(MACs-guided), % of HV(MACs-guided)")
    verdict = {}
    for e in PRIMARY:
        A = np.array([float(acc[a][e]) for a in ids]); ref = (1.1 * med.max(), A.min() - 0.1)
        pt, bs = [], []
        for s in SEEDS:
            a, b = M[("model", s)], M[("macs", s)]
            pt.append((hv(med[a], A[a], ref) - hv(med[b], A[b], ref)) / hv(med[b], A[b], ref) * 100)
            bs.append(np.array([(hv(BM[j, a], A[a], ref) - hv(BM[j, b], A[b], ref)) / hv(BM[j, b], A[b], ref) * 100 for j in range(B)]))
        pooled = np.array(bs).mean(0); lo, hi = np.percentile(pooled, [2.5, 97.5])
        sign = "+" if all(x > 0 for x in pt) and lo > 0 else ("-" if all(x < 0 for x in pt) and hi < 0 else "0")
        verdict[e] = sign
        print(f"  {e:12s} " + "/".join(f"{p:+.1f}" for p in pt) + f" | pooled {np.mean(pt):+.1f} [{lo:+.1f}, {hi:+.1f}] -> {sign}")
    npos = sum(v == "+" for v in verdict.values()); nneg = sum(v == "-" for v in verdict.values())
    rule = "PREDICTOR BETTER" if npos >= 2 else ("MACs BETTER" if nneg >= 2 else "NO DIFFERENCE")
    print(f"  rule: '+' on {npos}, '-' on {nneg} -> {rule}")
