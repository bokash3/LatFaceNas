"""
Post hoc sensitivity (not pre-specified): the pre-specified claim rule of measured_fronts.py re-applied with other
HV reference points. Everything else is identical to measured_fronts.py (same pools, same 15 recorded rounds,
same 5,000 joint round resamples with seed 2025, same rule: same sign in all 3 seeds AND pooled 95% interval
excluding 0, on >= 2 of the 6 primary endpoints).
Reference = (f_lat x max measured latency, min endpoint accuracy - d_acc) for f_lat in {1.1, 1.5}, d_acc in {0.1, 1, 3}.
(f_lat=1.1, d_acc=0.1) is the pre-specified reference and must reproduce out_measured_<target>.txt.
usage: python hv_ref_sensitivity.py <target>
"""
import json, os, sys
import numpy as np, pandas as pd

ROOT = os.environ.get("LATFACENAS_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
R = os.path.join(ROOT, "results")
T = sys.argv[1] if len(sys.argv) > 1 else "pc_cuda"
SEEDS = (1337, 2027, 3141)
PRIMARY = ["lfw_heldout", "cfp_fp", "agedb_30", "xqlfw", "calfw", "cplfw"]
CFG = [(1.1, 0.1), (1.1, 1.0), (1.1, 3.0), (1.5, 0.1), (1.5, 1.0), (1.5, 3.0)]
B = 5000

pool = json.load(open(os.path.join(R, "stage2", "latency", "pools", f"{T}.json"), encoding="utf-8"))["pareto"]
src = {e["arch_id"]: set(e["sources"]) for e in pool}
lat_dir = os.path.join(R, "stage2", "latency", T)
if T.startswith("pc_"):
    S = pd.read_csv(os.path.join(lat_dir, "summary.csv"), encoding="utf-8-sig"); cols = [f"exec_r{i}_ms" for i in range(1, 16)]
else:
    S = pd.read_csv(os.path.join(lat_dir, "final.csv"), encoding="utf-8-sig"); cols = [f"r{i}_ms" for i in range(1, 16)]
S = S.set_index("arch_id"); X = S[cols].astype(float); ids = list(X.index); NR = len(cols)
E = pd.read_csv(os.path.join(R, "stage2", "endpoint_accuracy.csv")).set_index("arch_id").loc[ids]
M = {(k, s): np.array([(f"macs_s{s}" if k == "macs" else f"model_{T}_s{s}") in src[i] for i in ids])
     for k in ("macs", "model") for s in SEEDS}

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

rng = np.random.default_rng(2025)
RS = rng.integers(0, NR, size=(B, NR))
Xv = X.values; med = np.median(Xv, 1)
BM = np.stack([np.median(Xv[:, r], 1) for r in RS])

print(f"target {T}: post hoc HV-reference sensitivity of the pre-specified claim rule")
print("cells: per-seed point estimates s1337/s2027/s3141 (%) | pooled [95% CI] -> sign\n")
out = {}
for f_lat, d_acc in CFG:
    verdict = {}
    print(f"== reference = ({f_lat} x max latency, min accuracy - {d_acc})" + ("   [pre-specified]" if (f_lat, d_acc) == (1.1, 0.1) else ""))
    for e in PRIMARY:
        A = E[e].values.astype(float); ref = (f_lat * med.max(), A.min() - d_acc)
        pt, bs = [], []
        for s in SEEDS:
            a, b = M[("model", s)], M[("macs", s)]
            pt.append((hv(med[a], A[a], ref) - hv(med[b], A[b], ref)) / hv(med[b], A[b], ref) * 100)
            bs.append(np.array([(hv(BM[j, a], A[a], ref) - hv(BM[j, b], A[b], ref)) / hv(BM[j, b], A[b], ref) * 100 for j in range(B)]))
        pooled = np.array(bs).mean(0); lo, hi = np.percentile(pooled, [2.5, 97.5])
        sign = "+" if all(x > 0 for x in pt) and lo > 0 else ("-" if all(x < 0 for x in pt) and hi < 0 else "0")
        verdict[e] = sign
        print(f"  {e:12s} " + "/".join(f"{p:+.1f}" for p in pt) + f" | {np.mean(pt):+.1f} [{lo:+.1f}, {hi:+.1f}] -> {sign}")
    npos = sum(v == "+" for v in verdict.values()); nneg = sum(v == "-" for v in verdict.values())
    rule = "PREDICTOR BETTER" if npos >= 2 else ("MACs BETTER" if nneg >= 2 else "NO DIFFERENCE")
    print(f"  rule: '+' on {npos}, '-' on {nneg} -> {rule}\n")
    out[f"{f_lat}_{d_acc}"] = {"signs": verdict, "rule": rule}
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"hv_ref_sensitivity_{T}.json"), "w"), indent=1)
