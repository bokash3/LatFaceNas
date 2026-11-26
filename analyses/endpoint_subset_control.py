"""
Exploratory control for endpoint_rescore.py overlap: how much does an endpoint's accuracy ranking change when only a
subset of its pairs of the same size is used, whatever the identities? 20 random subsets per endpoint (seed 2025):
CALFW and CPLFW keep 6 of their 10 folds (as folds 5-10 do); XQLFW keeps, inside every fold, as many pairs as the
overlap-free subset keeps there. Reports Kendall tau-b between all-pair and subset accuracies over the 137 architectures.
usage: python endpoint_subset_control.py --scores ../results/stage2/endpoint_scores/ema_200 --bin-dir <faces_emore>
       --lfw-pairs <pairs.txt> --xqlfw-pairs <xqlfw_pairs.txt> --calfw-zip <calfw.zip> --cplfw-zip <cplfw.zip>
"""
import argparse, csv, os
import numpy as np
import endpoint_rescore as er

def fold_acc(s, iss, folds, keep):
    """vectorized endpoint_rescore.fold_accuracy (same grid, same first-best threshold rule)"""
    accs = []
    for k in np.unique(folds[keep]):
        tr = (folds != k) & keep; te = (folds == k) & keep
        a = ((s[tr][:, None] > er.THRESHOLDS[None, :]) == iss[tr][:, None]).mean(0)
        t = er.THRESHOLDS[int(np.argmax(a))] if a.max() > 0 else 0.0
        accs.append(np.mean((s[te] > t) == iss[te]))
    return float(np.mean(accs)) * 100.0


ap = argparse.ArgumentParser()
ap.add_argument("--endpoint", choices=["xqlfw", "calfw", "cplfw"], required=True)
for k in ("--scores", "--bin-dir", "--lfw-pairs", "--xqlfw-pairs", "--calfw-zip", "--cplfw-zip"): ap.add_argument(k, required=True)
a = ap.parse_args()
ref = {r["arch_id"] for r in csv.DictReader(open(os.path.join(er.HERE, "..", "results", "stage2", "endpoint_accuracy.csv"), encoding="utf-8"))}
files = sorted(f for f in os.listdir(a.scores) if f.endswith(".npz") and f[:-4] in ref)
S = {n: np.array([np.load(os.path.join(a.scores, f))[n] for f in files], dtype=np.float64) for n in (a.endpoint,)}
lfw, _ = er.lfw_ids(a.lfw_pairs); search = set().union(*lfw[:2000])
xq, _ = er.lfw_ids(a.xqlfw_pairs); keep_xq = np.array([not (p & search) for p in xq])
folds = np.repeat(np.arange(10), 600); rng = np.random.default_rng(2025 + ["xqlfw", "calfw", "cplfw"].index(a.endpoint))
for n in (a.endpoint,):
    iss = er.issame_of(os.path.join(a.bin_dir, f"{n}.bin"))
    full = np.array([fold_acc(s, iss, folds, np.ones(6000, bool)) for s in S[n]])
    taus = []
    for _ in range(20):
        if n == "xqlfw":
            keep = np.zeros(6000, bool)
            for k in range(10):
                idx = np.where(folds == k)[0]; keep[rng.choice(idx, keep_xq[idx].sum(), replace=False)] = True
        else:
            keep = np.isin(folds, rng.choice(10, 6, replace=False))
        sub = np.array([fold_acc(s, iss, folds, keep) for s in S[n]])
        taus.append(er.taub(full, sub))
    kept = (keep_xq if n == "xqlfw" else np.arange(6000) >= 2400)
    clean = np.array([fold_acc(s, iss, folds, kept) for s in S[n]])
    print(f"  {n:6s} ({len(files)} architectures, 20 random subsets) tau-b(all pairs, overlap-free subset) {er.taub(full, clean):.3f}; "
          f"tau-b(all pairs, random subset of the same size) median {np.median(taus):.3f} (range {np.min(taus):.3f}-{np.max(taus):.3f})")
