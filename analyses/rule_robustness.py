"""
Exploratory (not specified in the analysis plan): robustness of the pre-specified claim rule of measured_fronts.py.

For one target, with the same fronts, measured latencies (15 recorded rounds), endpoint accuracies, HV reference and
5,000 joint round resamples (seed 2025) as measured_fronts.py:
  (a) the full rule, reproduced (must match out_measured_<target>.txt);
  (b) the rule on the second-stage seeds only (2027, 3141): both seeds of the same sign and pooled interval excluding 0;
  (c) seed-label randomization: the rule applied to all 2^3 ways of swapping the predictor/MACs labels within seeds
      (under no effect of the cost objective each swap pattern is equally likely);
  (d) matched-budget accuracy: for each seed and endpoint, the best endpoint accuracy each front reaches within a
      latency budget x, averaged over budgets x in the window covered by both fronts (from the faster front's fastest
      member... to the slower bound: [max of the two fronts' fastest latencies, min of their slowest latencies]),
      reported as predictor minus MACs in accuracy points; pooled = mean over seeds, 95% interval from the same round
      resamples; the rule's sign logic is applied to it for reference.
Writes rule_robustness_<target>.json for rule_null.py.
usage: python rule_robustness.py <target> [--acc CSV] [--lat CSV] [--tag NAME]   (pc_cuda | pc_cpu | phone_gpu | phone_cpu)
  --acc  endpoint accuracies in the layout of results/stage2/endpoint_accuracy.csv (default: that file)
  --lat  per-round latencies in the layout of results/stage2/latency/<pc target>/summary.csv (default: the validation session)
  --tag  suffix of the JSON output (rule_robustness_<target>_<tag>.json)
"""
import itertools, json, os, sys
import numpy as np, pandas as pd

ROOT = os.environ.get("LATFACENAS_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
R = os.path.join(ROOT, "results")
T = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "pc_cuda"
def opt(name):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else None
ACC, LAT, TAG = opt("--acc"), opt("--lat"), opt("--tag")
SEEDS = (1337, 2027, 3141)
PRIMARY = ["lfw_heldout", "cfp_fp", "agedb_30", "xqlfw", "calfw", "cplfw"]
B = 5000
NG = 201                                           # budget grid points in the common window

pool = json.load(open(os.path.join(R, "stage2", "latency", "pools", f"{T}.json"), encoding="utf-8"))["pareto"]
src = {e["arch_id"]: set(e["sources"]) for e in pool}
lat_dir = os.path.join(R, "stage2", "latency", T)
if LAT:
    S = pd.read_csv(LAT, encoding="utf-8-sig"); cols = [c for c in S.columns if c.startswith("exec_r") and c.endswith("_ms")]
    S = S[S["arch_id"].isin(src)]
elif T.startswith("pc_"):
    S = pd.read_csv(os.path.join(lat_dir, "summary.csv"), encoding="utf-8-sig"); cols = [f"exec_r{i}_ms" for i in range(1, 16)]
else:
    S = pd.read_csv(os.path.join(lat_dir, "final.csv"), encoding="utf-8-sig"); cols = [f"r{i}_ms" for i in range(1, 16)]
S = S.set_index("arch_id"); X = S[cols].astype(float); ids = list(X.index); NR = len(cols)
assert set(ids) == set(src)
E = pd.read_csv(ACC or os.path.join(R, "stage2", "endpoint_accuracy.csv")).set_index("arch_id").loc[ids]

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

def attain(L, A, grid):
    """best accuracy reachable with latency <= x, for every x in grid (NaN where nothing is reachable)"""
    o = np.argsort(L); Ls = L[o]; Am = np.maximum.accumulate(A[o])
    j = np.searchsorted(Ls, grid, side="right") - 1
    out = np.full(len(grid), np.nan); ok = j >= 0; out[ok] = Am[j[ok]]
    return out

rng = np.random.default_rng(2025)
RS = rng.integers(0, NR, size=(B, NR))
Xv = X.values; med = np.median(Xv, 1)
BM = np.stack([np.median(Xv[:, r], 1) for r in RS])
M = {(k, s): members(k, s) for k in ("macs", "model") for s in SEEDS}

def sign_of(pt, lo, hi):
    return "+" if all(x > 0 for x in pt) and lo > 0 else ("-" if all(x < 0 for x in pt) and hi < 0 else "0")

def verdict(signs):
    npos = sum(v == "+" for v in signs); nneg = sum(v == "-" for v in signs)
    return ("P" if npos >= 2 else ("M" if nneg >= 2 else "none")), npos, nneg

# HV of each front, point estimate and per resample
H = {}
for e in PRIMARY:
    A = E[e].values.astype(float); ref = (1.1 * med.max(), A.min() - 0.1)
    for s in SEEDS:
        for k in ("model", "macs"):
            m = M[(k, s)]
            H[(e, s, k)] = (hv(med[m], A[m], ref), np.array([hv(BM[j, m], A[m], ref) for j in range(B)]))

def pct(e, s, swap):
    a, b = ("macs", "model") if swap else ("model", "macs")
    (pa, ba), (pb, bb) = H[(e, s, a)], H[(e, s, b)]
    return (pa - pb) / pb * 100, (ba - bb) / bb * 100

def rule(seeds, swaps):
    signs, rows = [], {}
    for e in PRIMARY:
        pts, bss = zip(*[pct(e, s, sw) for s, sw in zip(seeds, swaps)])
        pooled = np.mean(bss, 0); lo, hi = np.percentile(pooled, [2.5, 97.5])
        sg = sign_of(pts, lo, hi); signs.append(sg); rows[e] = (pts, np.mean(pts), lo, hi, sg, np.std(pooled))
    return verdict(signs), rows

out = {"target": T}
print(f"target {T}: {len(ids)} architectures; HV reference and resamples as in measured_fronts.py (B = {B})"
      + (f"; accuracies {os.path.basename(ACC)}" if ACC else "") + (f"; latencies {os.path.basename(LAT)}" if LAT else ""))
(v, npos, nneg), rows = rule(SEEDS, (False,) * 3)
print(f"\n(a) full rule, seeds 1337/2027/3141: '+' on {npos}, '-' on {nneg} -> {v}")
for e in PRIMARY:
    pts, mu, lo, hi, sg, sd = rows[e]
    print(f"    {e:12s} " + " ".join(f"{p:+6.1f}" for p in pts) + f" | pooled {mu:+6.1f} [{lo:+6.1f},{hi:+6.1f}] {sg}")
out["full"] = {"verdict": v, "npos": npos, "nneg": nneg,
               "seed_pct": {e: list(rows[e][0]) for e in PRIMARY}, "pooled_sd_noise": {e: float(rows[e][5]) for e in PRIMARY}}

(v2, p2, n2), rows2 = rule(SEEDS[1:], (False, False))
print(f"\n(b) second-stage seeds only (2027, 3141): '+' on {p2}, '-' on {n2} -> {v2}")
for e in PRIMARY:
    pts, mu, lo, hi, sg, sd = rows2[e]
    print(f"    {e:12s} " + " ".join(f"{p:+6.1f}" for p in pts) + f" | pooled {mu:+6.1f} [{lo:+6.1f},{hi:+6.1f}] {sg}")
out["seeds_2027_3141"] = {"verdict": v2, "npos": p2, "nneg": n2}

print("\n(c) seed-label randomization: the rule on all 8 within-seed label-swap patterns (1 = labels swapped)")
pat = []
for sw in itertools.product((False, True), repeat=3):
    (vv, pp, nn), _ = rule(SEEDS, sw)
    pat.append(("".join("1" if x else "0" for x in sw), vv, pp, nn))
    print(f"    swap {pat[-1][0]}: '+' on {pp}, '-' on {nn} -> {vv}")
nonnull = sum(p[1] != "none" for p in pat)
same_or_more = sum(1 for p in pat if (v == "P" and p[2] >= npos) or (v == "M" and p[3] >= nneg)) if v != "none" else None
print(f"    patterns with any verdict: {nonnull}/8" +
      (f"; patterns at least as extreme in the observed direction: {same_or_more}/8 (one-sided), "
       f"{2 * same_or_more}/8 counting both directions" if v != "none" else ""))
out["randomization"] = {"patterns": pat, "nonnull": nonnull, "as_extreme_one_sided": same_or_more}

print("\n(d) matched-budget accuracy: mean over the common latency window of the best accuracy reachable within each "
      "budget, predictor minus MACs (points); [95% CI over round resamples]")
mb_signs, out["matched_budget"] = [], {}
for e in PRIMARY:
    A = E[e].values.astype(float); pts, bss, wins = [], [], []
    for s in SEEDS:
        a, b = M[("model", s)], M[("macs", s)]
        lo_w = max(med[a].min(), med[b].min()); hi_w = min(med[a].max(), med[b].max())
        wins.append((lo_w, hi_w, (hi_w - lo_w) / (max(med[a].max(), med[b].max()) - min(med[a].min(), med[b].min()))))
        g = np.linspace(lo_w, hi_w, NG)
        pts.append(float(np.nanmean(attain(med[a], A[a], g) - attain(med[b], A[b], g))))
        bss.append(np.array([np.nanmean(attain(BM[j, a], A[a], g) - attain(BM[j, b], A[b], g)) for j in range(B)]))
    pooled = np.mean(bss, 0); lo, hi = np.nanpercentile(pooled, [2.5, 97.5]); sg = sign_of(pts, lo, hi); mb_signs.append(sg)
    print(f"    {e:12s} " + "  ".join(f"s{s}: {p:+.2f}" for s, p in zip(SEEDS, pts)) +
          f" | pooled {np.mean(pts):+.2f} [{lo:+.2f},{hi:+.2f}] {sg} | window share of the joint range " +
          " ".join(f"{w[2]:.2f}" for w in wins))
    out["matched_budget"][e] = {"seed_points": pts, "pooled": float(np.mean(pts)), "ci": [float(lo), float(hi)], "sign": sg,
                                "window_ms": [[float(w[0]), float(w[1])] for w in wins], "window_share": [float(w[2]) for w in wins]}
vm, pm, nm = verdict(mb_signs)
print(f"    rule logic on matched-budget accuracy: '+' on {pm}, '-' on {nm} -> {vm}")
out["matched_budget_verdict"] = {"verdict": vm, "npos": pm, "nneg": nm}
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"rule_robustness_{T}{'_' + TAG if TAG else ''}.json"), "w"), indent=1)
