"""
Post hoc (not pre-specified): convergence of the matched searches, from the search ledgers only.

For each run (MACs-guided s1337/s2027/s3141; predictor-guided per target and seed; seed 1337 predictor runs = stage03)
and each generation g = 0..20: take every architecture evaluated up to g, keep the Pareto set in the run's OWN
objective space (MACs or predicted latency, search accuracy), and score that set in the target's predicted-latency x
search-accuracy plane with a reference fixed per target (1.1 x max predicted latency, min search accuracy - 0.1 over
all runs of that target). Reports HV(g)/HV(20) and the predictor-vs-MACs difference per generation.
No measurement and no endpoint accuracy is used.
"""
import json, os
import numpy as np

ROOT = os.environ.get("LATFACENAS_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
R = os.path.join(ROOT, "results")
SEEDS = (1337, 2027, 3141)
TG = {"pc_cuda": "PC-torch-cuda", "pc_cpu": "PC-torch-cpu", "phone_gpu": "Phone-GPU", "phone_cpu": "Phone-CPU"}
G = 21

def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8-sig") if l.strip()]

def nd(L, A):
    o = np.lexsort((-A, L)); best = -np.inf; keep = []
    for k in o:
        if A[k] > best + 1e-12: keep.append(k); best = A[k]
    return np.array(keep, dtype=int)

def hv(L, A, ref):
    k = nd(L, A); L, A = L[k], A[k]
    m = (L < ref[0]) & (A > ref[1]); L, A = L[m], A[m]
    if len(L) == 0: return 0.0
    return float(np.sum((np.append(L[1:], ref[0]) - L) * (A - ref[1])))

# predicted latency for any arch on any target: from MACs ledgers (they carry all four targets)
P = {t: {} for t in TG}
for s in SEEDS:
    for r in load(os.path.join(R, "stage2", "search", f"macs_s{s}_ledger.jsonl")):
        for t, k in TG.items(): P[t][r["arch_id"]] = r["predicted_latency_ms_by_target"][k]

def run(kind, t, s):
    if kind == "macs": f = os.path.join(R, "stage2", "search", f"macs_s{s}_ledger.jsonl")
    elif s == 1337: f = os.path.join(R, "stage03", f"{t}_ledger.jsonl")
    else: f = os.path.join(R, "stage2", "search", f"model_{t}_s{s}_ledger.jsonl")
    rows = load(f)
    gen = np.array([r["generation"] for r in rows]); acc = np.array([r["acc_search_pct"] for r in rows], float)
    if kind == "macs": obj = np.array([r["macs_m"] for r in rows], float)
    else: obj = np.array([r.get("objective_value", r.get("predicted_latency_ms")) for r in rows], float)
    lat = np.array([r["predicted_latency_ms_by_target"][TG[t]] if "predicted_latency_ms_by_target" in r else r["predicted_latency_ms"] for r in rows], float)
    return gen, obj, acc, lat

print("Post hoc convergence check (search ledgers only; predicted latency x search accuracy)\n")
summary = {}
for t in TG:
    runs = {(k, s): run(k, t, s) for k in ("macs", "model") for s in SEEDS}
    allL = np.concatenate([v[3] for v in runs.values()]); allA = np.concatenate([v[2] for v in runs.values()])
    ref = (1.1 * allL.max(), allA.min() - 0.1)
    curves = {}
    for key, (gen, obj, acc, lat) in runs.items():
        c = []
        for g in range(G):
            m = gen <= g; k = nd(obj[m], acc[m])
            c.append(hv(lat[m][k], acc[m][k], ref))
        curves[key] = np.array(c)
    print(f"== {t}  (reference {ref[0]:.2f} ms, {ref[1]:.2f}%)")
    print("   HV(g)/HV(20):            g=5    g=10   g=15   g=19 | last gen that changed the front")
    for key, c in curves.items():
        last = int(np.max(np.where(np.diff(c) > 1e-12)[0]) + 1) if np.any(np.diff(c) > 1e-12) else 0
        print(f"   {key[0]:5s} s{key[1]}:  " + "  ".join(f"{c[g]/c[-1]:.3f}" for g in (5, 10, 15, 19)) + f" | {last}")
    print("   predictor vs MACs, (HV_model - HV_MACs)/HV_MACs in %:   g=10    g=15    g=20")
    for s in SEEDS:
        d = [(curves[('model', s)][g] - curves[('macs', s)][g]) / curves[('macs', s)][g] * 100 for g in (10, 15, 20)]
        print(f"   s{s}: " + "  ".join(f"{x:+7.1f}" for x in d))
    summary[t] = {f"{k}_s{s}": [round(x, 4) for x in (c / c[-1]).tolist()] for (k, s), c in curves.items()}
    print()
json.dump(summary, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "hv_convergence_curves.json"), "w"), indent=1)
