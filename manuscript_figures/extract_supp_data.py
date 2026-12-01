"""Build supp_data.json (input of supp_figs.py and of Supplementary Tables S8, S12, S13). Run from the repository root."""
import json, csv, re, statistics as st, itertools, math, os
ROOT = os.environ.get("LATFACENAS_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
J = lambda *p: os.path.join(ROOT, *p)
out = {"hv": {}, "cov": {}, "reg": {}}
num = r"([+-]?\d+\.\d) \[\s*([+-]?\d+\.\d),\s*([+-]?\d+\.\d)\]"
for t in ("pc_cuda", "pc_cpu", "phone_cpu", "phone_gpu"):
    lines = open(J("analyses", f"out_measured_{t}.txt"), encoding="utf-8").read().split("######################")[0].splitlines()
    hv, cov, reg = {}, {}, {}
    for i, l in enumerate(lines):
        m = re.match(r"\s+(\w+)\s+s1337:\s*" + num + r"\s+s2027:\s*" + num + r"\s+s3141:\s*" + num + r"\s+\|\s+pooled\s+" + num + r" -> (\S)", l)
        if m:
            g = [float(x) for x in m.groups()[1:13]]
            hv[m.group(1)] = dict(seeds=[g[0:3], g[3:6], g[6:9]], pooled=g[9:12], sign=m.group(14))
            cov[m.group(1)] = [[float(a), float(b)] for _, a, b in re.findall(r"s(\d+): ([\d.]+)/([\d.]+)", lines[i + 1])]
        m2 = re.match(r"\s+(\w+)\s+MACs\s+([\d.]+)% \((\d+)/60\)\s+\|\s+model\s+([\d.]+)% \((\d+)/60\)", l)
        if m2: reg[m2.group(1)] = [float(m2.group(2)), int(m2.group(3)), float(m2.group(4)), int(m2.group(5))]
    out["hv"][t], out["cov"][t], out["reg"][t] = hv, cov, reg
def met(path):
    P = json.load(open(path, encoding="utf-8-sig"))["pareto"]
    ks = [k for e in P for s in e["arch"]["k"] for k in s]; ts = [x for e in P for s in e["arch"]["t"] for x in s]
    return dict(n=len(P), bpm=round(st.mean(e["n_blocks"] / e["macs_m"] * 100 for e in P), 2), k7=round(100 * sum(k == 7 for k in ks) / len(ks), 1),
                t=round(st.mean(ts), 2), macs=[round(min(e["macs_m"] for e in P)), round(max(e["macs_m"] for e in P))])
fs = {f"model_{t}": {"s1337": met(J("results/stage03", f"{t}.json")), "s2027": met(J("results/stage2/search", f"model_{t}_s2027.json")),
                     "s3141": met(J("results/stage2/search", f"model_{t}_s3141.json"))} for t in ("phone_gpu", "phone_cpu", "pc_cpu", "pc_cuda")}
fs["macs"] = {s: met(J("results/stage2/search", f"macs_{s}.json")) for s in ("s1337", "s2027", "s3141")}
out["fronts"] = fs
cur = {}
for n in ("pc_cuda_fastest", "pc_cuda_median_latency", "pc_cuda_most_accurate", "phone_cpu_fastest", "phone_cpu_median_latency", "phone_cpu_most_accurate"):
    rows = list(csv.DictReader(open(J("results/stage2/standalone", n, "train_log.csv"))))
    cur[n] = dict(loss=[[int(r["global_step"]), float(r["loss_ema"])] for r in rows[::5]], lfw=[[int(r["global_step"]), float(r["lfw_monitor"])] for r in rows if r["lfw_monitor"]])
out["curves"] = cur
cache = json.load(open(J("results/stage2/search_accuracy_cache.json")))["entries"]
acc = [r for r in csv.DictReader(open(J("results/stage2/endpoint_accuracy.csv"), encoding="utf-8-sig")) if r["arch_id"] in cache]
E = ["lfw_full", "lfw_heldout", "cfp_fp", "agedb_30", "xqlfw", "calfw", "cplfw"]
X = {"search": [cache[r["arch_id"]]["acc_search_pct"] for r in acc]}; X.update({e: [float(r[e]) for r in acc] for e in E})
def taub(x, y):
    c = d = tx = ty = 0
    for i, j in itertools.combinations(range(len(x)), 2):
        a, b = x[i] - x[j], y[i] - y[j]
        if a == 0 and b == 0: continue
        if a == 0: tx += 1; continue
        if b == 0: ty += 1; continue
        c, d = (c + 1, d) if a * b > 0 else (c, d + 1)
    return (c - d) / math.sqrt((c + d + tx) * (c + d + ty))
K = ["search"] + E
out["tau"] = {"keys": K, "n": len(acc), "M": [[round(taub(X[a], X[b]), 6) for b in K] for a in K]}
json.dump(out, open(J("manuscript_figures/supp_data.json"), "w"))
print("written manuscript_figures/supp_data.json")
