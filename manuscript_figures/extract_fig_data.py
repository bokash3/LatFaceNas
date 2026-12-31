"""Build fig_data.json (input of figs.py, Supplementary Figure S3) from the repository results. Run from the repository root."""
import json, csv, statistics as st, os
ROOT = os.environ.get("LATFACENAS_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = ["lfw_heldout", "cfp_fp", "agedb_30", "xqlfw", "calfw", "cplfw"]
acc = {r["arch_id"]: r for r in csv.DictReader(open(os.path.join(ROOT, "results/stage2/endpoint_accuracy.csv"), encoding="utf-8-sig"))}
cfg = {"pc_cuda": ("summary.csv", "exec_median_ms"), "pc_cpu": ("summary.csv", "exec_median_ms"), "phone_cpu": ("final.csv", "median_ms"), "phone_gpu": ("final.csv", "median_ms")}
out = {}
for t, (fn, col) in cfg.items():
    meas = {r["arch_id"]: float(r[col]) for r in csv.DictReader(open(os.path.join(ROOT, f"results/stage2/latency/{t}/{fn}"), encoding="utf-8-sig"))}
    pool = json.load(open(os.path.join(ROOT, f"results/stage2/latency/pools/{t}.json"), encoding="utf-8-sig"))
    runs = {s: [e["arch_id"][:12] for e in json.load(open(os.path.join(ROOT, p), encoding="utf-8-sig"))["pareto"]] for s, p in pool["fronts"].items()}
    out[t] = {"archs": {a[:12]: {"lat": meas[a], "m6": round(st.mean(float(acc[a][e]) for e in P), 4), "macs": float(acc[a]["macs_m"])} for a in meas}, "runs": runs}
json.dump(out, open(os.path.join(ROOT, "manuscript_figures/fig_data.json"), "w"))
print("written manuscript_figures/fig_data.json")
