"""Pre-specified reading (iii) of the second-GPU addendum (stage2/PROTOCOL.md section 12): agreement of median latency rankings per execution path between
the second session on the RTX 3080 Ti Laptop (rounds_full.csv) and the RTX 4060 Laptop session (rounds_rtx4060.csv);
Kendall tau-b over the 99 architectures and per pool, median ratio 4060/3080 Ti. Burn-in round 0 excluded."""
import csv, os
from collections import defaultdict
import numpy as np
ROOT = os.environ.get("LATFACENAS_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
def taub(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    dx = np.sign(x[:, None] - x[None, :]); dy = np.sign(y[:, None] - y[None, :]); iu = np.triu_indices(len(x), 1)
    dx, dy = dx[iu], dy[iu]; return float(np.sum(dx * dy) / np.sqrt(np.sum(dx != 0) * np.sum(dy != 0)))
def load(p):
    d = defaultdict(lambda: defaultdict(list)); pool = {}
    for r in csv.DictReader(open(p, encoding="utf-8")):
        if r["pool"] == "anchor" or int(r["round"]) < 1: continue
        d[r["mode"]][r["arch_id"]].append(float(r["latency_ms"])); pool[r["arch_id"]] = r["pool"]
    return d, pool
A, pool = load(os.path.join(ROOT, "results/stage2/compiled_pc_cuda/rounds_full.csv"))
Bm, _ = load(os.path.join(ROOT, "results/stage2/compiled_pc_cuda_rtx4060/rounds_rtx4060.csv"))
print("RTX 3080 Ti Laptop (second session) vs RTX 4060 Laptop: Kendall tau-b of median latencies; median ratio 4060/3080 Ti")
for m in ["supernet_eager", "standalone_eager", "cudagraph", "ort_cuda", "ort_trt"]:
    out = []
    for name, sel in (("all 99", lambda a: True), ("profiling 42", lambda a: "frozen42" in pool[a]), ("finalists 58", lambda a: "validation" in pool[a])):
        ids = sorted(a for a in A[m] if a in Bm[m] and sel(a))
        x = np.array([np.median(A[m][a]) for a in ids]); y = np.array([np.median(Bm[m][a]) for a in ids])
        out.append(f"{name}: tau {taub(x, y):.3f}" + (f", ratio {np.median(y / x):.2f}" if name == "all 99" else ""))
    print(f"  {m:17s} " + " | ".join(out))
