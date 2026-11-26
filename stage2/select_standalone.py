"""
Pre-specified selection of the stand-alone retraining set (stage2/PROTOCOL.md sections 6 and 9).

From the seed-1337 latency-model fronts as measured in the original Stage-11 sessions (results/stage05):
  PC-CUDA (summary.csv, exec_median_ms) and Phone-CPU (final.csv, median_ms):
    fastest, median-latency (index n//2 of the latency-sorted front), most accurate
    (most accurate = highest mean over the six primary endpoints in results/stage2/endpoint_accuracy.csv).
  If an architecture was already selected, the next one in the same ordering is taken.
Plus MobileFaceNet: the stand-alone teacher's last epoch (no retraining; no LFW-based checkpoint choice).

Output: results/stage2/standalone/selection.json
"""
from __future__ import annotations

import csv
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
PRIMARY = ["lfw_heldout", "cfp_fp", "agedb_30", "xqlfw", "calfw", "cplfw"]


def rows(p: Path):
    return list(csv.DictReader(p.open(encoding="utf-8-sig")))


def main() -> int:
    acc = {r["arch_id"]: r for r in rows(R / "stage2" / "endpoint_accuracy.csv")}
    mean6 = lambda a: st.mean(float(acc[a][e]) for e in PRIMARY)
    sel, taken = [], set()
    for target, fname, col in (("pc_cuda", "summary.csv", "exec_median_ms"), ("phone_cpu", "final.csv", "median_ms")):
        front = {e["arch_id"]: e for e in json.loads((R / "stage03" / f"{target}.json").read_text(encoding="utf-8-sig"))["pareto"]}
        lat = {r["arch_id"]: float(r[col]) for r in rows(R / "stage05" / target / fname)}
        assert set(lat) == set(front), f"{target}: stage05 and stage03 fronts differ"
        by_lat = sorted(lat, key=lambda a: lat[a])
        orders = {
            "fastest": by_lat,
            "median_latency": by_lat[len(by_lat) // 2:] + by_lat[:len(by_lat) // 2][::-1],
            "most_accurate": sorted(lat, key=mean6, reverse=True),
        }
        for role, order in orders.items():
            aid = next(a for a in order if a not in taken)
            taken.add(aid)
            sel.append({"name": f"{target}_{role}", "target": target, "role": role, "arch_id": aid,
                        "arch": front[aid]["arch"], "macs_m": front[aid]["macs_m"], "n_blocks": front[aid]["n_blocks"],
                        "stage05_median_ms": lat[aid], "inherited_mean6": round(mean6(aid), 4)})
    doc = {"protocol": "stage2/PROTOCOL.md sections 6 and 9",
           "mobilefacenet_teacher": {"name": "mobilefacenet_teacher", "checkpoint": r"D:\hardware_aware_FR\checkpoints\epoch_23.pt",
                                     "note": "stand-alone teacher, last epoch of the 24-epoch recipe; best.pt is NOT used (selected on LFW)"},
           "selection": sel}
    out = R / "stage2" / "standalone" / "selection.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    for s in sel:
        print(f"{s['name']:24s} {s['arch_id'][:12]}  {s['macs_m']:6.1f} M  {s['n_blocks']:2d} blocks  "
              f"{s['stage05_median_ms']:6.2f} ms  mean6 {s['inherited_mean6']:.2f}")
    print(f"[saved] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
