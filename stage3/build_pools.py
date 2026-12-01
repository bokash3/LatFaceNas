"""
Third stage: per-target latency-validation pools (stage3/PROTOCOL.md section 3).

Pool for target t = union (deduplicated by architecture id) of
  - the four new MACs-search fronts (seeds 4099, 5101, 6151, 7177; MACs finalists are timed on all four targets);
  - the four new predictor-search fronts for t;
  including architectures that were also second-stage finalists (all fronts of a new seed share one session);
  plus 10 bridge architectures from the second-stage pool of t: that pool sorted by its second-stage median latency,
  members at ranks round(q x (n - 1)) for q = 0.05, 0.15, ..., 0.95; a member already in the new pool is replaced by
  the next rank upwards. Bridge entries carry the source "bridge" and enter no front.
Every entry keeps the list of fronts it belongs to ("sources").

Output: results/stage3/latency/pools/<t>.json ({"pareto": [...]}, readable by the validation tools)
Plain Python (json, csv); no torch needed. Works in the working folder (second stage in revision/, results/revision/)
and in the public repository (stage2/, results/stage2/).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
S2 = "stage2" if (ROOT / "results" / "stage2" / "latency").is_dir() else "revision"
TARGETS = ["pc_cuda", "pc_cpu", "phone_gpu", "phone_cpu"]
SEEDS = [4099, 5101, 6151, 7177]
LAT = {"pc_cuda": ("summary.csv", "exec_median_ms"), "pc_cpu": ("summary.csv", "exec_median_ms"),
       "phone_gpu": ("final.csv", "median_ms"), "phone_cpu": ("final.csv", "median_ms")}


def load(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8-sig"))["pareto"]


def bridge(t: str, exclude: set[str]) -> list[dict]:
    prev = {e["arch_id"]: e for e in load(ROOT / "results" / S2 / "latency" / "pools" / f"{t}.json")}
    fn, col = LAT[t]
    with open(ROOT / "results" / S2 / "latency" / t / fn, encoding="utf-8-sig") as fh:
        med = {r["arch_id"]: float(r[col]) for r in csv.DictReader(fh)}
    order = sorted(prev, key=lambda a: med[a])
    n, chosen = len(order), []
    for q in [0.05 + 0.1 * i for i in range(10)]:
        r = round(q * (n - 1))
        while order[r] in exclude or order[r] in chosen:
            r += 1
        chosen.append(order[r])
    out = []
    for aid in chosen:
        e = prev[aid]
        out.append({"arch_id": aid, "arch": e["arch"], "macs_m": float(e["macs_m"]), "n_blocks": int(e["n_blocks"]),
                    "sources": ["bridge"], "stage2_median_ms": med[aid]})
    return out


def main() -> int:
    out_dir = ROOT / "results" / "stage3" / "latency" / "pools"
    out_dir.mkdir(parents=True, exist_ok=True)
    for t in TARGETS:
        fronts = {}
        for s in SEEDS:
            fronts[f"macs_s{s}"] = ROOT / "results" / "stage3" / "search" / f"macs_s{s}.json"
            fronts[f"model_{t}_s{s}"] = ROOT / "results" / "stage3" / "search" / f"model_{t}_s{s}.json"
        pool: dict[str, dict] = {}
        for name, path in fronts.items():
            if not path.is_file():
                raise SystemExit(f"missing front: {path}")
            for e in load(path):
                aid = e["arch_id"]
                if aid not in pool:
                    pool[aid] = {"arch_id": aid, "arch": e["arch"], "macs_m": float(e["macs_m"]),
                                 "n_blocks": int(e["n_blocks"]), "sources": []}
                pool[aid]["sources"].append(name)
        br = bridge(t, set(pool))
        items = sorted(pool.values(), key=lambda x: x["macs_m"]) + br
        for i, e in enumerate(items):
            e["name"] = f"s3_{t}_{i:03d}"
        doc = {"stage": "stage3-latency-pool", "protocol": "stage3/PROTOCOL.md section 3", "target": t,
               "fronts": {k: str(v.relative_to(ROOT)).replace("\\", "/") for k, v in fronts.items()},
               "bridge_from": f"results/{S2}/latency/pools/{t}.json", "pareto": items}
        (out_dir / f"{t}.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
        per_front = {k: sum(k in e["sources"] for e in items) for k in fronts}
        print(f"[{t}] {len(items) - len(br)} finalists + {len(br)} bridge = {len(items)} | " +
              " ".join(f"{k}={v}" for k, v in per_front.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
