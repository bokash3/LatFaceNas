"""
Phase 3b: build the per-target latency-validation pools (stage2/PROTOCOL.md section 3).

Pool for target t = union (deduplicated by architecture id) of
  - the three MACs-search fronts (seeds 1337, 2027, 3141): MACs finalists are timed on all four targets;
  - the three latency-model fronts for t (seed 1337 = results/stage03/<t>.json, re-measured in the same
    session so that every front compared on t shares one measurement session; seeds 2027, 3141).
Every entry keeps the list of fronts it belongs to ('sources'), so the analysis can rebuild each
measured front from the session.

Output: results/stage2/latency/pools/<t>.json   ({"pareto": [...]}, readable by the Stage-11 tools)
Plain Python (json only); no torch needed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ["pc_cuda", "pc_cpu", "phone_gpu", "phone_cpu"]
SEEDS = [1337, 2027, 3141]


def load(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8-sig"))["pareto"]


def main() -> int:
    out_dir = ROOT / "results" / "stage2" / "latency" / "pools"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for t in TARGETS:
        fronts = {}
        for s in SEEDS:
            fronts[f"macs_s{s}"] = ROOT / "results" / "stage2" / "search" / f"macs_s{s}.json"
            fronts[f"model_{t}_s{s}"] = (ROOT / "results" / "stage03" / f"{t}.json" if s == 1337
                                         else ROOT / "results" / "stage2" / "search" / f"model_{t}_s{s}.json")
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
        items = sorted(pool.values(), key=lambda x: x["macs_m"])
        for i, e in enumerate(items):
            e["name"] = f"rev_{t}_{i:03d}"
        doc = {"stage": "stage2-latency-pool", "protocol": "stage2/PROTOCOL.md v1 section 3",
               "target": t, "fronts": {k: str(v.relative_to(ROOT)) for k, v in fronts.items()},
               "pareto": items}
        (out_dir / f"{t}.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
        per_front = {k: sum(k in e["sources"] for e in items) for k in fronts}
        summary[t] = (len(items), per_front)
        print(f"[{t}] {len(items)} unique architectures | " +
              " ".join(f"{k}={v}" for k, v in per_front.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
