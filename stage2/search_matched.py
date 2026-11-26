"""
Second-stage search: matched MACs-objective vs latency-model-objective evolutionary search.

Reuses the canonical Stage-09 implementation (search/run_search.py) unchanged; only the cost
objective is swapped. With the same --seed, both objectives start from the same random population.

Outputs (never touches results/stage03):
  results/stage2/search/<run>.json          predicted front + provenance
  results/stage2/search/<run>_ledger.jsonl  every evaluated candidate
  results/stage2/search_accuracy_cache.json shared accuracy cache (seeded from stage03 cache)

<run> = macs_s<seed> | model_<target>_s<seed>
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "search"))

import torch  # noqa: E402
import run_search as rs  # noqa: E402

PROTOCOL = "stage2/PROTOCOL.md v1"


class MacsCost:
    """Cost object with the predictor interface used by rs.evolutionary_search."""

    def __init__(self, cfg):
        self.cfg = cfg

    def predict(self, arch, target):  # target ignored: MACs is target-agnostic
        return float(rs.subnet_macs(arch, cfg=self.cfg))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--objective", required=True, choices=["macs", "model"])
    ap.add_argument("--target", choices=list(rs.TARGET_MAP), default=None)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--supernet", required=True)
    ap.add_argument("--predictors", required=True)
    ap.add_argument("--ms1mv2", required=True)
    ap.add_argument("--lfw-bin", required=True)
    ap.add_argument("--population", type=int, default=50)
    ap.add_argument("--generations", type=int, default=20)
    ap.add_argument("--mutation", type=float, default=0.30)
    ap.add_argument("--crossover", type=float, default=0.50)
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "stage2" / "search"))
    args = ap.parse_args()

    if args.objective == "model" and not args.target:
        raise SystemExit("--target is required for --objective model")
    run_name = f"macs_s{args.seed}" if args.objective == "macs" else f"model_{args.target}_s{args.seed}"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{run_name}.json"
    ledger_path = out_dir / f"{run_name}_ledger.jsonl"

    # shared accuracy cache: seed from the canonical stage03 cache once, then grow separately
    cache_path = out_dir.parent / "search_accuracy_cache.json"
    if not cache_path.exists():
        src = ROOT / "results" / "stage03" / "search_accuracy_cache.json"
        if src.exists():
            shutil.copy2(src, cache_path)

    cfg = rs.SpaceConfig()
    predictor = rs.TrainedLatencyPredictor.from_json(args.predictors)
    if args.objective == "macs":
        cost, target_name = MacsCost(cfg), "MACs"
    else:
        cost, target_name = predictor, rs.TARGET_MAP[args.target]

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = rs.SuperNet(cfg).to(dev)
    ck = torch.load(args.supernet, map_location=dev)
    net.load_state_dict(ck["net"])
    net.eval()

    recal_loader, _ = rs.build_train_loader(
        rs.DataConfig(root_dir=args.ms1mv2, bin_dir=str(Path(args.lfw_bin).resolve().parent), batch_size=128)
    )
    accuracy_fn = rs.make_search_accuracy_fn(
        net, lfw_bin=args.lfw_bin, recal_loader=recal_loader, device=dev,
        n_pairs=2000, recal_batches=200, recalibration_seed=2025,
    )

    ck_sha, pred_sha, lfw_sha = rs.file_sha256(args.supernet), rs.file_sha256(args.predictors), rs.file_sha256(args.lfw_bin)
    context = {
        "search_accuracy_protocol": "LFW-subset-supernet-BN-recal",
        "checkpoint_sha256": ck_sha,
        "lfw_sha256": lfw_sha,
        "n_pairs": 2000,
        "bn_recal_batches": 200,
        "recalibration_seed": 2025,
        "recal_batch_size": 128,
        "evaluation_device": str(dev),
        "search_version": rs.SEARCH_VERSION,
    }
    cache_doc = rs.load_accuracy_cache(cache_path, context)
    rs.atomic_write_json(cache_path, cache_doc)
    acc_cache = {aid: float(v["acc_search_pct"]) for aid, v in cache_doc.get("entries", {}).items()}

    def on_new_accuracy(aid, arch, acc):
        cache_doc["entries"][aid] = {"acc_search_pct": round(float(acc), rs.ACCURACY_DECIMALS), "arch": arch}
        rs.atomic_write_json(cache_path, cache_doc)

    scfg = rs.SearchConfig(pop_size=args.population, generations=args.generations,
                           mutation_prob=args.mutation, crossover_prob=args.crossover, seed=args.seed)
    print(f"[i] run {run_name} | objective={args.objective} | target={target_name} | device={dev}")
    pareto, evaluated, stats = rs.evolutionary_search(
        net=net, cfg=cfg, predictor=cost, target=target_name, accuracy_fn=accuracy_fn,
        config=scfg, accuracy_cache=acc_cache, on_new_accuracy=on_new_accuracy,
    )

    def enrich(item):
        d = dict(item)
        d["objective_value"] = d.pop("predicted_latency_ms")  # ms for model runs, M MACs for MACs runs
        d["predicted_latency_ms_by_target"] = {
            name: float(predictor.predict(d["arch"], name)) for name in rs.TARGET_MAP.values()
        }
        return d

    output = {
        "stage": "stage2-matched-search",
        "protocol": PROTOCOL,
        "status": "PREDICTED_FRONT_ONLY",
        "run": run_name,
        "objective_kind": args.objective,
        "device": target_name,
        "objective": {
            "maximize": "search-time LFW accuracy (%), first 2,000 pairs",
            "minimize": "analytic MACs (M)" if args.objective == "macs" else "Stage-07 predicted latency (ms)",
        },
        "provenance": {
            "supernet_sha256": ck_sha, "predictor_sha256": pred_sha, "lfw_sha256": lfw_sha,
            "supernet_epoch_field": ck.get("epoch"), "search_version": rs.SEARCH_VERSION,
        },
        "search_config": asdict(scfg),
        "stats": asdict(stats),
        "pareto": [enrich(p) for p in pareto],
    }
    rs.atomic_write_json(out_path, output)
    with ledger_path.open("w", encoding="utf-8") as f:
        for row in evaluated:
            f.write(json.dumps(enrich(row), separators=(",", ":")) + "\n")
    print(f"[done] {run_name}: front={len(pareto)} | evaluations={stats.accuracy_evaluations} "
          f"| cache hits={stats.accuracy_cache_hits} | saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
