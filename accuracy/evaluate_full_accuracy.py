"""
LAT-FaceNAS Stage 10 / Stage-04 full accuracy evaluation.

This evaluator consumes the four completed Stage-09 predicted Pareto fronts,
deduplicates architectures across devices, performs one honest BatchNorm
recalibration per unique architecture, and evaluates the full LFW, CFP-FP,
and AgeDB-30 verification sets.

Protocol:
  - adopted trained supernet checkpoint (read-only)
  - BN recalibration: 200 batches, deterministic seed 2025
  - recalibration batch size: 128
  - verification evaluation batch size: 256
  - full benchmark bins (no search-time pair truncation)
  - CUDA evaluation when available

The output CSV contains one row per unique architecture and preserves
which device front selected it plus each available search-time predicted latency.

A context-validated sidecar cache is written after every completed architecture.
If the process is interrupted, rerunning the same command resumes safely from
that cache. If any accuracy-defining input changes, the evaluator refuses to
reuse the old cache.
"""

from __future__ import annotations

import argparse
import copy
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Mapping

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from latfacenas.search_space import SuperNet, SpaceConfig
    from latfacenas.macs import subnet_macs
except ModuleNotFoundError:
    from search_space import SuperNet, SpaceConfig
    from macs import subnet_macs

try:
    from latfacenas.ms1mv2_data_imagefolder import (
        DataConfig,
        build_train_loader,
        load_bin,
        evaluate_verification,
    )
except ModuleNotFoundError:
    try:
        from ms1mv2_data_imagefolder import (
            DataConfig,
            build_train_loader,
            load_bin,
            evaluate_verification,
        )
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Stage 10 requires ms1mv2_data_imagefolder.py in the project root "
            "or latfacenas package."
        ) from exc


EVAL_VERSION = "latfacenas-stage10-full-accuracy-v1.0"

EXPECTED_FRONTS = {
    "phone_gpu": "Phone-GPU",
    "phone_cpu": "Phone-CPU",
    "pc_cpu": "PC-torch-cpu",
    "pc_cuda": "PC-torch-cuda",
}

PREDICTED_LATENCY_COLUMNS = {
    "phone_gpu": "pred_phone_gpu_ms",
    "phone_cpu": "pred_phone_cpu_ms",
    "pc_cpu": "pred_pc_cpu_ms",
    "pc_cuda": "pred_pc_cuda_ms",
}

CSV_COLUMNS = [
    "arch_id",
    "selected_by",
    "n_blocks",
    "macs_m",
    "search_acc_pct",
    "pred_phone_gpu_ms",
    "pred_phone_cpu_ms",
    "pred_pc_cpu_ms",
    "pred_pc_cuda_ms",
    "lfw_pct",
    "cfp_fp_pct",
    "agedb_30_pct",
    "arch_json",
]


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    h = sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def architecture_id(arch: Mapping[str, Any]) -> str:
    payload = json.dumps(
        arch,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return sha256(payload).hexdigest()


def atomic_write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def set_recalibration_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class FixedArch(nn.Module):
    def __init__(self, supernet: SuperNet, arch: Dict[str, Any]):
        super().__init__()
        self.supernet = supernet
        self.arch = arch

    def forward(self, x):
        return self.supernet(x, self.arch)


@torch.no_grad()
def recalibrate_bn(
    net: SuperNet,
    arch: Dict[str, Any],
    loader,
    device: torch.device,
    n_batches: int,
    seed: int,
) -> None:
    """Reset BN running statistics and recalibrate deterministically."""
    set_recalibration_seed(seed)

    for mod in net.modules():
        if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d)):
            mod.reset_running_stats()
            mod.momentum = None

    net.train()
    seen = 0
    for imgs, _ in loader:
        net(imgs.to(device), arch)
        seen += 1
        if seen >= n_batches:
            break

    if seen < n_batches:
        raise RuntimeError(
            f"BN recalibration loader yielded only {seen}/{n_batches} batches"
        )

    net.eval()


# ---------------------------------------------------------------------------
# Stage-09 front loading and deduplication
# ---------------------------------------------------------------------------

def load_completed_front(path: Path, expected_device: str) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Stage-09 front missing: {path}")

    doc = json.loads(path.read_text(encoding="utf-8"))

    if doc.get("status") != "PREDICTED_FRONT_ONLY":
        raise ValueError(f"{path.name}: unexpected status {doc.get('status')!r}")

    if doc.get("device") != expected_device:
        raise ValueError(
            f"{path.name}: device mismatch, expected {expected_device!r}, "
            f"got {doc.get('device')!r}"
        )

    stats = doc.get("stats") or {}
    if int(stats.get("generations_completed", -1)) != 20:
        raise ValueError(
            f"{path.name}: Stage 09 is incomplete; generations_completed="
            f"{stats.get('generations_completed')}"
        )

    if stats.get("early_stop_reason") not in (None, ""):
        raise ValueError(
            f"{path.name}: Stage 09 reports early_stop_reason="
            f"{stats.get('early_stop_reason')!r}"
        )

    pareto = doc.get("pareto")
    if not isinstance(pareto, list) or not pareto:
        raise ValueError(f"{path.name}: Pareto front is empty")

    return doc


def collect_unique_architectures(front_dir: Path, cfg: SpaceConfig):
    """
    Return one record per unique architecture while preserving all device-front
    memberships and search-time predicted latencies.
    """
    unique: Dict[str, Dict[str, Any]] = {}
    front_summary: Dict[str, int] = {}

    for target, expected_device in EXPECTED_FRONTS.items():
        path = front_dir / f"{target}.json"
        doc = load_completed_front(path, expected_device)
        front_summary[target] = len(doc["pareto"])

        for entry in doc["pareto"]:
            arch = entry.get("arch")
            aid = entry.get("arch_id")
            if not isinstance(arch, dict) or not aid:
                raise ValueError(f"{path.name}: Pareto entry missing arch/arch_id")

            computed_aid = architecture_id(arch)
            if computed_aid != aid:
                raise ValueError(
                    f"{path.name}: architecture ID mismatch for {aid}; "
                    f"computed {computed_aid}"
                )

            computed_macs = float(subnet_macs(arch, cfg=cfg))
            source_macs = float(entry.get("macs_m", computed_macs))
            if abs(computed_macs - source_macs) > 0.1:
                raise ValueError(
                    f"{path.name}: MAC mismatch for {aid}: "
                    f"source={source_macs:.6f}, recomputed={computed_macs:.6f}"
                )

            search_acc = float(entry["acc_search_pct"])
            pred_ms = float(entry["predicted_latency_ms"])

            if aid not in unique:
                unique[aid] = {
                    "arch_id": aid,
                    "arch": arch,
                    "n_blocks": int(sum(arch["depths"])),
                    "macs_m": computed_macs,
                    "search_acc_pct": search_acc,
                    "selected_by": [],
                    "predicted": {},
                }
            else:
                # Search-time accuracy is device-independent and should be shared.
                prev = float(unique[aid]["search_acc_pct"])
                if abs(prev - search_acc) > 1e-8:
                    raise ValueError(
                        f"search-accuracy mismatch for shared architecture {aid}: "
                        f"{prev} vs {search_acc}"
                    )

            unique[aid]["selected_by"].append(target)
            unique[aid]["predicted"][target] = pred_ms

    return unique, front_summary


# ---------------------------------------------------------------------------
# Resume cache
# ---------------------------------------------------------------------------

def cache_path_for(out_csv: Path) -> Path:
    return out_csv.with_suffix(out_csv.suffix + ".cache.json")


def metadata_path_for(out_csv: Path) -> Path:
    return out_csv.with_suffix(out_csv.suffix + ".meta.json")


def build_context(args, checkpoint_hash: str, benchmark_hashes: Dict[str, str]) -> Dict[str, Any]:
    return {
        "eval_version": EVAL_VERSION,
        "checkpoint_sha256": checkpoint_hash,
        "lfw_sha256": benchmark_hashes["LFW"],
        "cfp_fp_sha256": benchmark_hashes["CFP-FP"],
        "agedb_30_sha256": benchmark_hashes["AgeDB-30"],
        "bn_batches": int(args.bn_batches),
        "bn_seed": int(args.bn_seed),
        "recal_batch_size": int(args.recal_batch_size),
        "eval_batch_size": int(args.eval_batch_size),
        "benchmarks": ["LFW", "CFP-FP", "AgeDB-30"],
    }


def load_or_create_cache(path: Path, context: Dict[str, Any]) -> Dict[str, Any]:
    if not path.exists():
        return {
            "cache_version": EVAL_VERSION,
            "context": context,
            "entries": {},
        }

    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("cache_version") != EVAL_VERSION:
        raise ValueError(
            f"Stage-10 cache version mismatch in {path}. "
            "Delete the cache only if you intentionally want a clean rerun."
        )

    if doc.get("context") != context:
        raise ValueError(
            f"Stage-10 cache context mismatch in {path}. "
            "An accuracy-defining input changed; refusing to mix results. "
            "Delete the cache only if you intentionally want a clean rerun."
        )

    if not isinstance(doc.get("entries"), dict):
        raise ValueError(f"Malformed Stage-10 cache: {path}")

    return doc


# ---------------------------------------------------------------------------
# CSV output
# ---------------------------------------------------------------------------

def make_csv_row(record: Dict[str, Any], acc: Dict[str, float]) -> Dict[str, Any]:
    row = {
        "arch_id": record["arch_id"],
        "selected_by": ";".join(sorted(record["selected_by"])),
        "n_blocks": int(record["n_blocks"]),
        "macs_m": f"{float(record['macs_m']):.6f}",
        "search_acc_pct": f"{float(record['search_acc_pct']):.8f}",
        "pred_phone_gpu_ms": "",
        "pred_phone_cpu_ms": "",
        "pred_pc_cpu_ms": "",
        "pred_pc_cuda_ms": "",
        "lfw_pct": f"{float(acc['LFW']):.6f}",
        "cfp_fp_pct": f"{float(acc['CFP-FP']):.6f}",
        "agedb_30_pct": f"{float(acc['AgeDB-30']):.6f}",
        "arch_json": json.dumps(
            record["arch"],
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ),
    }

    for target, pred_ms in record["predicted"].items():
        row[PREDICTED_LATENCY_COLUMNS[target]] = f"{float(pred_ms):.9f}"

    return row


def write_csv(
    out_csv: Path,
    unique: Dict[str, Dict[str, Any]],
    entries: Dict[str, Dict[str, float]],
) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    for aid, rec in unique.items():
        if aid not in entries:
            continue
        rows.append(make_csv_row(rec, entries[aid]))

    # Deterministic order: full LFW accuracy, then MACs, then architecture ID.
    rows.sort(
        key=lambda r: (
            -float(r["lfw_pct"]),
            float(r["macs_m"]),
            r["arch_id"],
        )
    )

    tmp = out_csv.with_suffix(out_csv.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, out_csv)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--front-dir", required=True)
    ap.add_argument("--supernet", required=True)
    ap.add_argument("--ms1mv2", required=True)
    ap.add_argument("--lfw-bin", required=True)
    ap.add_argument("--cfp-fp-bin", required=True)
    ap.add_argument("--agedb-bin", required=True)
    ap.add_argument("--bn-batches", type=int, default=200)
    ap.add_argument("--bn-seed", type=int, default=2025)
    ap.add_argument("--recal-batch-size", type=int, default=128)
    ap.add_argument("--eval-batch-size", type=int, default=256)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # Canonical protocol guard.
    if args.bn_batches != 200:
        raise SystemExit(
            "[!] Canonical LAT-FaceNAS Stage 10 requires --bn-batches 200."
        )
    if args.bn_seed != 2025:
        raise SystemExit(
            "[!] Canonical LAT-FaceNAS Stage 10 requires --bn-seed 2025."
        )
    if args.recal_batch_size != 128:
        raise SystemExit(
            "[!] Canonical LAT-FaceNAS Stage 10 requires --recal-batch-size 128."
        )
    if args.eval_batch_size != 256:
        raise SystemExit(
            "[!] Canonical LAT-FaceNAS Stage 10 requires --eval-batch-size 256."
        )

    front_dir = Path(args.front_dir)
    out_csv = Path(args.out)

    required_paths = {
        "front directory": front_dir,
        "supernet": Path(args.supernet),
        "MS1MV2 root": Path(args.ms1mv2),
        "LFW bin": Path(args.lfw_bin),
        "CFP-FP bin": Path(args.cfp_fp_bin),
        "AgeDB-30 bin": Path(args.agedb_bin),
    }

    for label, path in required_paths.items():
        if label in ("front directory", "MS1MV2 root"):
            if not path.is_dir():
                raise FileNotFoundError(f"{label} not found: {path}")
        else:
            if not path.is_file():
                raise FileNotFoundError(f"{label} not found: {path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = SpaceConfig()

    # Validate all four Stage-09 fronts before loading the expensive benchmark data.
    unique, front_summary = collect_unique_architectures(front_dir, cfg)

    print(f"[i] Stage 10 version: {EVAL_VERSION}")
    print(f"[i] evaluation device: {device}")
    print(
        "[i] Stage-09 fronts: "
        + ", ".join(f"{k}={v}" for k, v in front_summary.items())
    )
    print(
        f"[i] unique architectures after cross-device deduplication: {len(unique)} "
        f"(from {sum(front_summary.values())} front entries)"
    )
    print(
        f"[i] protocol: BN={args.bn_batches} batches, seed={args.bn_seed}, "
        f"recal_batch={args.recal_batch_size}, eval_batch={args.eval_batch_size}"
    )
    print("[i] benchmarks: full LFW + full CFP-FP + full AgeDB-30")

    # Load adopted checkpoint.
    base = SuperNet(cfg).to(device)
    ck = torch.load(args.supernet, map_location=device)
    if not isinstance(ck, dict) or "net" not in ck:
        raise ValueError("supernet checkpoint must be a dict containing key 'net'")
    base.load_state_dict(ck["net"])
    base.eval()

    checkpoint_hash = file_sha256(args.supernet)
    print(
        f"[i] checkpoint: epoch={ck.get('epoch', '?')} | "
        f"sha256={checkpoint_hash[:12]}"
    )

    # Build deterministic recalibration loader.
    lfw_parent = str(Path(args.lfw_bin).resolve().parent)
    recal_loader, _ = build_train_loader(
        DataConfig(
            root_dir=args.ms1mv2,
            bin_dir=lfw_parent,
            batch_size=args.recal_batch_size,
        )
    )

    # Load FULL verification bins; unlike Stage 09, there is no pair slicing here.
    benchmark_paths = {
        "LFW": Path(args.lfw_bin),
        "CFP-FP": Path(args.cfp_fp_bin),
        "AgeDB-30": Path(args.agedb_bin),
    }

    benchmark_hashes = {
        name: file_sha256(path)
        for name, path in benchmark_paths.items()
    }

    benchmarks = {}
    for name, path in benchmark_paths.items():
        data, issame = load_bin(str(path), 112)
        benchmarks[name] = (data, issame)
        print(f"[i] loaded {name}: {len(issame)} verification pairs")

    context = build_context(args, checkpoint_hash, benchmark_hashes)
    cache_path = cache_path_for(out_csv)
    cache_doc = load_or_create_cache(cache_path, context)
    entries: Dict[str, Dict[str, float]] = cache_doc["entries"]

    # Verify cached entries belong to the current candidate union.
    unknown_cached = sorted(set(entries) - set(unique))
    if unknown_cached:
        raise ValueError(
            f"Stage-10 cache contains {len(unknown_cached)} architectures not present "
            "in the current Stage-09 fronts. Refusing stale-cache reuse."
        )

    if entries:
        print(
            f"[resume] {len(entries)}/{len(unique)} architectures already have "
            "context-matched full accuracies"
        )

    # Evaluate each unique architecture exactly once.
    ordered_ids = sorted(
        unique,
        key=lambda aid: (
            float(unique[aid]["macs_m"]),
            int(unique[aid]["n_blocks"]),
            aid,
        ),
    )

    total = len(ordered_ids)
    for idx, aid in enumerate(ordered_ids, start=1):
        rec = unique[aid]

        if aid in entries:
            accs = entries[aid]
            print(
                f"[{idx:02d}/{total}] RESUME {aid[:12]} | "
                f"{rec['n_blocks']:>2} blocks | {rec['macs_m']:.1f} M | "
                f"LFW {float(accs['LFW']):.3f}%"
            )
            continue

        model = copy.deepcopy(base)

        recalibrate_bn(
            model,
            rec["arch"],
            recal_loader,
            device,
            args.bn_batches,
            args.bn_seed,
        )

        accs: Dict[str, float] = {}
        for benchmark_name, (data, issame) in benchmarks.items():
            acc, _ = evaluate_verification(
                FixedArch(model, rec["arch"]),
                data,
                issame,
                device,
                batch_size=args.eval_batch_size,
            )
            accs[benchmark_name] = round(float(acc) * 100.0, 6)

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        entries[aid] = accs

        # Save after every completed architecture for safe resume.
        atomic_write_json(cache_path, cache_doc)

        # Also refresh the partial CSV after every architecture.
        write_csv(out_csv, unique, entries)

        print(
            f"[{idx:02d}/{total}] DONE   {aid[:12]} | "
            f"{rec['n_blocks']:>2} blocks | {rec['macs_m']:.1f} M | "
            f"LFW {accs['LFW']:.3f}% | "
            f"CFP-FP {accs['CFP-FP']:.3f}% | "
            f"AgeDB-30 {accs['AgeDB-30']:.3f}%"
        )

    if len(entries) != len(unique):
        raise RuntimeError(
            f"Stage 10 incomplete: {len(entries)}/{len(unique)} architectures evaluated"
        )

    # Final deterministic CSV.
    write_csv(out_csv, unique, entries)

    metadata = {
        "stage": "04-full-accuracy",
        "pipeline_stage": "10_full_accuracy",
        "eval_version": EVAL_VERSION,
        "status": "COMPLETE",
        "checkpoint_path": str(Path(args.supernet).resolve()),
        "checkpoint_epoch_field": ck.get("epoch"),
        "context": context,
        "front_counts": front_summary,
        "front_entries_total": int(sum(front_summary.values())),
        "unique_architectures": int(len(unique)),
        "completed_architectures": int(len(entries)),
        "output_csv": str(out_csv.resolve()),
        "cache_path": str(cache_path.resolve()),
    }
    meta_path = metadata_path_for(out_csv)
    atomic_write_json(meta_path, metadata)

    print("")
    print(f"[done] full accuracy evaluation complete: {len(entries)} architectures")
    print(f"[saved] {out_csv}")
    print(f"[saved] resume cache: {cache_path}")
    print(f"[saved] metadata: {meta_path}")
    print("[next] Rebuild the per-device Pareto fronts using full accuracy, then measure finalists on real hardware.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
