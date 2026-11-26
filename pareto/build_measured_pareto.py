"""Build final per-device Pareto fronts from Stage-10 accuracy and Stage-11 real latency.

The join key is the full canonical ``arch_id`` only. Predicted latency is retained for
traceability, but Pareto dominance uses full LFW accuracy and real measured median latency.
Completed Stage-11 sessions marked ``noise_limited`` are valid evidence and are propagated
without being relabelled as strict passes.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence

VERSION = "latfacenas-stage12-measured-pareto-v1.0"

DEVICE_SPECS = {
    "phone_gpu": {
        "label": "Phone-GPU",
        "latency_rel": Path("phone_gpu") / "final.csv",
        "provenance_rel": Path("phone_gpu") / "provenance.json",
        "latency_cols": ("median_ms", "latency_ms", "measured_median_ms"),
        "std_cols": ("std_ms", "measured_std_ms"),
        "cv_cols": ("cv_pct", "exec_cv_pct"),
        "rounds_cols": ("n_rounds",),
        "pred_col": "pred_phone_gpu_ms",
    },
    "phone_cpu": {
        "label": "Phone-CPU",
        "latency_rel": Path("phone_cpu") / "final.csv",
        "provenance_rel": Path("phone_cpu") / "provenance.json",
        "latency_cols": ("median_ms", "latency_ms", "measured_median_ms"),
        "std_cols": ("std_ms", "measured_std_ms"),
        "cv_cols": ("cv_pct", "exec_cv_pct"),
        "rounds_cols": ("n_rounds",),
        "pred_col": "pred_phone_cpu_ms",
    },
    "pc_cpu": {
        "label": "PC-CPU",
        "latency_rel": Path("pc_cpu") / "summary.csv",
        "provenance_rel": Path("pc_cpu") / "provenance.json",
        "latency_cols": ("exec_median_ms", "median_ms", "measured_median_ms", "latency_ms"),
        "std_cols": ("exec_std_ms", "std_ms", "measured_std_ms"),
        "cv_cols": ("exec_cv_pct", "cv_pct"),
        "rounds_cols": ("n_rounds",),
        "pred_col": "pred_pc_cpu_ms",
    },
    "pc_cuda": {
        "label": "PC-CUDA",
        "latency_rel": Path("pc_cuda") / "summary.csv",
        "provenance_rel": Path("pc_cuda") / "provenance.json",
        "latency_cols": ("exec_median_ms", "median_ms", "measured_median_ms", "latency_ms"),
        "std_cols": ("exec_std_ms", "std_ms", "measured_std_ms"),
        "cv_cols": ("exec_cv_pct", "cv_pct"),
        "rounds_cols": ("n_rounds",),
        "pred_col": "pred_pc_cuda_ms",
    },
}

OUTPUT_FIELDS = [
    "device",
    "arch_id",
    "selected_by",
    "n_blocks",
    "macs_m",
    "search_acc_pct",
    "predicted_latency_ms",
    "measured_latency_ms",
    "latency_std_ms",
    "latency_cv_pct",
    "n_rounds",
    "lfw_pct",
    "cfp_fp_pct",
    "agedb_30_pct",
    "measurement_quality",
    "strict_rank_stability_gate_passed",
    "is_pareto",
]


def fail(message: str) -> "None":
    raise SystemExit(f"[REFUSED] {message}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_csv(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        fail(f"missing required CSV: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        fail(f"CSV is empty: {path}")
    return rows


def load_json(path: Path) -> Mapping:
    if not path.is_file():
        fail(f"missing required JSON: {path}")
    with path.open("r", encoding="utf-8-sig") as f:
        obj = json.load(f)
    if not isinstance(obj, dict):
        fail(f"expected JSON object: {path}")
    return obj


def require_columns(rows: Sequence[Mapping[str, str]], required: Iterable[str], path: Path) -> None:
    cols = set(rows[0].keys())
    missing = [c for c in required if c not in cols]
    if missing:
        fail(f"{path} is missing required columns: {', '.join(missing)}")


def finite_float(value, field: str, context: str, *, positive: bool = False) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError):
        fail(f"non-numeric {field} for {context}: {value!r}")
    if not math.isfinite(x):
        fail(f"non-finite {field} for {context}: {value!r}")
    if positive and x <= 0:
        fail(f"{field} must be > 0 for {context}; got {x}")
    return x


def optional_float(row: Mapping[str, str], cols: Sequence[str], context: str):
    for col in cols:
        value = row.get(col)
        if value not in (None, ""):
            return finite_float(value, col, context)
    return None


def choose_required_float(row: Mapping[str, str], cols: Sequence[str], context: str, *, positive=False):
    for col in cols:
        value = row.get(col)
        if value not in (None, ""):
            return finite_float(value, col, context, positive=positive), col
    fail(f"none of the required columns {list(cols)} has a value for {context}")


def parse_bool(value):
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s in {"true", "1", "yes"}:
        return True
    if s in {"false", "0", "no"}:
        return False
    return None


def validate_accuracy(accuracy_path: Path):
    rows = load_csv(accuracy_path)
    required = [
        "arch_id", "selected_by", "n_blocks", "macs_m", "search_acc_pct",
        "lfw_pct", "cfp_fp_pct", "agedb_30_pct",
    ]
    require_columns(rows, required, accuracy_path)

    by_id: Dict[str, Dict[str, str]] = {}
    counts = {d: 0 for d in DEVICE_SPECS}
    for row in rows:
        arch_id = str(row.get("arch_id", "")).strip().lower()
        if len(arch_id) != 64 or any(c not in "0123456789abcdef" for c in arch_id):
            fail(f"invalid full arch_id in {accuracy_path}: {arch_id!r}")
        if arch_id in by_id:
            fail(f"duplicate arch_id in {accuracy_path}: {arch_id}")
        selected_by = str(row.get("selected_by", "")).strip().lower()
        if selected_by not in DEVICE_SPECS:
            fail(f"unexpected selected_by={selected_by!r} for {arch_id}")
        row = dict(row)
        row["arch_id"] = arch_id
        row["selected_by"] = selected_by
        # Validate all numeric paper fields before any join is attempted.
        finite_float(row["n_blocks"], "n_blocks", arch_id, positive=True)
        finite_float(row["macs_m"], "macs_m", arch_id, positive=True)
        finite_float(row["search_acc_pct"], "search_acc_pct", arch_id)
        finite_float(row["lfw_pct"], "lfw_pct", arch_id)
        finite_float(row["cfp_fp_pct"], "cfp_fp_pct", arch_id)
        finite_float(row["agedb_30_pct"], "agedb_30_pct", arch_id)
        pred_col = DEVICE_SPECS[selected_by]["pred_col"]
        if pred_col not in row or row[pred_col] in (None, ""):
            fail(f"missing {pred_col} for Stage-09 owner {selected_by}: {arch_id}")
        finite_float(row[pred_col], pred_col, arch_id, positive=True)
        by_id[arch_id] = row
        counts[selected_by] += 1

    return rows, by_id, counts


def validate_accuracy_meta(accuracy_path: Path, accuracy_count: int, counts: Mapping[str, int]):
    meta_path = accuracy_path.with_suffix(accuracy_path.suffix + ".meta.json")
    if not meta_path.is_file():
        return None, None
    meta = load_json(meta_path)
    if meta.get("status") != "COMPLETE":
        fail(f"Stage-10 metadata is not COMPLETE: {meta_path}")
    if int(meta.get("unique_architectures", -1)) != accuracy_count:
        fail("Stage-10 metadata unique_architectures does not match full_accuracy.csv")
    front_counts = meta.get("front_counts") or {}
    for dev, n in counts.items():
        if int(front_counts.get(dev, -1)) != n:
            fail(f"Stage-10 front count mismatch for {dev}: metadata={front_counts.get(dev)}, csv={n}")
    return meta_path, meta


def validate_provenance(device: str, prov_path: Path, prov: Mapping, expected_count: int):
    spec = DEVICE_SPECS[device]
    quality = str(prov.get("measurement_quality") or "unknown")
    strict_gate = prov.get("strict_rank_stability_gate_passed")
    if strict_gate is None:
        strict_gate = (prov.get("diagnostics") or {}).get("strict_rank_stability_gate_passed")

    if device.startswith("phone_"):
        if prov.get("status") != "COMPLETE":
            fail(f"{device} provenance is not COMPLETE: {prov_path}")
        if int(prov.get("candidate_count", -1)) != expected_count:
            fail(f"{device} provenance candidate_count mismatch")
        rounds = int(prov.get("recorded_rounds", -1))
        if rounds <= 0 or int(prov.get("target_measurements", -1)) != expected_count * rounds:
            fail(f"{device} provenance target measurement count is inconsistent")
        if prov.get("burn_in_excluded_from_all_statistics") is not True:
            fail(f"{device} provenance does not certify burn-in exclusion")
        expected_device = spec["label"]
        if str(prov.get("device")) != expected_device:
            fail(f"{device} provenance device mismatch: {prov.get('device')!r}")
    else:
        if prov.get("schema_version") != "latfacenas-pc-final-validation-v1.0":
            fail(f"unexpected PC final-validation schema for {device}: {prov.get('schema_version')!r}")
        if int(prov.get("pool_count", -1)) != expected_count:
            fail(f"{device} provenance pool_count mismatch")
        cfg = prov.get("config") or {}
        rounds = int(cfg.get("recorded_rounds", -1))
        if rounds <= 0 or int(cfg.get("total_executed_rounds", -1)) != rounds + int(cfg.get("burn_in_rounds", -1)):
            fail(f"{device} provenance round counts are inconsistent")
        if cfg.get("reported_latency_statistic") != "median_across_recorded_rounds":
            fail(f"{device} provenance does not use median_across_recorded_rounds")
        if cfg.get("burn_in_excluded_from_all_statistics") is not True:
            fail(f"{device} provenance does not certify burn-in exclusion")
        expected_raw_device = "cpu" if device == "pc_cpu" else "cuda"
        if str(prov.get("device")) != expected_raw_device:
            fail(f"{device} provenance device mismatch: {prov.get('device')!r}")
        if not prov.get("finished_at_utc"):
            fail(f"{device} provenance has no finished_at_utc")

    # A diagnostic failure is retained by design. Do not turn noise_limited evidence into a failure.
    return quality, parse_bool(strict_gate), rounds


def load_device_rows(device: str, latency_dir: Path, accuracy_by_id: Mapping[str, Mapping[str, str]], expected_ids: set):
    spec = DEVICE_SPECS[device]
    latency_path = latency_dir / spec["latency_rel"]
    prov_path = latency_dir / spec["provenance_rel"]
    rows = load_csv(latency_path)
    require_columns(rows, ["arch_id", "macs_m"], latency_path)
    if not any(c in rows[0] for c in ("blocks", "n_blocks")):
        fail(f"{latency_path} has neither blocks nor n_blocks")

    prov = load_json(prov_path)
    quality, strict_gate, recorded_rounds = validate_provenance(device, prov_path, prov, len(expected_ids))

    seen = set()
    merged = []
    chosen_latency_col = None
    for row in rows:
        arch_id = str(row.get("arch_id", "")).strip().lower()
        if arch_id in seen:
            fail(f"duplicate arch_id in {latency_path}: {arch_id}")
        seen.add(arch_id)
        if arch_id not in expected_ids:
            fail(f"{device} measured an architecture not owned by its Stage-09 front: {arch_id}")
        if arch_id not in accuracy_by_id:
            fail(f"{device} measured arch_id missing from Stage-10 accuracy: {arch_id}")

        acc = accuracy_by_id[arch_id]
        context = f"{device}:{arch_id}"
        measured_ms, used_col = choose_required_float(row, spec["latency_cols"], context, positive=True)
        if chosen_latency_col is None:
            chosen_latency_col = used_col
        elif chosen_latency_col != used_col:
            fail(f"mixed latency columns inside {latency_path}: {chosen_latency_col} vs {used_col}")

        lat_macs = finite_float(row["macs_m"], "macs_m", context, positive=True)
        acc_macs = finite_float(acc["macs_m"], "macs_m", context, positive=True)
        if abs(lat_macs - acc_macs) > 0.001:
            fail(f"MAC mismatch for {context}: Stage-10={acc_macs}, Stage-11={lat_macs}")

        block_col = "blocks" if row.get("blocks") not in (None, "") else "n_blocks"
        lat_blocks = int(round(finite_float(row[block_col], block_col, context, positive=True)))
        acc_blocks = int(round(finite_float(acc["n_blocks"], "n_blocks", context, positive=True)))
        if lat_blocks != acc_blocks:
            fail(f"block-count mismatch for {context}: Stage-10={acc_blocks}, Stage-11={lat_blocks}")

        std_ms = optional_float(row, spec["std_cols"], context)
        cv_pct = optional_float(row, spec["cv_cols"], context)
        n_rounds = None
        for c in spec["rounds_cols"]:
            if row.get(c) not in (None, ""):
                n_rounds = int(round(finite_float(row[c], c, context, positive=True)))
                break
        if n_rounds is None:
            n_rounds = recorded_rounds
        if n_rounds != recorded_rounds:
            fail(f"round-count mismatch for {context}: row={n_rounds}, provenance={recorded_rounds}")

        pred = finite_float(acc[spec["pred_col"]], spec["pred_col"], context, positive=True)
        out = {
            "device": spec["label"],
            "arch_id": arch_id,
            "selected_by": device,
            "n_blocks": acc_blocks,
            "macs_m": acc_macs,
            "search_acc_pct": finite_float(acc["search_acc_pct"], "search_acc_pct", context),
            "predicted_latency_ms": pred,
            "measured_latency_ms": measured_ms,
            "latency_std_ms": std_ms if std_ms is not None else "",
            "latency_cv_pct": cv_pct if cv_pct is not None else "",
            "n_rounds": n_rounds,
            "lfw_pct": finite_float(acc["lfw_pct"], "lfw_pct", context),
            "cfp_fp_pct": finite_float(acc["cfp_fp_pct"], "cfp_fp_pct", context),
            "agedb_30_pct": finite_float(acc["agedb_30_pct"], "agedb_30_pct", context),
            "measurement_quality": quality,
            "strict_rank_stability_gate_passed": "" if strict_gate is None else strict_gate,
            "is_pareto": False,
        }
        merged.append(out)

    if seen != expected_ids:
        missing = sorted(expected_ids - seen)
        extra = sorted(seen - expected_ids)
        fail(f"{device} arch_id set mismatch; missing={missing}, extra={extra}")

    return merged, {
        "latency_file": str(latency_path.resolve()),
        "latency_file_sha256": sha256_file(latency_path),
        "latency_column": chosen_latency_col,
        "provenance_file": str(prov_path.resolve()),
        "provenance_sha256": sha256_file(prov_path),
        "measurement_quality": quality,
        "strict_rank_stability_gate_passed": strict_gate,
        "candidate_count": len(merged),
        "recorded_rounds": recorded_rounds,
    }


def dominates(a: Mapping, b: Mapping) -> bool:
    """True when a is no slower and no less accurate, with at least one strict improvement."""
    return (
        a["lfw_pct"] >= b["lfw_pct"]
        and a["measured_latency_ms"] <= b["measured_latency_ms"]
        and (
            a["lfw_pct"] > b["lfw_pct"]
            or a["measured_latency_ms"] < b["measured_latency_ms"]
        )
    )


def pareto_front(rows: Sequence[Mapping]) -> List[Dict]:
    front = []
    for i, row in enumerate(rows):
        if not any(dominates(other, row) for j, other in enumerate(rows) if i != j):
            front.append(dict(row))
    front.sort(key=lambda r: (r["measured_latency_ms"], -r["lfw_pct"], r["arch_id"]))
    return front


def write_csv(path: Path, rows: Sequence[Mapping]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=OUTPUT_FIELDS)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in OUTPUT_FIELDS})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--accuracy", required=True, type=Path)
    ap.add_argument("--latency-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--allow-overwrite", action="store_true")
    args = ap.parse_args()

    accuracy_path = args.accuracy.resolve()
    latency_dir = args.latency_dir.resolve()
    out_dir = args.out_dir.resolve()
    if not latency_dir.is_dir():
        fail(f"latency directory not found: {latency_dir}")
    if not out_dir.is_dir():
        fail(f"output directory not found: {out_dir}")

    accuracy_rows, accuracy_by_id, accuracy_counts = validate_accuracy(accuracy_path)
    meta_path, _meta = validate_accuracy_meta(accuracy_path, len(accuracy_rows), accuracy_counts)

    print(f"[OK] Stage-10 accuracy: {len(accuracy_rows)} unique architectures")
    print("[i] Stage-12 join key: full arch_id only")
    print("[i] Pareto objectives: maximize full LFW accuracy, minimize real measured median latency")

    all_rows: List[Dict] = []
    fronts: Dict[str, List[Dict]] = {}
    sources = {}
    expected_outputs = [out_dir / "measured_all.csv", out_dir / "measured_pareto.csv",
                        out_dir / "measured_pareto.json", out_dir / "provenance.json"]
    expected_outputs += [out_dir / f"pareto_{d}.csv" for d in DEVICE_SPECS]
    existing = [p for p in expected_outputs if p.exists()]
    if existing and not args.allow_overwrite:
        fail("Stage-12 output already exists; use a fresh directory or --allow-overwrite for an intentional deterministic rebuild: "
             + ", ".join(str(p) for p in existing))

    for device, spec in DEVICE_SPECS.items():
        expected_ids = {aid for aid, row in accuracy_by_id.items() if row["selected_by"] == device}
        if not expected_ids:
            fail(f"Stage-10 accuracy contains no architectures selected_by={device}")
        merged, src = load_device_rows(device, latency_dir, accuracy_by_id, expected_ids)
        front = pareto_front(merged)
        front_ids = {r["arch_id"] for r in front}
        for r in merged:
            r["is_pareto"] = r["arch_id"] in front_ids
        for r in front:
            r["is_pareto"] = True

        merged.sort(key=lambda r: (r["measured_latency_ms"], -r["lfw_pct"], r["arch_id"]))
        fronts[device] = front
        all_rows.extend(merged)
        sources[device] = src
        print(
            f"[OK] {spec['label']}: measured={len(merged)}/{len(expected_ids)} exact arch_ids | "
            f"latency_col={src['latency_column']} | Pareto={len(front)} | quality={src['measurement_quality']}"
        )

    if len(all_rows) != len(accuracy_rows):
        fail(f"combined measured rows={len(all_rows)} but Stage-10 accuracy rows={len(accuracy_rows)}")
    if len({r["arch_id"] for r in all_rows}) != len(all_rows):
        fail("an architecture appeared in more than one measured device set; expected disjoint Stage-09 fronts")

    all_rows.sort(key=lambda r: (r["device"], r["measured_latency_ms"], -r["lfw_pct"], r["arch_id"]))
    combined_front = []
    for device in DEVICE_SPECS:
        combined_front.extend(fronts[device])

    write_csv(out_dir / "measured_all.csv", all_rows)
    write_csv(out_dir / "measured_pareto.csv", combined_front)
    for device in DEVICE_SPECS:
        write_csv(out_dir / f"pareto_{device}.csv", fronts[device])

    json_payload = {
        "schema_version": VERSION,
        "objective": {"maximize": "full LFW accuracy (%)", "minimize": "real measured median latency (ms)"},
        "devices": {device: fronts[device] for device in DEVICE_SPECS},
    }
    with (out_dir / "measured_pareto.json").open("w", encoding="utf-8") as f:
        json.dump(json_payload, f, indent=2)

    provenance = {
        "stage": "12-build-measured-pareto",
        "schema_version": VERSION,
        "status": "COMPLETE",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "join_key": "full arch_id",
        "pareto_objective": {
            "maximize": "full LFW accuracy (%)",
            "minimize": "real measured median latency (ms)",
            "cfp_fp_and_agedb30": "reported attributes; not Pareto axes",
        },
        "accuracy_source": {
            "path": str(accuracy_path),
            "sha256": sha256_file(accuracy_path),
            "rows": len(accuracy_rows),
            "meta_path": str(meta_path.resolve()) if meta_path else None,
            "meta_sha256": sha256_file(meta_path) if meta_path else None,
        },
        "device_sources": sources,
        "counts": {
            "measured_total": len(all_rows),
            "pareto_total": len(combined_front),
            "per_device_measured": {d: sum(1 for r in all_rows if r["selected_by"] == d) for d in DEVICE_SPECS},
            "per_device_pareto": {d: len(fronts[d]) for d in DEVICE_SPECS},
        },
        "quality_policy": "Completed Stage-11 noise_limited evidence is retained; strict diagnostic status is propagated, not relabelled.",
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "outputs": [str(p.resolve()) for p in expected_outputs if p.name != "provenance.json"],
    }
    with (out_dir / "provenance.json").open("w", encoding="utf-8") as f:
        json.dump(provenance, f, indent=2)

    print("-" * 72)
    print(f"[done] measured candidates: {len(all_rows)}")
    print(f"[done] final measured Pareto rows: {len(combined_front)}")
    for device, spec in DEVICE_SPECS.items():
        print(f"       {spec['label']:<10} {len(fronts[device])}/{accuracy_counts[device]} on measured Pareto")
    print(f"[saved] {out_dir / 'measured_all.csv'}")
    print(f"[saved] {out_dir / 'measured_pareto.csv'}")
    print(f"[saved] {out_dir / 'provenance.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
