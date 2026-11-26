"""Canonical LAT-FaceNAS TFLite exporter.

Two explicit purposes are supported:

1) profiling
   Reproduces the frozen profiling-pool export behavior.

2) final_validation
   Exports one Stage-09 device-specific candidate front plus the fixed independent
   anchor architecture used by all four final hardware-validation targets.

The exporter runs in Linux/WSL with litert-torch / ai-edge-torch. It never reads
historical latency results. Every exported file is keyed by the canonical SHA-256
architecture id and recorded in a provenance-rich manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from latfacenas.architecture import architecture_id
from latfacenas.macs import subnet_macs
from latfacenas.search_space import SpaceConfig, SuperNet

IMG = 112
EMB = 512


class FrozenSubnet(nn.Module):
    """Freeze one architecture so the exported forward takes only the input image."""

    def __init__(self, supernet: SuperNet, arch: dict[str, Any]):
        super().__init__()
        self.supernet = supernet
        self.arch = arch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.supernet(x, self.arch)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _items_from_json(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data.get("pareto", data) if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise SystemExit(f"Architecture file has unsupported structure: {path}")
    return items


def load_pool(path: Path, expect: int | None) -> list[dict[str, Any]]:
    items = _items_from_json(path)
    if expect is not None and len(items) != expect:
        raise SystemExit(f"Expected {expect} architectures, found {len(items)} in {path}")

    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    max_dev = 0.0

    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            raise SystemExit(f"Architecture entry {idx} is not an object: {path}")
        arch = item["arch"] if "arch" in item else item
        if not isinstance(arch, dict) or not all(k in arch for k in ("depths", "t", "k")):
            raise SystemExit(f"Architecture entry {idx} has no valid arch object: {path}")

        aid = architecture_id(arch)
        if aid in seen:
            raise SystemExit(f"Duplicate architecture id at index {idx}: {aid}")
        seen.add(aid)

        recomputed = float(subnet_macs(arch))
        stored_value = item.get("macs_m", item.get("macs", recomputed))
        stored = float(stored_value)
        max_dev = max(max_dev, abs(stored - recomputed))

        rows.append(
            {
                "index": idx,
                "arch_id": aid,
                "name": item.get("name", f"arch_{idx:02d}"),
                "stored_macs_m": stored,
                "macs_m": recomputed,
                "blocks": int(sum(arch["depths"])),
                "arch": arch,
            }
        )

    if max_dev >= 0.5:
        raise SystemExit(
            f"Stored/recomputed MACs disagree in {path}; max deviation={max_dev:.3f} M"
        )

    print(f"[OK] architecture pool: {len(rows)} unique architectures")
    print(f"[OK] stored/recomputed MACs max deviation: {max_dev:.3f} M")
    return rows


def load_anchor(path: Path, prefix: str) -> dict[str, Any]:
    rows = load_pool(path, expect=None)
    matches = [row for row in rows if row["arch_id"].startswith(prefix)]
    if len(matches) != 1:
        raise SystemExit(
            f"Expected exactly one fixed anchor matching prefix {prefix!r}; "
            f"found {len(matches)} in {path}"
        )
    return matches[0]


def get_converter():
    for name in ("litert_torch", "ai_edge_torch"):
        try:
            module = __import__(name)
        except ImportError:
            continue
        if hasattr(module, "convert"):
            print(f"[i] converter module: {name}")
            return module
    raise SystemExit(
        "Need litert-torch/ai-edge-torch in the WSL export environment. "
        "Activate the LAT-FaceNAS export environment and verify dependencies."
    )


def sanity_check(path: Path) -> dict[str, Any]:
    result: dict[str, Any] = {"attempted": False, "ok": None}
    try:
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            from tensorflow.lite import Interpreter

        result["attempted"] = True
        itp = Interpreter(model_path=str(path))
        itp.allocate_tensors()
        inp = itp.get_input_details()[0]
        out = itp.get_output_details()[0]
        x = np.random.default_rng(2025).uniform(-1, 1, inp["shape"]).astype(np.float32)
        itp.set_tensor(inp["index"], x)
        itp.invoke()
        y = itp.get_tensor(out["index"])
        result.update(
            {
                "ok": tuple(y.shape) == (1, EMB),
                "input_shape": [int(v) for v in inp["shape"]],
                "output_shape": [int(v) for v in y.shape],
            }
        )
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def export_one(
    converter,
    net: SuperNet,
    row: dict[str, Any],
    out_path: Path,
    *,
    role: str,
) -> dict[str, Any]:
    model = FrozenSubnet(net, row["arch"]).eval()
    sample = (torch.randn(1, 3, IMG, IMG),)
    edge = converter.convert(model, sample)
    edge.export(str(out_path))

    if not out_path.is_file() or out_path.stat().st_size == 0:
        raise RuntimeError("converter returned without producing a non-empty TFLite file")

    rec = dict(row)
    rec["role"] = role
    rec["file"] = out_path.name
    rec["status"] = "ok"
    rec["size_bytes"] = out_path.stat().st_size
    rec["sha256"] = sha256_file(out_path)
    rec["sanity"] = sanity_check(out_path)

    if rec["sanity"].get("attempted") and rec["sanity"].get("ok") is False:
        raise RuntimeError(f"TFLite sanity output shape failed for {out_path.name}")

    return rec


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--supernet", required=True)
    ap.add_argument("--archs", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--expect", type=int, default=42)
    ap.add_argument(
        "--purpose",
        choices=("profiling", "final_validation"),
        default="profiling",
    )
    ap.add_argument(
        "--anchor-archs",
        default=None,
        help="independent architecture pool containing the fixed validation anchor",
    )
    ap.add_argument("--anchor-id-prefix", default="5776f7f65fad")
    ap.add_argument("--allow-overwrite", action="store_true")
    args = ap.parse_args()

    ckpt_path = Path(args.supernet).resolve()
    arch_path = Path(args.archs).resolve()
    out_dir = Path(args.out_dir).resolve()

    if not ckpt_path.is_file():
        raise SystemExit(f"Checkpoint not found: {ckpt_path}")
    if not arch_path.is_file():
        raise SystemExit(f"Architecture file not found: {arch_path}")

    if out_dir.exists() and any(out_dir.iterdir()) and not args.allow_overwrite:
        raise SystemExit(
            f"Output directory is not empty: {out_dir}. "
            "Use a fresh directory or --allow-overwrite intentionally."
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_pool(arch_path, args.expect)
    pool_sha = sha256_file(arch_path)
    ckpt_sha = sha256_file(ckpt_path)

    print(f"[i] purpose:             {args.purpose}")
    print(f"[i] architecture SHA256: {pool_sha}")
    print(f"[i] checkpoint SHA256:   {ckpt_sha}")

    net = SuperNet(SpaceConfig()).eval()
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if not isinstance(ck, dict) or "net" not in ck:
        raise SystemExit("Checkpoint must contain key 'net'")
    net.load_state_dict(ck["net"])
    print(f"[i] loaded checkpoint epoch field: {ck.get('epoch', '?')}")

    converter = get_converter()
    manifest_path = out_dir / "manifest.json"

    if args.purpose == "profiling":
        # Preserve the original Stage-03 manifest contract for frozen-pool reproducibility.
        manifest: dict[str, Any] = {
            "schema_version": "latfacenas-phone-export-v1",
            "purpose": "profiling",
            "architecture_pool": str(arch_path),
            "architecture_pool_sha256": pool_sha,
            "checkpoint": str(ckpt_path),
            "checkpoint_sha256": ckpt_sha,
            "checkpoint_epoch_field": ck.get("epoch"),
            "expected_count": args.expect,
            "exports": [],
        }

        failures = 0
        for n, row in enumerate(rows, 1):
            filename = f"subnet_{row['arch_id'][:16]}.tflite"
            out_path = out_dir / filename
            print(
                f"[{n:02d}/{len(rows)}] {filename} | {row['macs_m']:.1f} M | "
                f"{row['blocks']} blocks"
            )
            try:
                rec = export_one(converter, net, row, out_path, role="profiling_candidate")
                print(f"    [OK] {out_path.stat().st_size / 1024:.0f} KB")
            except Exception as exc:
                failures += 1
                rec = dict(row)
                rec.update(
                    {
                        "role": "profiling_candidate",
                        "file": filename,
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                print(f"    [FAILED] {rec['error']}")
            manifest["exports"].append(rec)
            write_manifest(manifest_path, manifest)

        ok_count = sum(r["status"] == "ok" for r in manifest["exports"])
        manifest["ok_count"] = ok_count
        manifest["failed_count"] = failures
        manifest["complete"] = failures == 0 and ok_count == args.expect
        write_manifest(manifest_path, manifest)

    else:
        if not args.anchor_archs:
            raise SystemExit("--anchor-archs is required for --purpose final_validation")

        anchor_path = Path(args.anchor_archs).resolve()
        if not anchor_path.is_file():
            raise SystemExit(f"Anchor architecture file not found: {anchor_path}")
        anchor = load_anchor(anchor_path, args.anchor_id_prefix)
        anchor_pool_sha = sha256_file(anchor_path)

        manifest = {
            "schema_version": "latfacenas-phone-final-validation-export-v1",
            "purpose": "final_validation",
            "source_architectures": str(arch_path),
            "source_architectures_sha256": pool_sha,
            "candidate_count_expected": args.expect,
            "checkpoint": str(ckpt_path),
            "checkpoint_sha256": ckpt_sha,
            "checkpoint_epoch_field": ck.get("epoch"),
            "anchor_source": str(anchor_path),
            "anchor_source_sha256": anchor_pool_sha,
            "anchor_id_prefix": args.anchor_id_prefix,
            "candidates": [],
            "anchor": None,
            "complete": False,
        }

        failures = 0
        for n, row in enumerate(rows, 1):
            filename = f"subnet_{row['arch_id'][:16]}.tflite"
            out_path = out_dir / filename
            print(
                f"[candidate {n:02d}/{len(rows)}] {filename} | "
                f"{row['macs_m']:.1f} M | {row['blocks']} blocks"
            )
            try:
                rec = export_one(converter, net, row, out_path, role="candidate")
                print(f"    [OK] {out_path.stat().st_size / 1024:.0f} KB")
            except Exception as exc:
                failures += 1
                rec = dict(row)
                rec.update(
                    {
                        "role": "candidate",
                        "file": filename,
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                print(f"    [FAILED] {rec['error']}")
            manifest["candidates"].append(rec)
            write_manifest(manifest_path, manifest)

        anchor_filename = f"anchor_{anchor['arch_id'][:16]}.tflite"
        anchor_out = out_dir / anchor_filename
        print(
            f"[anchor] {anchor_filename} | {anchor['macs_m']:.1f} M | "
            f"{anchor['blocks']} blocks"
        )
        try:
            anchor_rec = export_one(converter, net, anchor, anchor_out, role="fixed_anchor")
            print(f"    [OK] {anchor_out.stat().st_size / 1024:.0f} KB")
        except Exception as exc:
            failures += 1
            anchor_rec = dict(anchor)
            anchor_rec.update(
                {
                    "role": "fixed_anchor",
                    "file": anchor_filename,
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            print(f"    [FAILED] {anchor_rec['error']}")
        manifest["anchor"] = anchor_rec

        ok_candidates = sum(r["status"] == "ok" for r in manifest["candidates"])
        manifest["candidate_count"] = len(manifest["candidates"])
        manifest["ok_candidate_count"] = ok_candidates
        manifest["failed_count"] = failures
        manifest["complete"] = (
            failures == 0
            and ok_candidates == args.expect
            and anchor_rec.get("status") == "ok"
        )
        write_manifest(manifest_path, manifest)

    print("")
    if args.purpose == "profiling":
        print(f"[done] exported {manifest.get('ok_count', 0)}/{args.expect} profiling models")
    else:
        print(
            f"[done] exported {manifest.get('ok_candidate_count', 0)}/{args.expect} "
            "final-validation candidates + fixed anchor"
        )
    print(f"[saved] {manifest_path}")

    if not manifest["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
