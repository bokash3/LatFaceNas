"""
Stage 13 — export competitors to TFLite/LiteRT for the unified phone protocol.

Run in the WSL export environment with litert-torch >= 0.9.4 (older litert-torch/ai-edge-torch
versions fail on EdgeFace; 0.9.4 converts the unmodified official model, verified numerically).

What it writes (default: results/stage13_competitors/phone_exports/<target>/):
  * one .tflite per competitor (MobileFaceNet, PocketNet x4, EdgeFace x3), converted with the same
    converter API that exported the LAT-FaceNAS subnets (litert_torch.convert);
  * the in-run controls: the fastest and the most accurate measured front member of <target>,
    COPIED byte-for-byte from the Stage-11 export (results/stage05/phone_exports/<target>/);
  * the fixed anchor, copied from the same Stage-11 export;
  * optional: the controls re-exported with the current converter (role control_newconv), which
    measures any converter-version effect (--supernet);
  * manifest.json (schema latfacenas-phone-competitor-export-v1) with SHA-256, conversion checks
    (cosine similarity TFLite vs PyTorch) and, if TensorFlow is installed, a static GPU-delegate
    compatibility report per competitor.

Usage:
    python competitors/export_competitors_phone.py --target phone_gpu \
        --pocketnet-repo /mnt/d/hardware_aware_FR/PocketNet --edgeface-repo /mnt/d/hardware_aware_FR/edgeface \
        [--supernet /mnt/d/.../epoch_7.pt] [--baseline-ckpt /mnt/d/.../best.pt] [--prebuilt-dir DIR]
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from competitors import registry as R  # noqa: E402

SCHEMA = "latfacenas-phone-competitor-export-v1"
IMG = 112


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def get_converter():
    for name in ("litert_torch", "ai_edge_torch"):
        try:
            module = __import__(name)
        except ImportError:
            continue
        version = getattr(module, "__version__", "unknown")
        print(f"[i] converter: {name} {version}")
        return module, f"{name} {version}"
    raise SystemExit("[!] litert-torch is not installed in this environment (pip install litert-torch==0.9.4)")


def interpreter(path):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        from tensorflow.lite import Interpreter
    itp = Interpreter(model_path=str(path))
    itp.allocate_tensors()
    return itp


def run_tflite(path, x_nchw: np.ndarray):
    itp = interpreter(path)
    i, o = itp.get_input_details()[0], itp.get_output_details()[0]
    x = x_nchw if tuple(i["shape"]) == x_nchw.shape else np.transpose(x_nchw, (0, 2, 3, 1))
    itp.set_tensor(i["index"], x.astype(np.float32))
    itp.invoke()
    n_ops = len(itp._get_ops_details()) if hasattr(itp, "_get_ops_details") else None
    return itp.get_tensor(o["index"]), [int(v) for v in i["shape"]], [int(v) for v in o["shape"]], n_ops


def cosine(a, b) -> float:
    a, b = np.ravel(a).astype(np.float64), np.ravel(b).astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def gpu_static_report(path):
    """TensorFlow Lite Analyzer GPU-compatibility check (static; the phone run is the evidence)."""
    try:
        import tensorflow as tf
    except ImportError:
        return None, "tensorflow not installed; static GPU report skipped"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        tf.lite.experimental.Analyzer.analyze(model_path=str(path), gpu_compatibility=True)
    txt = buf.getvalue()
    return ("Your model looks compatible with GPU delegate" in txt), txt


class FrozenSubnet(nn.Module):
    def __init__(self, net, arch):
        super().__init__()
        self.net, self.arch = net, arch

    def forward(self, x):
        return self.net(x, self.arch)


def load_stage11_export(target: str):
    exp_dir = PROJECT_ROOT / "results" / "stage05" / "phone_exports" / target
    man = json.loads((exp_dir / "manifest.json").read_text(encoding="utf-8"))
    return exp_dir, man


def load_controls(target: str):
    pareto_csv = PROJECT_ROOT / "results" / "stage06" / f"pareto_{target}.csv"
    rows = [r for r in csv.DictReader(open(pareto_csv, newline="", encoding="utf-8-sig"))
            if str(r.get("is_pareto", "True")).lower() == "true"]
    fastest = min(rows, key=lambda r: float(r["measured_latency_ms"]))
    accurate = max(rows, key=lambda r: (float(r["lfw_pct"]), -float(r["measured_latency_ms"])))
    out = [("control_fastest", fastest)]
    if accurate["arch_id"] != fastest["arch_id"]:
        out.append(("control_most_accurate", accurate))
    return out, pareto_csv


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", choices=("phone_cpu", "phone_gpu"), required=True)
    ap.add_argument("--pocketnet-repo", required=True)
    ap.add_argument("--edgeface-repo", required=True)
    ap.add_argument("--baseline-ckpt", default=None)
    ap.add_argument("--supernet", default=None, help="re-export the controls with the current converter too")
    ap.add_argument("--prebuilt-dir", default=None,
                    help="use competitor .tflite files from this folder (verified by its manifest) instead of converting")
    ap.add_argument("--competitors", nargs="*", default=R.ALL_COMPETITORS)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--allow-overwrite", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else (
        PROJECT_ROOT / "results" / "stage13_competitors" / "phone_exports" / args.target)
    if out_dir.exists() and any(out_dir.iterdir()) and not args.allow_overwrite:
        raise SystemExit(f"[!] output directory is not empty: {out_dir} (use --allow-overwrite intentionally)")
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(2025)
    x = rng.uniform(-1, 1, (1, 3, IMG, IMG)).astype(np.float32)
    candidates = []
    converter, converter_name = (None, None)
    prebuilt = None
    if args.prebuilt_dir:
        prebuilt = {e["name"]: e for e in json.loads(Path(args.prebuilt_dir, "manifest.json").read_text())["candidates"]}
        converter_name = json.loads(Path(args.prebuilt_dir, "manifest.json").read_text()).get("converter")
    else:
        converter, converter_name = get_converter()

    # ---------------------------------------------------------------- competitors
    for idx, name in enumerate(args.competitors):
        print(f"\n[*] {name}")
        torch.manual_seed(2025)
        model, note = R.build(name, args.pocketnet_repo, args.edgeface_repo, args.baseline_ckpt)
        random_init = note.startswith("random init")
        if random_init:
            R.condition_batchnorm(model)
            note += "; BatchNorm statistics conditioned on random inputs for the conversion check"
        desc = R.describe(name, model)
        fname = f"competitor_{name.replace('-', '_')}.tflite"
        dst = out_dir / fname
        if prebuilt is not None:
            src = Path(args.prebuilt_dir) / prebuilt[name]["file"]
            if sha256_file(src) != prebuilt[name]["sha256"]:
                raise SystemExit(f"[!] prebuilt hash mismatch: {src}")
            shutil.copy2(src, dst)
        else:
            edge = converter.convert(model, (torch.from_numpy(x),))
            edge.export(str(dst))
        with torch.no_grad():
            ref = model(torch.from_numpy(x))
        ref = ref[0] if isinstance(ref, (tuple, list)) else ref
        y, in_shape, out_shape, n_ops = run_tflite(dst, x)
        c = cosine(y, ref.numpy())
        if prebuilt is not None and random_init:
            # A prebuilt random-init model cannot be compared with a new random init; keep the
            # check recorded when the prebuilt file was converted.
            c = float(prebuilt[name]["cosine_tflite_vs_pytorch"])
        gpu_ok, report = gpu_static_report(dst)
        if report is not None:
            (out_dir / f"{dst.stem}_gpu_static_report.txt").write_text(report, encoding="utf-8")
        print(f"    {desc['params_m']:.3f} M params | TFLite {in_shape}->{out_shape} | ops={n_ops} | "
              f"cosine(TFLite, PyTorch)={c:.6f} | static GPU={gpu_ok}")
        if c < 0.999:
            raise SystemExit(f"[!] conversion check failed for {name}: cosine {c:.6f} < 0.999")
        candidates.append({
            "index": idx, "arch_id": f"competitor_{name.replace(' ', '_')}", "name": name, "role": "competitor",
            "file": fname, "sha256": sha256_file(dst), "size_bytes": dst.stat().st_size,
            "macs_m": desc["macs_m"], "params_m": desc["params_m"], "blocks": 0, "status": "ok",
            "weights": note, "published": desc["published"], "tflite_input_shape": in_shape,
            "tflite_output_shape": out_shape, "tflite_ops": n_ops, "cosine_tflite_vs_pytorch": round(c, 6),
            "gpu_static_compatible": gpu_ok,
        })

    # ---------------------------------------------------------------- controls + anchor (byte copies)
    exp_dir, man11 = load_stage11_export(args.target)
    by_id = {e["arch_id"]: e for e in man11["candidates"]}
    controls, pareto_csv = load_controls(args.target)
    for role, row in controls:
        e = by_id[row["arch_id"]]
        src = exp_dir / e["file"]
        if sha256_file(src) != e["sha256"]:
            raise SystemExit(f"[!] Stage-11 export hash mismatch: {src}")
        shutil.copy2(src, out_dir / e["file"])
        candidates.append({**{k: e[k] for k in ("arch_id", "file", "sha256", "size_bytes", "macs_m", "blocks", "arch")},
                           "index": len(candidates), "name": f"{role}_{e['arch_id'][:12]}", "role": role,
                           "status": "ok", "stage11_median_ms": float(row["measured_latency_ms"]),
                           "lfw_pct": float(row["lfw_pct"])})
        print(f"[i] {role}: {e['file']} (Stage-11 median {float(row['measured_latency_ms']):.4f} ms)")

    if args.supernet:
        if converter is None:
            converter, _ = get_converter()
        from latfacenas.search_space import SuperNet, SpaceConfig
        net = SuperNet(SpaceConfig()).eval()
        ck = torch.load(args.supernet, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["net"])
        for role, row in controls:
            e = by_id[row["arch_id"]]
            fname = f"newconv_{e['file']}"
            edge = converter.convert(FrozenSubnet(net, e["arch"]).eval(), (torch.from_numpy(x),))
            edge.export(str(out_dir / fname))
            candidates.append({"index": len(candidates), "arch_id": "newconv_" + e["arch_id"], "file": fname,
                               "sha256": sha256_file(out_dir / fname), "size_bytes": (out_dir / fname).stat().st_size,
                               "macs_m": e["macs_m"], "blocks": e["blocks"], "arch": e["arch"],
                               "name": f"{role}_newconv_{e['arch_id'][:12]}", "role": role.replace("control", "control_newconv"),
                               "status": "ok"})
            print(f"[i] re-exported {role} with {converter_name}: {fname}")

    anchor = dict(man11["anchor"])
    src = exp_dir / anchor["file"]
    if sha256_file(src) != anchor["sha256"]:
        raise SystemExit(f"[!] Stage-11 anchor hash mismatch: {src}")
    shutil.copy2(src, out_dir / anchor["file"])

    manifest = {
        "schema_version": SCHEMA, "purpose": "competitor_validation", "target": args.target,
        "converter": converter_name, "torch": torch.__version__, "complete": True,
        "candidate_count_expected": len(candidates), "candidates": candidates, "anchor": anchor,
        "anchor_source": man11.get("anchor_source"), "anchor_source_sha256": man11.get("anchor_source_sha256"),
        "stage11_export_manifest_sha256": sha256_file(exp_dir / "manifest.json"),
        "control_source": str(pareto_csv), "control_source_sha256": sha256_file(pareto_csv),
        "note": "Competitor latency only. Controls and anchor are byte-identical to the Stage-11 export.",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[OK] {len(candidates)} models + anchor -> {out_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
