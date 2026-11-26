"""
Stage 13 — competitors on PC-CPU / PC-CUDA under the UNCHANGED Stage-11 protocol.

This wrapper does not re-implement any timing logic. It imports measurement/pc/benchmark_pc.py and
only teaches it to execute non-supernet models:

  * the candidate pool = all competitors + in-run controls (the fastest and the most accurate
    measured front member of the same target, taken from results/stage06/pareto_<target>.csv);
  * the fixed anchor (5776f7f6..., from frozen/diverse_archs.json) is used exactly as in Stage 11;
  * burn-in, randomized round-robin order, adaptive iterations, cooling, CUDA preconditioning,
    readiness gate, CUDA-event timing, anchors, bootstrap and provenance are the original code.

Speed-ups for the paper must be computed against the in-run control (same session), not against
the Stage-11 numbers. build_competitor_table.py does this.

Usage (from the project root; the runner run/13a_*.ps1 passes the protocol values):
    python measurement/pc/benchmark_pc_competitors.py --target pc_cpu \
        --pocketnet-repo D:/hardware_aware_FR/PocketNet --edgeface-repo D:/hardware_aware_FR/edgeface \
        -- --supernet checkpoints/epoch_7.pt --device cpu --out-dir results/stage13_competitors/pc_cpu ...
Everything after "--" is passed unchanged to benchmark_pc.py (except --archs/--expect-n, which are set here).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for p in (PROJECT_ROOT, PROJECT_ROOT / "measurement" / "pc"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import benchmark_pc as bp  # noqa: E402  (the canonical Stage-11 implementation)
from competitors import registry as R  # noqa: E402

TARGETS = {"pc_cpu": ("PC-CPU", "cpu"), "pc_cuda": ("PC-CUDA", "cuda")}
_ORIG_ARCH_ID = bp.architecture_id
_ORIG_MACS = bp.subnet_macs
_ORIG_SUPERNET = bp.SuperNet
_CFG = {}


def competitor_id(name: str) -> str:
    return "competitor_" + name.replace(" ", "_")


def patched_architecture_id(arch):
    if isinstance(arch, dict) and "competitor" in arch:
        return competitor_id(arch["competitor"])
    return _ORIG_ARCH_ID(arch)


def patched_subnet_macs(arch):
    if isinstance(arch, dict) and "competitor" in arch:
        return float(arch["macs_m"])
    return _ORIG_MACS(arch)


def _key(name: str) -> str:
    return name.replace("-", "_").replace(".", "_")


class Dispatcher(nn.Module):
    """Holds the supernet (for anchor/controls) and every competitor; routes by the arch dict."""

    def __init__(self, cfg):
        super().__init__()
        self.supernet = _ORIG_SUPERNET(cfg)
        self.competitors = nn.ModuleDict()
        for name in _CFG["competitors"]:
            model, _ = R.build(name, _CFG["pocketnet_repo"], _CFG["edgeface_repo"], _CFG["baseline_ckpt"])
            self.competitors[_key(name)] = model.eval()

    def load_state_dict(self, state, strict=True):  # supernet weights only
        return self.supernet.load_state_dict(state, strict=strict)

    def forward(self, x, arch):
        if "competitor" in arch:
            return self.competitors[_key(arch["competitor"])](x)
        return self.supernet(x, arch)


def git_commit(repo: str | None):
    if not repo:
        return None
    try:
        return subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_controls(target: str):
    """Fastest and most accurate measured front member of this target (Stage 06 + Stage 03 archs)."""
    pareto_csv = PROJECT_ROOT / "results" / "stage06" / f"pareto_{target}.csv"
    front_json = PROJECT_ROOT / "results" / "stage03" / f"{target}.json"
    rows = [r for r in csv.DictReader(open(pareto_csv, newline="", encoding="utf-8-sig"))
            if str(r.get("is_pareto", "True")).lower() == "true"]
    if not rows:
        raise SystemExit(f"[!] no measured front rows in {pareto_csv}")
    fastest = min(rows, key=lambda r: float(r["measured_latency_ms"]))
    accurate = max(rows, key=lambda r: (float(r["lfw_pct"]), -float(r["measured_latency_ms"])))
    archs = {e["arch_id"]: e for e in json.load(open(front_json, encoding="utf-8"))["pareto"]}
    out = []
    for role, r in (("control_fastest", fastest), ("control_most_accurate", accurate)):
        if out and r["arch_id"] == out[0]["arch_id_full"]:
            continue
        e = archs[r["arch_id"]]
        out.append({"name": f"{role}_{r['arch_id'][:12]}", "role": role, "arch": e["arch"],
                    "arch_id_full": r["arch_id"],
                    "macs_m": float(e["macs_m"]), "stage11_median_ms": float(r["measured_latency_ms"]),
                    "lfw_pct": float(r["lfw_pct"])})
    return out, str(pareto_csv), sha256_file(pareto_csv)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", choices=sorted(TARGETS), required=True)
    ap.add_argument("--pocketnet-repo", required=True)
    ap.add_argument("--edgeface-repo", required=True)
    ap.add_argument("--baseline-ckpt", default=None, help="MobileFaceNet baseline checkpoint (optional)")
    ap.add_argument("--competitors", nargs="*", default=R.ALL_COMPETITORS)
    ap.add_argument("--pool-out", default=None, help="where to write the generated pool JSON")
    ap.add_argument("--build-only", action="store_true", help="write pool + competitor metadata, then stop")
    args, passthrough = ap.parse_known_args()
    if passthrough and passthrough[0] == "--":
        passthrough = passthrough[1:]
    for flag in ("--archs", "--expect-n"):
        if flag in passthrough:
            raise SystemExit(f"[!] {flag} is set by this wrapper; remove it from the pass-through arguments")

    _CFG.update(competitors=args.competitors, pocketnet_repo=args.pocketnet_repo,
                edgeface_repo=args.edgeface_repo, baseline_ckpt=args.baseline_ckpt)

    # --- competitor metadata (params, conv/linear MACs, published accuracy)
    meta, pool = [], []
    for name in args.competitors:
        model, note = R.build(name, args.pocketnet_repo, args.edgeface_repo, args.baseline_ckpt)
        d = R.describe(name, model)
        d.update(role="competitor", arch_id=competitor_id(name), weights=note)
        meta.append(d)
        pool.append({"name": name, "macs_m": d["macs_m"],
                     "arch": {"competitor": name, "macs_m": d["macs_m"], "depths": [0, 0, 0, 0, 0]}})
        print(f"[i] {name:15s} {d['params_m']:.3f} M params | {d['macs_m']:.1f} M conv/linear MACs | {note}")

    controls, pareto_path, pareto_sha = load_controls(args.target)
    for c in controls:
        pool.append({"name": c["name"], "macs_m": c["macs_m"], "arch": c["arch"]})
        meta.append({"name": c["name"], "role": c["role"], "arch_id": _ORIG_ARCH_ID(c["arch"]),
                     "macs_m": c["macs_m"], "stage11_median_ms": c["stage11_median_ms"], "lfw_pct": c["lfw_pct"]})
        print(f"[i] {c['role']:22s} {c['name']} | Stage-11 median {c['stage11_median_ms']:.3f} ms | LFW {c['lfw_pct']:.2f}")

    out_dir = None
    if "--out-dir" in passthrough:
        out_dir = Path(passthrough[passthrough.index("--out-dir") + 1])
    pool_out = Path(args.pool_out) if args.pool_out else (
        (out_dir.parent if out_dir else PROJECT_ROOT / "results" / "stage13_competitors") / f"pool_{args.target}.json")
    pool_out.parent.mkdir(parents=True, exist_ok=True)
    pool_out.write_text(json.dumps({"pareto": pool}, indent=1), encoding="utf-8")
    info = {
        "stage": "13-competitors-pc", "target": TARGETS[args.target][0],
        "protocol": "unchanged Stage-11 benchmark_pc.py (latfacenas-final-hardware-validation-v1.0)",
        "pool_json": str(pool_out), "pool_sha256": sha256_file(pool_out),
        "control_source": pareto_path, "control_source_sha256": pareto_sha,
        "pocketnet_repo": args.pocketnet_repo, "pocketnet_commit": git_commit(args.pocketnet_repo),
        "edgeface_repo": args.edgeface_repo, "edgeface_commit": git_commit(args.edgeface_repo),
        "baseline_ckpt": args.baseline_ckpt, "torch": torch.__version__,
        "entries": meta,
    }
    info_path = pool_out.with_name(f"competitors_{args.target}.json")
    info_path.write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(f"[saved] {pool_out}\n[saved] {info_path}")
    if args.build_only:
        return

    # --- run the canonical benchmark with the three minimal patches
    bp.architecture_id = patched_architecture_id
    bp.subnet_macs = patched_subnet_macs
    bp.SuperNet = Dispatcher
    sys.argv = [bp.__file__, "--archs", str(pool_out), "--expect-n", str(len(pool)), *passthrough]
    bp.main()


if __name__ == "__main__":
    main()
