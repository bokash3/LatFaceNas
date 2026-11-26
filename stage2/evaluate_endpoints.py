"""
Phase 3: accuracy of every finalist on the pre-specified endpoints (stage2/PROTOCOL.md §2).

Endpoints: lfw_full (continuity only), lfw_heldout (standard folds 5-10, pairs 2,401-6,000, 6 folds),
cfp_fp, agedb_30, xqlfw, calfw, cplfw (bins that are missing are skipped and recorded).
Inherited supernet weights with the canonical BN recalibration (200 batches x 128, seed 2025).

Resumable: results/stage2/endpoint_accuracy_cache.json keeps every (architecture, endpoint) result.
"""
from __future__ import annotations

import argparse
import copy
import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "search"))

import torch  # noqa: E402
import run_search as rs  # noqa: E402
from latfacenas.ms1mv2_data_imagefolder import _embed  # noqa: E402

THRESHOLDS = np.arange(-1.0, 1.0, 0.005)
MFN_ARCH = {"depths": [5, 1, 6, 1, 2],
            "t": [[2] * 5, [4], [2] * 6, [4], [2] * 2],
            "k": [[3] * 5, [3], [3] * 6, [3], [3] * 2]}


def kfold_accuracy(sims: np.ndarray, issame: np.ndarray, n_folds: int) -> float:
    """Same rule as latfacenas.ms1mv2_data_imagefolder.evaluate_verification (KFold, no shuffle)."""
    from sklearn.model_selection import KFold
    accs = []
    for tr, te in KFold(n_splits=n_folds, shuffle=False).split(sims):
        best_t, best_a = 0.0, 0.0
        for t in THRESHOLDS:
            a = np.mean((sims[tr] > t) == issame[tr])
            if a > best_a:
                best_a, best_t = a, t
        accs.append(np.mean((sims[te] > best_t) == issame[te]))
    return float(np.mean(accs)) * 100.0


def collect(front_globs, cfg):
    archs, tags = {}, {}
    for pattern in front_globs:
        for path in sorted(glob.glob(pattern)):
            doc = json.loads(Path(path).read_text(encoding="utf-8-sig"))
            for e in doc.get("pareto", []):
                a = rs.canonicalize_arch(e["arch"], cfg)
                aid = rs.architecture_id(a)
                archs[aid] = a
                tags.setdefault(aid, set()).add(Path(path).stem)
    a = rs.canonicalize_arch(MFN_ARCH, cfg)
    aid = rs.architecture_id(a)
    archs[aid] = a
    tags.setdefault(aid, set()).add("MobileFaceNet_inherited")
    return archs, tags


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fronts", nargs="+", required=True, help="glob(s) of front JSON files")
    ap.add_argument("--supernet", required=True)
    ap.add_argument("--ms1mv2", required=True)
    ap.add_argument("--bin-dir", required=True, help="folder with lfw.bin, cfp_fp.bin, agedb_30.bin, xqlfw.bin, calfw.bin, cplfw.bin")
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "stage2"))
    args = ap.parse_args()

    cfg = rs.SpaceConfig()
    archs, tags = collect(args.fronts, cfg)
    print(f"[i] unique architectures: {len(archs)}")

    bin_dir = Path(args.bin_dir)
    wanted = {"lfw": "lfw.bin", "cfp_fp": "cfp_fp.bin", "agedb_30": "agedb_30.bin",
              "xqlfw": "xqlfw.bin", "calfw": "calfw.bin", "cplfw": "cplfw.bin"}
    benches, shas = {}, {}
    for name, fn in wanted.items():
        p = bin_dir / fn
        if p.exists():
            benches[name] = rs.load_bin(str(p), 112)
            shas[name] = rs.file_sha256(p)
            print(f"[i] {name}: {len(benches[name][1])} pairs")
        else:
            print(f"[!] {name}: {p} not found -> skipped")
    if "lfw" not in benches:
        raise SystemExit("lfw.bin is required")
    endpoints = ["lfw_full", "lfw_heldout"] + [n for n in benches if n != "lfw"]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "endpoint_accuracy_cache.json"
    ck_sha = rs.file_sha256(args.supernet)
    context = {"checkpoint_sha256": ck_sha, "bin_sha256": shas, "bn_recal_batches": 200,
               "recalibration_seed": 2025, "recal_batch_size": 128, "lfw_heldout_pairs": [2400, 6000]}
    cache = {"context": context, "entries": {}}
    if cache_path.exists():
        old = json.loads(cache_path.read_text(encoding="utf-8"))
        if old.get("context", {}).get("checkpoint_sha256") != ck_sha:
            raise SystemExit("cache was built with another checkpoint; move it away first")
        for k, v in old.get("context", {}).get("bin_sha256", {}).items():
            if k in shas and shas[k] != v:
                raise SystemExit(f"{k}.bin changed since the cache was built")
        cache["entries"] = old.get("entries", {})

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = rs.SuperNet(cfg).to(dev)
    ck = torch.load(args.supernet, map_location=dev)
    net.load_state_dict(ck["net"])
    net.eval()
    loader, _ = rs.build_train_loader(rs.DataConfig(root_dir=args.ms1mv2, bin_dir=str(bin_dir), batch_size=128))

    todo = [aid for aid in archs if any(e not in cache["entries"].get(aid, {}) for e in endpoints)]
    print(f"[i] to evaluate: {len(todo)} (cached: {len(archs) - len(todo)}) on {endpoints}")
    for n, aid in enumerate(todo, 1):
        arch = archs[aid]
        model = copy.deepcopy(net)
        rs.recalibrate_bn(model, arch, loader, dev, 200, 2025)
        fixed = rs.FixedArch(model, arch)
        res = cache["entries"].setdefault(aid, {})
        for name, (data, issame) in benches.items():
            f = _embed(fixed, data, dev, 256)
            sims = np.sum(f[0::2] * f[1::2], axis=1)
            if name == "lfw":
                res["lfw_full"] = kfold_accuracy(sims, issame, 10)
                res["lfw_heldout"] = kfold_accuracy(sims[2400:6000], issame[2400:6000], 6)
            else:
                res[name] = kfold_accuracy(sims, issame, 10)
        del model, fixed
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        rs.atomic_write_json(cache_path, cache)
        print(f"  [{n}/{len(todo)}] {aid[:12]} " + " ".join(f"{k}={v:.2f}" for k, v in res.items()), flush=True)

    rows = []
    for aid, arch in archs.items():
        r = {"arch_id": aid, "macs_m": round(float(rs.subnet_macs(arch, cfg=cfg)), 6),
             "n_blocks": int(sum(arch["depths"])), "sources": ";".join(sorted(tags[aid]))}
        r.update({e: cache["entries"].get(aid, {}).get(e) for e in endpoints})
        r["arch_json"] = json.dumps(arch, separators=(",", ":"))
        rows.append(r)
    out_csv = out_dir / "endpoint_accuracy.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[saved] {out_csv} ({len(rows)} architectures)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
