"""
Per-pair verification scores of every evaluated architecture (exploratory; not specified in the analysis plan).

Re-runs the endpoint evaluation of stage2/evaluate_endpoints.py (inherited supernet weights, BatchNorm recalibration
with 128-image batches and seed 2025, flip-summed normalized embeddings, cosine scores) and stores the cosine score of
every pair of every benchmark, so that accuracies can be recomputed on subsets of pairs and under another
recalibration without touching the GPU again.

--bn ema         recalibration exactly as in the article (search_space.SearchableBottleneck applies BatchNorm with a
                 fixed momentum of 0.1, i.e. an exponential moving average after the reset)
--bn cumulative  the same, but every BatchNorm layer, including the sliced ones, averages all recalibration batches
                 equally (momentum 1/n at the n-th batch; what momentum=None does for nn.BatchNorm modules)
--batches        number of recalibration batches (article: 200)
--archs all      the 137 architectures of results/stage2/endpoint_accuracy.csv; corners = MIN, MID, MAX and
                 MobileFaceNet of Supplementary Table S4

Output: <out>/<bn>_<batches>/<arch_id>.npz (one float32 score vector per benchmark) and
        <out>/endpoint_accuracy_<bn>_<batches>.csv (same columns as endpoint_accuracy.csv). With --bn ema --batches 200
        the accuracies must reproduce results/stage2/endpoint_accuracy.csv; the script reports the largest difference.
Resumable (architectures with an .npz are skipped).
usage (repository root, main environment):
  python stage2/endpoint_scores.py --supernet checkpoints/epoch_7.pt --ms1mv2 <root> --bin-dir <faces_emore> --bn ema --smoke
  python stage2/endpoint_scores.py ... --bn ema
  python stage2/endpoint_scores.py ... --bn cumulative
  python stage2/endpoint_scores.py ... --bn cumulative --batches 50 --archs corners   (and --bn ema --batches 50 --archs corners)
"""
from __future__ import annotations

import argparse, contextlib, copy, csv, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "search")); sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import run_search as rs  # noqa: E402
from latfacenas.ms1mv2_data_imagefolder import _embed  # noqa: E402
from evaluate_endpoints import kfold_accuracy, MFN_ARCH  # noqa: E402

CORNERS = {
    "MIN": {"depths": [1] * 5, "t": [[2]] * 5, "k": [[3]] * 5},
    "MID": {"depths": [2, 1, 3, 1, 1], "t": [[4] * 2, [4], [4] * 3, [4], [4]], "k": [[5] * 2, [5], [5] * 3, [5], [5]]},
    "MAX": {"depths": [5, 2, 6, 2, 2], "t": [[6] * 5, [6] * 2, [6] * 6, [6] * 2, [6] * 2], "k": [[7] * 5, [7] * 2, [7] * 6, [7] * 2, [7] * 2]},
    "MobileFaceNet": MFN_ARCH,
}
WANTED = {"lfw": "lfw.bin", "cfp_fp": "cfp_fp.bin", "agedb_30": "agedb_30.bin", "xqlfw": "xqlfw.bin", "calfw": "calfw.bin", "cplfw": "cplfw.bin"}


@contextlib.contextmanager
def cumulative_batchnorm():
    """While active, every training-mode F.batch_norm call updates its running statistics with momentum 1/n, n being
    the number of calls seen so far for that buffer (keyed by storage address, so channel slices share their buffer's
    count). For nn.BatchNorm modules with momentum=None this is what PyTorch does anyway; for the sliced layers of the
    supernet it replaces the fixed momentum 0.1."""
    orig = F.batch_norm; count = {}

    def bn(input, running_mean, running_var, weight=None, bias=None, training=False, momentum=0.1, eps=1e-5):
        if training and running_mean is not None:
            k = running_mean.data_ptr(); count[k] = count.get(k, 0) + 1; momentum = 1.0 / count[k]
        return orig(input, running_mean, running_var, weight, bias, training, momentum, eps)

    F.batch_norm = bn; torch.nn.functional.batch_norm = bn
    try:
        yield count
    finally:
        F.batch_norm = orig; torch.nn.functional.batch_norm = orig


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--supernet", required=True)
    ap.add_argument("--ms1mv2", required=True)
    ap.add_argument("--bin-dir", required=True)
    ap.add_argument("--bn", choices=["ema", "cumulative"], required=True)
    ap.add_argument("--batches", type=int, default=200)
    ap.add_argument("--archs", choices=["all", "corners"], default="all")
    ap.add_argument("--out", default=str(ROOT / "results" / "stage2" / "endpoint_scores"))
    ap.add_argument("--smoke", action="store_true", help="two architectures, then stop")
    args = ap.parse_args()

    cfg = rs.SpaceConfig()
    ref_csv = ROOT / "results" / "stage2" / "endpoint_accuracy.csv"
    ref = {r["arch_id"]: r for r in csv.DictReader(open(ref_csv, encoding="utf-8"))}
    if args.archs == "all":
        archs = {a: rs.canonicalize_arch(json.loads(r["arch_json"]), cfg) for a, r in ref.items()}
    else:
        archs = {}
        for name, a in CORNERS.items():
            a = rs.canonicalize_arch(a, cfg); archs[rs.architecture_id(a)] = a
    names = {rs.architecture_id(rs.canonicalize_arch(a, cfg)): n for n, a in CORNERS.items()}
    ids = list(archs)[:2] if args.smoke else list(archs)
    sub = Path(args.out) / f"{'smoke_' if args.smoke else ''}{args.bn}_{args.batches}"; sub.mkdir(parents=True, exist_ok=True)

    benches = {}
    for name, fn in WANTED.items():
        p = Path(args.bin_dir) / fn
        if not p.exists(): raise SystemExit(f"{p} not found")
        benches[name] = rs.load_bin(str(p), 112)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = rs.SuperNet(cfg).to(dev)
    ck = torch.load(args.supernet, map_location=dev); net.load_state_dict(ck["net"]); net.eval()
    loader, _ = rs.build_train_loader(rs.DataConfig(root_dir=args.ms1mv2, bin_dir=str(args.bin_dir), batch_size=128))
    json.dump({"checkpoint_sha256": rs.file_sha256(args.supernet), "bn": args.bn, "batches": args.batches, "seed": 2025,
               "batch_size": 128, "torch": torch.__version__, "device": str(dev)}, open(sub / "context.json", "w"), indent=1)

    acc = {}
    for n, aid in enumerate(ids, 1):
        f_npz = sub / f"{aid}.npz"
        if not f_npz.exists():
            model = copy.deepcopy(net)
            if args.bn == "ema":
                rs.recalibrate_bn(model, archs[aid], loader, dev, args.batches, 2025)
            else:
                with cumulative_batchnorm() as cnt:
                    rs.recalibrate_bn(model, archs[aid], loader, dev, args.batches, 2025)
                if max(cnt.values()) != args.batches:
                    raise RuntimeError(f"cumulative BatchNorm saw {max(cnt.values())} batches, expected {args.batches}")
            fixed = rs.FixedArch(model, archs[aid]); s = {}
            for name, (data, issame) in benches.items():
                f = _embed(fixed, data, dev, 256)
                s[name] = np.sum(f[0::2] * f[1::2], axis=1).astype(np.float32)
            np.savez(f_npz, **s)
            del model, fixed
            if dev.type == "cuda": torch.cuda.empty_cache()
        s = np.load(f_npz)
        r = {"lfw_full": kfold_accuracy(s["lfw"].astype(np.float64), benches["lfw"][1], 10),
             "lfw_heldout": kfold_accuracy(s["lfw"][2400:6000].astype(np.float64), np.asarray(benches["lfw"][1])[2400:6000], 6)}
        for name in ("cfp_fp", "agedb_30", "xqlfw", "calfw", "cplfw"):
            r[name] = kfold_accuracy(s[name].astype(np.float64), benches[name][1], 10)
        acc[aid] = r
        tag = names.get(aid, aid[:12])
        print(f"  [{n}/{len(ids)}] {tag} " + " ".join(f"{k}={v:.2f}" for k, v in r.items()), flush=True)

    eps = ["lfw_full", "lfw_heldout", "cfp_fp", "agedb_30", "xqlfw", "calfw", "cplfw"]
    out_csv = sub.parent / f"{'smoke_' if args.smoke else ''}endpoint_accuracy_{args.bn}_{args.batches}{'' if args.archs == 'all' else '_corners'}.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as fo:
        w = csv.writer(fo); w.writerow(["arch_id", "name", "macs_m", "n_blocks", "sources"] + eps + ["arch_json"])
        for aid in ids:
            a = archs[aid]; rr = ref.get(aid, {})
            w.writerow([aid, names.get(aid, ""), round(float(rs.subnet_macs(a, cfg=cfg)), 6), int(sum(a["depths"])), rr.get("sources", "")]
                       + [acc[aid][e] for e in eps] + [json.dumps(a, separators=(",", ":"))])
    print(f"[saved] {out_csv}")
    common = [a for a in ids if a in ref]
    if args.bn == "ema" and args.batches == 200 and common:
        d = max(abs(acc[a][e] - float(ref[a][e])) for a in common for e in eps)
        print(f"[check] largest |difference| from results/stage2/endpoint_accuracy.csv over {len(common)} architectures: {d:.4f} points"
              + ("  (reproduced)" if d < 1e-6 else "  (NOT reproduced: check environment and data before using these scores)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
