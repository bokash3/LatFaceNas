"""
Table II re-run — MIN / MID / MAX subnets under two BatchNorm-recalibration budgets (50 and 200 batches)
with the canonical Stage-10 code (same checkpoint, loader, seed 2025, recalibration batch 128,
evaluation batch 256, full LFW / CFP-FP / AgeDB-30).

MIN: one block per stage, k=3, t=2        (78.4 M MACs, 5 blocks)
MID: depths (2,1,3,1,1), k=5, t=4         (the balanced probe used during supernet training)
MAX: depths (5,2,6,2,2), k=7, t=6         (17 blocks)
MFN: the MobileFaceNet baseline itself, which is a point of the search space:
     depths (5,1,6,1,2), k=3, t=(2,4,2,4,2)  (15 blocks, 221.16 M MACs) -- gives MobileFaceNet's
     accuracy with the SAME inherited supernet weights as the finalists (matched-training comparison)

Optional: --mfn-standalone <ckpt> also evaluates a separately trained MobileFaceNet checkpoint with the
same benchmark code (no BN recalibration), to measure the inherited-vs-standalone training gap.

Usage (Windows, env gpusup, from the project root):
    python accuracy/evaluate_corner_subnets.py --supernet D:/hardware_aware_FR/supernet_ckpt/epoch_7.pt \
        --ms1mv2 <MS1MV2 root> --lfw-bin <lfw.bin> --cfp-fp-bin <cfp_fp.bin> --agedb-bin <agedb_30.bin>
Writes results/stage04/corner_subnets.csv and corner_subnets.meta.json.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (PROJECT_ROOT, PROJECT_ROOT / "accuracy"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import evaluate_full_accuracy as S10  # canonical Stage-10 implementation  # noqa: E402

CORNERS = {
    "MIN": {"depths": [1, 1, 1, 1, 1], "t": [[2]] * 5, "k": [[3]] * 5},
    "MID": {"depths": [2, 1, 3, 1, 1], "t": [[4] * 2, [4], [4] * 3, [4], [4]], "k": [[5] * 2, [5], [5] * 3, [5], [5]]},
    "MAX": {"depths": [5, 2, 6, 2, 2], "t": [[6] * 5, [6] * 2, [6] * 6, [6] * 2, [6] * 2],
            "k": [[7] * 5, [7] * 2, [7] * 6, [7] * 2, [7] * 2]},
    "MFN": {"depths": [5, 1, 6, 1, 2], "t": [[2] * 5, [4], [2] * 6, [4], [2] * 2],
            "k": [[3] * 5, [3], [3] * 6, [3], [3] * 2]},
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--supernet", required=True)
    ap.add_argument("--ms1mv2", required=True)
    ap.add_argument("--lfw-bin", required=True)
    ap.add_argument("--cfp-fp-bin", required=True)
    ap.add_argument("--agedb-bin", required=True)
    ap.add_argument("--budgets", type=int, nargs="*", default=[50, 200])
    ap.add_argument("--mfn-standalone", default=None,
                    help="optional: separately trained MobileFaceNet checkpoint (state_dict or dict with net/model/state_dict)")
    ap.add_argument("--out", default=str(PROJECT_ROOT / "results" / "stage04" / "corner_subnets.csv"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = S10.SuperNet(S10.SpaceConfig()).to(device)
    ck = torch.load(args.supernet, map_location=device)
    base.load_state_dict(ck["net"])
    base.eval()
    print(f"[i] checkpoint epoch field: {ck.get('epoch', '?')} | sha256 {S10.file_sha256(args.supernet)[:12]}")

    loader, _ = S10.build_train_loader(S10.DataConfig(root_dir=args.ms1mv2,
                                                      bin_dir=str(Path(args.lfw_bin).resolve().parent),
                                                      batch_size=128))
    benches = {name: S10.load_bin(str(p), 112) for name, p in
               (("LFW", args.lfw_bin), ("CFP-FP", args.cfp_fp_bin), ("AgeDB-30", args.agedb_bin))}

    rows = []
    for name, arch in CORNERS.items():
        for budget in args.budgets:
            model = copy.deepcopy(base)
            S10.recalibrate_bn(model, arch, loader, device, budget, 2025)
            accs = {}
            for bname, (data, issame) in benches.items():
                acc, _ = S10.evaluate_verification(S10.FixedArch(model, arch), data, issame, device, batch_size=256)
                accs[bname] = round(float(acc) * 100.0, 6)
            rows.append({"subnet": name, "arch_id": S10.architecture_id(arch), "blocks": sum(arch["depths"]),
                         "macs_m": round(float(S10.subnet_macs(arch)), 3), "bn_batches": budget,
                         "lfw_pct": accs["LFW"], "cfp_fp_pct": accs["CFP-FP"], "agedb_30_pct": accs["AgeDB-30"]})
            print(f"[{name} | BN {budget:>3}] LFW {accs['LFW']:.3f} | CFP-FP {accs['CFP-FP']:.3f} | AgeDB-30 {accs['AgeDB-30']:.3f}")
            del model

    if args.mfn_standalone:
        from latfacenas.model import MobileFaceNet
        mfn = MobileFaceNet(embedding_size=512).to(device)
        ck2 = torch.load(args.mfn_standalone, map_location=device)
        sd = ck2
        if isinstance(ck2, dict):
            for key in ("net", "model", "backbone", "state_dict"):
                if key in ck2 and isinstance(ck2[key], dict):
                    sd = ck2[key]
                    break
        sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
        missing, unexpected = mfn.load_state_dict(sd, strict=False)
        if missing:
            sys.exit(f"[!] standalone MobileFaceNet checkpoint does not match the model: missing {missing[:5]}")
        mfn.eval()
        accs = {}
        for bname, (data, issame) in benches.items():
            acc, _ = S10.evaluate_verification(mfn, data, issame, device, batch_size=256)
            accs[bname] = round(float(acc) * 100.0, 6)
        rows.append({"subnet": "MFN_standalone", "arch_id": S10.architecture_id(CORNERS["MFN"]), "blocks": 15,
                     "macs_m": round(float(S10.subnet_macs(CORNERS["MFN"])), 3), "bn_batches": 0,
                     "lfw_pct": accs["LFW"], "cfp_fp_pct": accs["CFP-FP"], "agedb_30_pct": accs["AgeDB-30"]})
        print(f"[MFN standalone] LFW {accs['LFW']:.3f} | CFP-FP {accs['CFP-FP']:.3f} | AgeDB-30 {accs['AgeDB-30']:.3f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    meta = {"mfn_standalone_sha256": S10.file_sha256(args.mfn_standalone) if args.mfn_standalone else None,
            "checkpoint_sha256": S10.file_sha256(args.supernet), "checkpoint_epoch_field": ck.get("epoch"),
            "bn_seed": 2025, "recal_batch_size": 128, "eval_batch_size": 256, "budgets": args.budgets,
            "benchmarks_sha256": {k: S10.file_sha256(p) for k, p in
                                  (("LFW", args.lfw_bin), ("CFP-FP", args.cfp_fp_bin), ("AgeDB-30", args.agedb_bin))}}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
