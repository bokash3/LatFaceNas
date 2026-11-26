"""
Evaluate the stand-alone models on all endpoints and compare with inherited-weight accuracy
(stage2/PROTOCOL.md sections 6 and 9).

Models: results/stage2/standalone/<name>/final.pt for every selected architecture, plus the
MobileFaceNet teacher's last epoch (selection.json -> mobilefacenet_teacher.checkpoint).
Protocol: flip-augmented embeddings, cosine similarity, 10-fold threshold selection (6 folds on
LFW held-out pairs 2,401-6,000) -- identical to evaluate_endpoints.py; no BN recalibration
(stand-alone models carry their own BN statistics).

Outputs: results/stage2/standalone/standalone_accuracy.csv and standalone_report.txt
"""
from __future__ import annotations

import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from latfacenas.model import MobileFaceNet  # noqa: E402
from latfacenas.ms1mv2_data_imagefolder import _embed, load_bin  # noqa: E402
from evaluate_endpoints import kfold_accuracy, rs  # noqa: E402  (rs = search/run_search.py)
from standalone_model import MFN_ARCH, StandaloneSubnet  # noqa: E402

BINS = {"lfw": "lfw.bin", "cfp_fp": "cfp_fp.bin", "agedb_30": "agedb_30.bin",
        "xqlfw": "xqlfw.bin", "calfw": "calfw.bin", "cplfw": "cplfw.bin"}
PRIMARY = ["lfw_heldout", "cfp_fp", "agedb_30", "xqlfw", "calfw", "cplfw"]
ALL = ["lfw_full"] + PRIMARY


def kendall(x, y):
    c = d = 0
    for i, j in itertools.combinations(range(len(x)), 2):
        s = (x[i] - x[j]) * (y[i] - y[j]); c += s > 0; d += s < 0
    return (c - d) / (c + d) if c + d else float("nan")


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--bins", default=r"D:\hardware_aware_FR\faces_emore")
    ap.add_argument("--root", default=str(ROOT / "results" / "stage2" / "standalone"))
    args = ap.parse_args()
    root = Path(args.root)
    sel = json.loads((root / "selection.json").read_text(encoding="utf-8"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    models = []
    for s in sel["selection"]:
        p = root / s["name"] / "final.pt"
        if not p.exists():
            print(f"[!] {s['name']}: final.pt missing -> skipped"); continue
        ck = torch.load(p, map_location="cpu", weights_only=False)
        assert ck["arch_id"] == s["arch_id"]
        m = StandaloneSubnet(s["arch"]); m.load_state_dict(ck["model"])
        models.append((s["name"], s["arch_id"], s.get("target"), s.get("role"), m))
    t = sel["mobilefacenet_teacher"]
    ck = torch.load(t["checkpoint"], map_location="cpu", weights_only=False)
    m = MobileFaceNet(512); m.load_state_dict(ck["model"])
    mfn_id = rs.architecture_id(rs.canonicalize_arch(MFN_ARCH, rs.SpaceConfig()))  # same id as in endpoint_accuracy.csv
    models.append((t["name"], mfn_id, "baseline", "teacher", m))

    data = {k: load_bin(str(Path(args.bins) / v)) for k, v in BINS.items() if (Path(args.bins) / v).exists()}
    rows = []
    for name, aid, target, role, m in models:
        m = m.to(dev).eval()
        r = {"name": name, "arch_id": aid, "target": target, "role": role}
        for k, (x, issame) in data.items():
            f = _embed(m, x, dev, 256)
            sims = np.sum(f[0::2] * f[1::2], axis=1)
            if k == "lfw":
                r["lfw_full"] = kfold_accuracy(sims, issame, 10)
                r["lfw_heldout"] = kfold_accuracy(sims[2400:6000], issame[2400:6000], 6)
            else:
                r[k] = kfold_accuracy(sims, issame, 10)
        r["mean6"] = float(np.mean([r[e] for e in PRIMARY]))
        rows.append(r); m.cpu()
        print(f"  {name:24s} " + " ".join(f"{e}={r[e]:.2f}" for e in ALL), flush=True)

    inh = {r["arch_id"]: r for r in csv.DictReader((ROOT / "results" / "stage2" / "endpoint_accuracy.csv").open(encoding="utf-8"))}
    with (root / "standalone_accuracy.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "arch_id", "target", "role"] + [f"standalone_{e}" for e in ALL + ["mean6"]] + [f"inherited_{e}" for e in ALL + ["mean6"]])
        for r in rows:
            ih = inh.get(r["arch_id"], {})
            ih_m6 = np.mean([float(ih[e]) for e in PRIMARY]) if ih else float("nan")
            w.writerow([r["name"], r["arch_id"], r["target"], r["role"]] + [f"{r[e]:.4f}" for e in ALL + ["mean6"]]
                       + [ih.get(e, "") for e in ALL] + [f"{ih_m6:.4f}"])

    lines = ["Stand-alone vs inherited-weight accuracy (Kendall tau over the evaluated models)"]
    for e in ALL + ["mean6"]:
        pairs = [(r[e], float(inh[r["arch_id"]][e]) if e != "mean6" else np.mean([float(inh[r["arch_id"]][p]) for p in PRIMARY]))
                 for r in rows if r["arch_id"] in inh]
        lines.append(f"  {e:12s} n={len(pairs)}  tau={kendall([a for a, _ in pairs], [b for _, b in pairs]):+.3f}")
    lines.append("\nOrdering inside each measured front (fastest < median < most accurate), stand-alone mean6 vs inherited mean6:")
    for tgt in ("pc_cuda", "phone_cpu"):
        rr = {r["role"]: r for r in rows if r["target"] == tgt}
        if len(rr) == 3:
            for a, b in itertools.combinations(["fastest", "median_latency", "most_accurate"], 2):
                sa = rr[b]["mean6"] - rr[a]["mean6"]
                ia = np.mean([float(inh[rr[b]["arch_id"]][p]) for p in PRIMARY]) - np.mean([float(inh[rr[a]["arch_id"]][p]) for p in PRIMARY])
                lines.append(f"  {tgt:9s} {b} - {a}: stand-alone {sa:+.2f} | inherited {ia:+.2f} | same sign: {np.sign(sa) == np.sign(ia)}")
    (root / "standalone_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
