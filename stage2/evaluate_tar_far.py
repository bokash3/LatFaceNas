"""
Verification at fixed false-accept rates for the stand-alone models (exploratory; stage2/PROTOCOL.md section 12).

Same models, data and embeddings as evaluate_standalone.py (flip-augmented, L2-normalized, cosine similarity,
no BN recalibration). For every verification set: TAR at FAR = 1e-3 and 1e-2, where the threshold is set on the
set's own negative pairs so that at most k = floor(FAR x N_neg) negatives are accepted (score strictly above the
threshold). With 3,000-3,500 negatives per set, k = 3 at FAR = 1e-3; FAR = 1e-4 would allow no false accept at all
and is therefore not reported. LFW is reported on the held-out pairs 2,401-6,000 (1,800 negatives, k = 1, effective
FAR 5.6e-4, as for the accuracy endpoint) and, for continuity, on all 6,000 pairs.
95% intervals: 1,000 bootstrap resamples of positive and negative pairs separately (seed 2025).

Outputs: results/stage2/standalone/tar_far.csv and tar_far_report.txt
usage (from the repository root): python stage2/evaluate_tar_far.py [--bins D:\\hardware_aware_FR\\faces_emore]
"""
from __future__ import annotations

import argparse, csv, itertools, json, sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from latfacenas.model import MobileFaceNet  # noqa: E402
from latfacenas.ms1mv2_data_imagefolder import _embed, load_bin  # noqa: E402
from standalone_model import StandaloneSubnet  # noqa: E402

BINS = {"lfw": "lfw.bin", "cfp_fp": "cfp_fp.bin", "agedb_30": "agedb_30.bin",
        "xqlfw": "xqlfw.bin", "calfw": "calfw.bin", "cplfw": "cplfw.bin"}
PRIMARY = ["lfw_heldout", "cfp_fp", "agedb_30", "xqlfw", "calfw", "cplfw"]
SETS = PRIMARY + ["lfw_full"]
FARS = (1e-3, 1e-2)


def tar_at_far(sims, issame, far):
    neg = np.sort(sims[~issame])[::-1]; pos = sims[issame]
    k = int(np.floor(far * len(neg)))
    thr = neg[k] if k < len(neg) else -np.inf
    return float(np.mean(pos > thr) * 100), k, len(neg)


def boot(sims, issame, far, rng, B=1000):
    pos, neg = sims[issame], sims[~issame]; out = []
    for _ in range(B):
        p = pos[rng.integers(0, len(pos), len(pos))]; n = neg[rng.integers(0, len(neg), len(neg))]
        s = np.concatenate([p, n]); m = np.concatenate([np.ones(len(p), bool), np.zeros(len(n), bool)])
        out.append(tar_at_far(s, m, far)[0])
    return np.percentile(out, [2.5, 97.5])


def kendall(x, y):
    c = d = 0
    for i, j in itertools.combinations(range(len(x)), 2):
        s = (x[i] - x[j]) * (y[i] - y[j]); c += s > 0; d += s < 0
    return (c - d) / (c + d) if c + d else float("nan")


def main() -> int:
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
        models.append((s["name"], s.get("target"), s.get("role"), m))
    t = sel["mobilefacenet_teacher"]
    ck = torch.load(t["checkpoint"], map_location="cpu", weights_only=False)
    m = MobileFaceNet(512); m.load_state_dict(ck["model"])
    models.append((t["name"], "baseline", "teacher", m))

    data = {}
    for k, v in BINS.items():
        f = Path(args.bins) / v
        if not f.exists(): raise SystemExit(f"missing {f}")
        data[k] = load_bin(str(f))
    acc = {r["name"]: r for r in csv.DictReader((root / "standalone_accuracy.csv").open(encoding="utf-8"))} \
        if (root / "standalone_accuracy.csv").exists() else {}

    rows = []
    for name, target, role, m in models:
        m = m.to(dev).eval(); rng = np.random.default_rng(2025)
        r = {"name": name, "target": target, "role": role}
        for k, (x, issame) in data.items():
            with torch.no_grad():
                f = _embed(m, x, dev, 256)
            sims = np.sum(f[0::2] * f[1::2], axis=1); iss = np.asarray(issame, bool)
            parts = {"lfw_full": (sims, iss), "lfw_heldout": (sims[2400:6000], iss[2400:6000])} if k == "lfw" else {k: (sims, iss)}
            for name_s, (s_, i_) in parts.items():
                for far in FARS:
                    v, kk, nneg = tar_at_far(s_, i_, far); lo, hi = boot(s_, i_, far, rng)
                    tag = f"{name_s}@{far:g}"
                    r[tag] = v; r[tag + "_lo"] = lo; r[tag + "_hi"] = hi; r[tag + "_k"] = kk; r[tag + "_nneg"] = nneg
        for far in FARS:
            r[f"mean6@{far:g}"] = float(np.mean([r[f"{e}@{far:g}"] for e in PRIMARY]))
        rows.append(r); m.cpu()
        print(f"  {name:24s} " + " ".join(f"{e}={r[e + '@0.001']:.2f}" for e in PRIMARY) + f" | mean6@1e-3={r['mean6@0.001']:.2f}", flush=True)

    cols = ["name", "target", "role"] + [f"{e}@{far:g}{suf}" for far in FARS for e in SETS for suf in ("", "_lo", "_hi", "_k", "_nneg")] + [f"mean6@{far:g}" for far in FARS]
    with (root / "tar_far.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader()
        for r in rows: w.writerow({c: (f"{r[c]:.4f}" if isinstance(r[c], float) else r[c]) for c in cols})

    L = ["TAR at fixed FAR, stand-alone models (exploratory). Threshold from each set's own negatives; k = allowed false accepts.",
         "  sets and k at FAR 1e-3: " + ", ".join(f"{e} k={rows[0][e + '@0.001_k']}/{rows[0][e + '@0.001_nneg']}" for e in SETS), ""]
    for far in FARS:
        L.append(f"== TAR (%) at FAR = {far:g} [95% CI]")
        for r in rows:
            L.append(f"  {r['name']:24s} " + "  ".join(f"{e} {r[f'{e}@{far:g}']:.2f} [{r[f'{e}@{far:g}_lo']:.1f}, {r[f'{e}@{far:g}_hi']:.1f}]" for e in PRIMARY)
                     + f"  | mean6 {r[f'mean6@{far:g}']:.2f}")
        if acc:
            a = [float(acc[r["name"]]["standalone_mean6"]) for r in rows if r["name"] in acc]
            b = [r[f"mean6@{far:g}"] for r in rows if r["name"] in acc]
            L.append(f"  Kendall tau between mean6 accuracy and mean6 TAR over {len(a)} models: {kendall(a, b):+.3f}")
        L.append("  within-front ordering (mean6 TAR vs mean6 accuracy, same sign?):")
        for tgt in ("pc_cuda", "phone_cpu"):
            rr = {r["role"]: r for r in rows if r["target"] == tgt}
            for x_, y_ in itertools.combinations(["fastest", "median_latency", "most_accurate"], 2):
                if x_ in rr and y_ in rr:
                    dt = rr[y_][f"mean6@{far:g}"] - rr[x_][f"mean6@{far:g}"]
                    da = float(acc[rr[y_]["name"]]["standalone_mean6"]) - float(acc[rr[x_]["name"]]["standalone_mean6"]) if acc else float("nan")
                    L.append(f"    {tgt:9s} {y_} - {x_}: TAR {dt:+.2f} | accuracy {da:+.2f} | same sign: {np.sign(dt) == np.sign(da)}")
        L.append("")
    (root / "tar_far_report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
