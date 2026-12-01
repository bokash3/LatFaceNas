"""
IJB-C 1:1 verification of the stand-alone models (exploratory; stage2/PROTOCOL.md section 12(d)).

Data: the insightface IJB-C evaluation package (loose crops, 5-point landmarks with detector scores, template/media
list and template-pair labels), here the copy mirrored on Kaggle (xuanbacdao/face-ibj-c). Layout expected under
--ijbc: loose_crop/<n>.jpg, meta/ijbc_face_tid_mid.txt, meta/ijbc_name_5pts_score.txt,
meta/ijbc_template_pair_label.txt, result/*.npy (reference scores shipped with the package).

Protocol (fixed before the first model is scored; follows the insightface arcface_torch eval_ijbc.py):
  - alignment: similarity transform of the provided 5 landmarks to the ArcFace 112x112 template, cv2.warpAffine,
    border 0, BGR -> RGB, same tensor normalisation as all other endpoints (latfacenas _EVAL_TF);
  - image feature: embedding(image) + embedding(horizontal flip) (F1), no BN recalibration;
  - primary configuration N1D1F1: image features keep their norm (N1) and are multiplied by the detector score (D1);
    secondary configuration N0D0F1: image features L2-normalised, no detector score (closest to the other endpoints);
  - template feature: images of the same media are averaged, media features are summed, the template feature is
    L2-normalised; score = cosine similarity of the two template features;
  - TAR at FAR = 1e-6, 1e-5, 1e-4, 1e-3 from sklearn roc_curve (TAR at the ROC point whose FAR is nearest),
    with a binomial 95% half-width 1.96 x sqrt(TAR (1 - TAR) / N_pos).

Modes
  --check-reference : before any model is scored. Applies the ROC code to result/*.npy (the package's reference
                      scores; no model, no torch) and prints the TAR table. Pre-set expectation: the
                      MS1MV2-ResNet100-ArcFace scores give TAR@FAR=1e-4 close to the published 95.6% (ArcFace paper).
  (default)         : scores the six stand-alone networks and the MobileFaceNet teacher (last epoch).
Outputs (default mode): <standalone root>/ijbc_tar.csv and ijbc_report.txt; image features cached in --cache.

usage (from the project root):
  python stage2/evaluate_ijbc.py --ijbc "C:\\Users\\bokas\\Downloads\\archive (1)\\IJBC" --check-reference
  python stage2/evaluate_ijbc.py --ijbc "C:\\Users\\bokas\\Downloads\\archive (1)\\IJBC"
"""
from __future__ import annotations

import argparse, csv, gc, itertools, json, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FARS = (1e-6, 1e-5, 1e-4, 1e-3)
ARCFACE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                    [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)
CONFIGS = {"N1D1F1": (True, True), "N0D0F1": (False, False)}   # (keep norm, detector score); flip always on
PRIMARY_CONFIG = "N1D1F1"


# ---------------------------------------------------------------- metadata and ROC (numpy only)
def read_pairs(meta: Path):
    a = np.loadtxt(meta / "ijbc_template_pair_label.txt", dtype=np.int64)
    return a[:, 0], a[:, 1], a[:, 2].astype(bool)


def tar_table(scores: np.ndarray, label: np.ndarray) -> dict:
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(label, scores)
    npos = int(label.sum()); out = {}
    for far in FARS:
        i = int(np.argmin(np.abs(fpr - far)))
        t = float(tpr[i])
        out[far] = (t * 100, 196 * np.sqrt(t * (1 - t) / npos), float(fpr[i]))
    return out


def fmt_row(name: str, tab: dict) -> str:
    return f"  {name:44s} " + "  ".join(f"{far:.0e}: {tab[far][0]:6.2f} ±{tab[far][1]:.2f}" for far in FARS)


def check_reference(ijbc: Path) -> int:
    _, _, label = read_pairs(ijbc / "meta")
    print(f"template pairs {len(label):,} (positive {int(label.sum()):,}, negative {int((~label).sum()):,})")
    print("TAR (%) [binomial 95% half-width] from the package's reference scores:")
    for f in sorted((ijbc / "result").glob("*.npy")):
        s = np.load(f).astype(np.float64).ravel()
        assert len(s) == len(label), f"{f.name}: {len(s)} scores vs {len(label)} pairs"
        print(fmt_row(f.stem, tar_table(s, label)), flush=True)
    return 0


# ---------------------------------------------------------------- images and models (torch)
def read_images(meta: Path):
    tid = np.loadtxt(meta / "ijbc_face_tid_mid.txt", dtype=str)
    lm = np.loadtxt(meta / "ijbc_name_5pts_score.txt", dtype=str)
    assert len(tid) == len(lm) and (tid[:, 0] == lm[:, 0]).all(), "image lists disagree"
    names = lm[:, 0]
    landmarks = lm[:, 1:11].astype(np.float32).reshape(-1, 5, 2)
    faceness = lm[:, 11].astype(np.float32)
    return names, landmarks, faceness, tid[:, 1].astype(np.int64), tid[:, 2].astype(np.int64)


def umeyama(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    n = src.shape[0]
    ms, md = src.mean(0), dst.mean(0)
    sc, dc = src - ms, dst - md
    A = dc.T @ sc / n
    d = np.ones(2)
    if np.linalg.det(A) < 0:
        d[1] = -1
    U, S, Vt = np.linalg.svd(A)
    R = U @ np.diag(d) @ Vt
    scale = (S * d).sum() / sc.var(0).sum()
    M = np.zeros((2, 3), np.float32)
    M[:, :2] = scale * R
    M[:, 2] = md - scale * (R @ ms)
    return M


class IJBCImages:
    """Map-style dataset at module level (picklable for Windows DataLoader workers)."""

    def __init__(self, crop_dir: Path, names, landmarks):
        self.crop_dir, self.names, self.landmarks = crop_dir, names, landmarks
        self.tf = None

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        import cv2
        from PIL import Image
        if self.tf is None:
            sys.path.insert(0, str(ROOT))
            from latfacenas.ms1mv2_data_imagefolder import _EVAL_TF
            self.tf = _EVAL_TF
        im = cv2.imread(str(self.crop_dir / self.names[i]))
        if im is None:
            raise FileNotFoundError(self.names[i])
        im = cv2.warpAffine(im, umeyama(self.landmarks[i], ARCFACE), (112, 112), borderValue=0.0)
        return self.tf(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)))


def load_models(sa_root: Path):
    import torch
    sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
    from latfacenas.model import MobileFaceNet
    from standalone_model import StandaloneSubnet
    sel = json.loads((sa_root / "selection.json").read_text(encoding="utf-8"))
    models = []
    for s in sel["selection"]:
        ck = torch.load(sa_root / s["name"] / "final.pt", map_location="cpu", weights_only=False)
        assert ck["arch_id"] == s["arch_id"]
        m = StandaloneSubnet(s["arch"]); m.load_state_dict(ck["model"])
        models.append((s["name"], s.get("target"), s.get("role"), m))
    t = sel["mobilefacenet_teacher"]
    ck = torch.load(t["checkpoint"], map_location="cpu", weights_only=False)
    m = MobileFaceNet(512); m.load_state_dict(ck["model"])
    models.append((t["name"], "baseline", "teacher", m))
    return models


def extract(models, ds, cache: Path, batch: int, workers: int):
    """One pass over the images; every model embeds every batch. Raw flip-summed features cached per model."""
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache.mkdir(parents=True, exist_ok=True)
    todo = [(n, m) for n, _, _, m in models if not (cache / f"{n}.npy").exists()]
    if not todo:
        return
    mm = {n: np.lib.format.open_memmap(cache / f"{n}.part.npy", mode="w+", dtype=np.float32, shape=(len(ds), 512))
          for n, _ in todo}
    for _, m in todo:
        m.to(dev).eval()
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, num_workers=workers, shuffle=False, pin_memory=True)
    pos, t0 = 0, time.time()
    with torch.no_grad():
        for b in dl:
            b = b.to(dev, non_blocking=True); bf = torch.flip(b, dims=[3])
            for n, m in todo:
                mm[n][pos:pos + len(b)] = (m(b) + m(bf)).float().cpu().numpy()
            pos += len(b)
            if (pos // batch) % 50 == 0:
                print(f"  {pos:,}/{len(ds):,} images, {time.time() - t0:.0f} s", flush=True)
    for n, _ in todo:
        mm[n].flush()
    mm.clear(); gc.collect()                                   # close the memory maps before renaming (Windows)
    for n, _ in todo:
        (cache / f"{n}.part.npy").rename(cache / f"{n}.npy")
    for _, m in todo:
        m.cpu()


def template_scores(feats, faceness, templates, medias, p1, p2, keep_norm, use_det, chunk=50_000):
    """Media average, then sum over the media of a template, then L2 normalisation (insightface 1:1 protocol).
    Works in float32 chunks so that the 469,375 x 512 features need not be copied in memory."""
    keys = templates.astype(np.int64) * 10_000_000 + medias.astype(np.int64)
    ukeys, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    msum = np.zeros((len(ukeys), feats.shape[1]), np.float32)
    for a in range(0, len(keys), chunk):
        f = np.asarray(feats[a:a + chunk], dtype=np.float32)
        if not keep_norm:
            f = f / np.linalg.norm(f, axis=1, keepdims=True)
        if use_det:
            f = f * faceness[a:a + chunk, None]
        np.add.at(msum, inv[a:a + chunk], f)
    msum /= cnt[:, None]                                   # media average (a single image is its own media feature)
    ut, tinv = np.unique(ukeys // 10_000_000, return_inverse=True)
    tf = np.zeros((len(ut), feats.shape[1]), np.float64)
    np.add.at(tf, tinv, msum)                              # sum over the media of each template
    tf /= np.linalg.norm(tf, axis=1, keepdims=True)
    pos = {t: i for i, t in enumerate(ut)}
    i1 = np.fromiter((pos[t] for t in p1), np.int64, len(p1)); i2 = np.fromiter((pos[t] for t in p2), np.int64, len(p2))
    s = np.empty(len(p1))
    step = 100_000                                          # 2 x 100k x 512 float64 per step (about 0.8 GB)
    for a in range(0, len(p1), step):
        s[a:a + step] = np.einsum("ij,ij->i", tf[i1[a:a + step]], tf[i2[a:a + step]])
    return s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ijbc", required=True)
    ap.add_argument("--check-reference", action="store_true")
    ap.add_argument("--root", default=None, help="stand-alone results folder (default: results/stage2/standalone)")
    ap.add_argument("--cache", default=str(ROOT / "cache_ijbc"))
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    ijbc = Path(args.ijbc)
    if args.check_reference:
        return check_reference(ijbc)

    sa_root = Path(args.root) if args.root else next(p for p in (ROOT / "results" / "stage2" / "standalone",
                                                                    ROOT / "results" / "revision" / "standalone") if p.exists())
    names, landmarks, faceness, templates, medias = read_images(ijbc / "meta")
    p1, p2, label = read_pairs(ijbc / "meta")
    print(f"{len(names):,} images, {len(np.unique(templates)):,} templates, {len(label):,} pairs "
          f"({int(label.sum()):,} positive)")
    models = load_models(sa_root)
    extract(models, IJBCImages(ijbc / "loose_crop", names, landmarks), Path(args.cache), args.batch, args.workers)

    acc = {r["name"]: r for r in csv.DictReader((sa_root / "standalone_accuracy.csv").open(encoding="utf-8"))} \
        if (sa_root / "standalone_accuracy.csv").exists() else {}
    rows = []
    for name, target, role, _ in models:
        feats = np.load(Path(args.cache) / f"{name}.npy", mmap_mode="r")
        r = {"name": name, "target": target, "role": role}
        for cfg, (kn, det) in CONFIGS.items():
            tab = tar_table(template_scores(feats, faceness, templates, medias, p1, p2, kn, det), label)
            for far in FARS:
                r[f"{cfg}@{far:g}"], r[f"{cfg}@{far:g}_hw"], r[f"{cfg}@{far:g}_far"] = tab[far]
        rows.append(r)
        print(fmt_row(f"{name} [{PRIMARY_CONFIG}]", {f: (r[f"{PRIMARY_CONFIG}@{f:g}"], r[f"{PRIMARY_CONFIG}@{f:g}_hw"]) for f in FARS}), flush=True)

    cols = ["name", "target", "role"] + [f"{c}@{f:g}{s}" for c in CONFIGS for f in FARS for s in ("", "_hw", "_far")]
    with (sa_root / "ijbc_tar.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader()
        for r in rows:
            w.writerow({c: (f"{r[c]:.6g}" if isinstance(r[c], float) else r[c]) for c in cols})

    L = ["IJB-C 1:1 verification, stand-alone models (exploratory; stage2/PROTOCOL.md section 12(d)).",
         f"  {len(label):,} template pairs ({int(label.sum()):,} positive). TAR (%) ± binomial 95% half-width.", ""]
    for cfg in CONFIGS:
        L.append(f"== {cfg}{' (primary)' if cfg == PRIMARY_CONFIG else ''}")
        for r in rows:
            L.append(fmt_row(r["name"], {f: (r[f"{cfg}@{f:g}"], r[f"{cfg}@{f:g}_hw"]) for f in FARS}))
        L.append("  within-front ordering at TAR@FAR=1e-4 vs stand-alone mean6 accuracy (same sign?):")
        for tgt in ("pc_cuda", "phone_cpu"):
            rr = {r["role"]: r for r in rows if r["target"] == tgt}
            for x_, y_ in itertools.combinations(["fastest", "median_latency", "most_accurate"], 2):
                if x_ in rr and y_ in rr:
                    dt = rr[y_][f"{cfg}@0.0001"] - rr[x_][f"{cfg}@0.0001"]
                    da = (float(acc[rr[y_]["name"]]["standalone_mean6"]) - float(acc[rr[x_]["name"]]["standalone_mean6"])
                          if acc else float("nan"))
                    L.append(f"    {tgt:9s} {y_} - {x_}: TAR {dt:+.2f} | accuracy {da:+.2f} | same sign: {np.sign(dt) == np.sign(da)}")
        L.append("")
    (sa_root / "ijbc_report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
