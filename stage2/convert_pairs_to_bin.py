"""
Convert the official CALFW / CPLFW releases to the verification .bin layout used by the project
(pickle of (list of encoded 112x112 images, issame list); pair i = images 2i, 2i+1; 10 folds of 600 =
300 positive then 300 negative pairs, identical to lfw.bin).

Official pair files list 3,000 positive pairs first and 3,000 negative pairs after them; fold k of the
official protocol is positive pairs [300k, 300k+300) and negative pairs [300k, 300k+300). The script
re-orders to that layout so that KFold(10, shuffle=False) reproduces the official folds.

Two alignments are produced and compared with lfw.bin:
  landmarks : 5-point similarity transform of the 250x250 original to the ArcFace 112x112 template
              (the same template as the MS1MV2 / LFW / CFP-FP / AgeDB-30 bins)
  resize    : the released 224x224 'aligned images' resized to 112x112
"""
from __future__ import annotations

import argparse
import io
import pickle
import re
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ARCFACE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                    [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float64)


def umeyama(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares similarity transform (2x3), same as skimage SimilarityTransform.estimate."""
    n = src.shape[0]
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s0, d0 = src - mu_s, dst - mu_d
    cov = d0.T @ s0 / n
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[1, 1] = -1
    R = U @ S @ Vt
    var_s = (s0 ** 2).sum() / n
    scale = (D * np.diag(S)).sum() / var_s
    t = mu_d - scale * R @ mu_s
    M = np.zeros((2, 3))
    M[:, :2] = scale * R
    M[:, 2] = t
    return M


def parse_pairs(z: zipfile.ZipFile, name: str):
    pn = f"{name}/pairs_{name.upper()}.txt"
    lines = [l.strip() for l in z.read(pn).decode().splitlines() if l.strip()]
    assert len(lines) == 12000, len(lines)
    pairs = []
    for i in range(6000):
        a, la = lines[2 * i].split()
        b, lb = lines[2 * i + 1].split()
        assert la == lb, f"label mismatch at pair {i}"
        pairs.append((a, b, int(la)))
    return pairs


def identity(fname: str) -> str:
    return re.sub(r"_\d+\.jpg$", "", fname)


def layout(pairs):
    pos = [p for p in pairs if p[2] > 0]
    neg = [p for p in pairs if p[2] == 0]
    assert len(pos) == 3000 and len(neg) == 3000, (len(pos), len(neg))
    # label semantics check: positives share an identity, negatives do not
    bad_pos = sum(identity(a) != identity(b) for a, b, _ in pos)
    bad_neg = sum(identity(a) == identity(b) for a, b, _ in neg)
    ordered = []
    for k in range(10):
        ordered += [(a, b, True) for a, b, _ in pos[300 * k:300 * (k + 1)]]
        ordered += [(a, b, False) for a, b, _ in neg[300 * k:300 * (k + 1)]]
    return ordered, bad_pos, bad_neg


def paths(name: str, fname: str):
    stem = fname[:-4]
    if name == "calfw":
        base = "calfw/images&landmarks/images&landmarks/"
        return base + "images/" + fname, base + "CA_landmarks/" + stem + "_5loc_attri.txt", "calfw/aligned images/" + fname
    return "cplfw/images/" + fname, "cplfw/CP_landmarks/" + stem + "_5loc_attri.txt", "cplfw/aligned images/" + fname


def load_rgb(z, p):
    return np.array(Image.open(io.BytesIO(z.read(p))).convert("RGB"))


def make_image(z, name, fname, mode):
    orig_p, lm_p, al_p = paths(name, fname)
    if mode == "resize":
        im = load_rgb(z, al_p)
        return cv2.resize(im, (112, 112), interpolation=cv2.INTER_AREA)
    im = load_rgb(z, orig_p)
    lm = np.array([[float(v) for v in l.split()[:2]] for l in z.read(lm_p).decode().splitlines() if l.strip()][:5])
    assert lm.shape == (5, 2), lm.shape
    M = umeyama(lm, ARCFACE)
    return cv2.warpAffine(im, M, (112, 112), flags=cv2.INTER_LINEAR, borderValue=0)


def encode(img_rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img_rgb).save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def lfw_images(path: str, n: int, seed: int = 0):
    bins, issame = pickle.load(open(path, "rb"), encoding="bytes")
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(bins), n, replace=False)
    out = []
    for i in idx:
        raw = bins[i]
        raw = raw.tobytes() if isinstance(raw, np.ndarray) else raw
        out.append(np.array(Image.open(io.BytesIO(raw)).convert("RGB")))
    return out


def mean_face(imgs):
    return np.mean([cv2.cvtColor(i, cv2.COLOR_RGB2GRAY).astype(np.float32) for i in imgs], axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--name", required=True, choices=["calfw", "cplfw"])
    ap.add_argument("--lfw-bin", required=True)
    ap.add_argument("--mode", choices=["landmarks", "resize", "compare"], default="compare")
    ap.add_argument("--out-bin", default=None)
    ap.add_argument("--check-dir", default=None)
    ap.add_argument("--n", type=int, default=600)
    a = ap.parse_args()

    z = zipfile.ZipFile(a.zip)
    pairs = parse_pairs(z, a.name)
    ordered, bad_pos, bad_neg = layout(pairs)
    print(f"[i] {a.name}: 6000 pairs, positives with different identity: {bad_pos}, negatives with same identity: {bad_neg}")

    if a.mode == "compare":
        rng = np.random.RandomState(1)
        sample = [ordered[i] for i in rng.choice(6000, a.n // 2, replace=False)]
        names = [f for p in sample for f in (p[0], p[1])]
        lfw = lfw_images(a.lfw_bin, len(names))
        mf = {"lfw": mean_face(lfw)}
        for mode in ("resize", "landmarks"):
            ims = [make_image(z, a.name, f, mode) for f in names]
            mf[mode] = mean_face(ims)
            if a.check_dir:
                Path(a.check_dir).mkdir(parents=True, exist_ok=True)
                row = np.concatenate(ims[:8], axis=1)
                Image.fromarray(row).save(Path(a.check_dir) / f"{a.name}_{mode}.png")
        if a.check_dir:
            row = np.concatenate(lfw[:8], axis=1)
            Image.fromarray(row).save(Path(a.check_dir) / "lfw_ref.png")
            for k, v in mf.items():
                Image.fromarray(np.clip(v, 0, 255).astype(np.uint8)).save(Path(a.check_dir) / f"{a.name}_mean_{k}.png")
        ref = mf["lfw"]
        for mode in ("resize", "landmarks"):
            c = np.corrcoef(ref.ravel(), mf[mode].ravel())[0, 1]
            l1 = np.abs(ref - mf[mode]).mean()
            print(f"[cmp] mean-face vs lfw.bin  mode={mode:9s} corr={c:.4f}  L1={l1:.2f}")
        return 0

    imgs = []
    for f_a, f_b, _ in ordered:
        imgs += [encode(make_image(z, a.name, f_a, a.mode)), encode(make_image(z, a.name, f_b, a.mode))]
    issame = [p[2] for p in ordered]
    with open(a.out_bin, "wb") as f:
        pickle.dump((imgs, issame), f, protocol=2)
    print(f"[saved] {a.out_bin}: {len(issame)} pairs, {sum(issame)} positive, {len(imgs)} images")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
