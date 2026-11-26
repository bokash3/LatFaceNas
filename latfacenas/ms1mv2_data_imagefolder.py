"""
ms1mv2_data_imagefolder.py
==========================
Use this when you downloaded the UNPACKED MS1MV2 (a folder of images organized
into one sub-folder per identity) instead of the packed train.rec/train.idx.

Expected layout (torchvision ImageFolder format)
------------------------------------------------
    <root_dir>/
        0/        <- identity 0
            a.jpg
            b.jpg
        1/        <- identity 1
            c.jpg
        ...
        85741/
            ...

`root_dir` must point at the folder that DIRECTLY contains the per-identity
sub-folders. The sub-folder NAME is the identity; ImageFolder turns each into a
0..N-1 label automatically. This produces exactly the same (image_tensor, label)
output as the .rec loaders, with the same [-1, 1] normalization.

When to prefer the packed .rec instead
--------------------------------------
ImageFolder reads ~5.8M tiny files; on Windows/NTFS the initial index scan and
random reads can be slower than the single packed train.rec. It works fine — just
expect a slower first epoch start. If I/O becomes the bottleneck, switch back to
the packed format with ms1mv2_data_nomxnet.py.

Validation sets
---------------
The lfw.bin / cfp_fp.bin / agedb_30.bin verification files are usually NOT in the
images-only download. Grab them separately (they are small, a few MB each) and
point `bin_dir` at them; load_bin / evaluate_verification below are unchanged.

Dependencies
------------
    pip install torch torchvision numpy pillow scikit-learn
"""

from __future__ import annotations

import io
import os
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms, datasets


@dataclass
class DataConfig:
    root_dir: str = r"archive (3)\\ms1m-arcface"     # folder that DIRECTLY contains per-identity subfolders
    bin_dir: str = r"faces_emore"      # where lfw.bin etc. live (if you have them)
    image_size: int = 112
    batch_size: int = 256               # 128 for a heavier supernet
    num_workers: int = 8                # i9: 8 is a good start
    prefetch_factor: int = 4
    pin_memory: bool = True
    persistent_workers: bool = True
    drop_last: bool = True
    seed: int = 42


_NORMALIZE = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # -> [-1, 1]
_TRAIN_TF = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    _NORMALIZE,
])
_EVAL_TF = transforms.Compose([transforms.ToTensor(), _NORMALIZE])


def build_train_loader(cfg: DataConfig) -> Tuple[DataLoader, int]:
    """Returns (loader, num_classes). num_classes = number of identity sub-folders."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    if not os.path.isdir(cfg.root_dir):
        raise FileNotFoundError(f"root_dir does not exist: {cfg.root_dir}")

    # ImageFolder scans subfolders; each subfolder name becomes a class label.
    ds = datasets.ImageFolder(root=cfg.root_dir, transform=_TRAIN_TF)
    if len(ds.classes) <= 1:
        raise RuntimeError(
            f"Found {len(ds.classes)} class folder(s) under {cfg.root_dir}. "
            "The images must be organized as one sub-folder per identity. "
            "If you have a flat pile of images with no per-person folders, that "
            "version has no identity labels and cannot train a recognizer."
        )

    loader = DataLoader(
        ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        drop_last=cfg.drop_last,
        persistent_workers=cfg.persistent_workers and cfg.num_workers > 0,
        prefetch_factor=cfg.prefetch_factor if cfg.num_workers > 0 else None,
    )
    return loader, len(ds.classes)


# --- Validation: same as the .rec loaders (needs the .bin files separately) --- #
def load_bin(path: str, image_size: int = 112) -> Tuple[torch.Tensor, np.ndarray]:
    import pickle
    with open(path, "rb") as f:
        bins, issame_list = pickle.load(f, encoding="bytes")
    n = len(issame_list)
    data = torch.empty((n * 2, 3, image_size, image_size), dtype=torch.float32)
    for i in range(n * 2):
        raw = bins[i]
        if isinstance(raw, np.ndarray):
            raw = raw.tobytes()
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        if img.size != (image_size, image_size):
            img = img.resize((image_size, image_size), Image.BILINEAR)
        data[i] = _EVAL_TF(img)
    return data, np.array(issame_list, dtype=bool)


@torch.no_grad()
def _embed(model, data, device, batch_size=256, use_flip=True):
    model.eval()
    out = []
    for s in range(0, data.size(0), batch_size):
        b = data[s:s + batch_size].to(device, non_blocking=True)
        e = model(b)
        if use_flip:
            e = e + model(torch.flip(b, dims=[3]))
        out.append(e.float().cpu())
    f = torch.cat(out).numpy()
    f /= (np.linalg.norm(f, axis=1, keepdims=True) + 1e-10)
    return f


def evaluate_verification(model, data, issame, device, n_folds=10, batch_size=256):
    from sklearn.model_selection import KFold
    feats = _embed(model, data, device, batch_size)
    sims = np.sum(feats[0::2] * feats[1::2], axis=1)
    thresholds = np.arange(-1.0, 1.0, 0.005)
    accs = []
    for tr, te in KFold(n_splits=n_folds, shuffle=False).split(sims):
        best_t, best_a = 0.0, 0.0
        for t in thresholds:
            a = np.mean((sims[tr] > t) == issame[tr])
            if a > best_a:
                best_a, best_t = a, t
        accs.append(np.mean((sims[te] > best_t) == issame[te]))
    return float(np.mean(accs)), float(np.std(accs))


if __name__ == "__main__":
    from latfacenas.paths import MS1M_ROOT, FACES_EMORE
    cfg = DataConfig(
        root_dir=str(MS1M_ROOT),    # training images (one folder per identity)
        bin_dir=str(FACES_EMORE),   # verification .bin files (lfw / cfp_fp / agedb_30)
    )
    loader, num_classes = build_train_loader(cfg)
    print(f"[i] train images : {len(loader.dataset):,}")
    print(f"[i] num_classes  : {num_classes:,}   (MS1MV2 expects ~85,742)")
    imgs, labels = next(iter(loader))
    print(f"[i] batch tensor : {tuple(imgs.shape)}  pixel range [{imgs.min():.3f}, {imgs.max():.3f}]")
    print(f"[i] label range  : [{int(labels.min())}, {int(labels.max())}]")
    lfw = os.path.join(cfg.bin_dir, "lfw.bin")
    if os.path.isfile(lfw):
        data, issame = load_bin(lfw, cfg.image_size)
        print(f"[i] lfw.bin      : {len(issame):,} pairs ({int(issame.sum()):,} genuine)")
    else:
        print("[!] lfw.bin not found - download the verification .bin files separately for evaluation.")
    print("[ok] ImageFolder pipeline ready.")
