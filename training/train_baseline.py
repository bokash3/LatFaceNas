"""
train.py
========
Trains MobileFaceNet + ArcFace on MS1MV2 (ImageFolder version), tuned for a
single 16 GB NVIDIA GPU. Includes AMP mixed precision, LR warmup + multistep
decay, a live tqdm progress bar with key metrics, periodic LFW evaluation,
and checkpointing.

Run (after extraction completes):
    python train.py
Quick end-to-end sanity check on random data (no dataset needed, no GPU needed):
    python train.py --smoke --max-steps 5

Requires: pip install tqdm   (a plain-print fallback is used if it's missing)
On Windows the `if __name__ == "__main__"` guard is required for num_workers > 0.
"""

from __future__ import annotations
import os
import time
import argparse
from dataclasses import dataclass

import torch
import torch.nn as nn

from latfacenas.model import MobileFaceNet, ArcFaceHead, count_parameters

try:
    from tqdm import tqdm
except ImportError:
    print("[!] tqdm not installed -> run: pip install tqdm  (using plain prints for now)")
    class tqdm:  # minimal fallback so the loop still runs
        def __init__(self, iterable=None, **kw):
            self.it = iterable if iterable is not None else []
        def __iter__(self):
            return iter(self.it)
        def set_postfix(self, **kw):
            pass
        def close(self):
            pass
        @staticmethod
        def write(msg):
            print(msg)


@dataclass
class TrainConfig:
    root_dir: str = r"D:\hardware_aware_FR\archive (3)\ms1m-arcface"   # training images (folder per identity)
    bin_dir: str = r"D:\hardware_aware_FR\faces_emore"                 # lfw.bin etc.
    out_dir: str = "./checkpoints"

    embedding_size: int = 512
    batch_size: int = 512
    num_workers: int = 8

    epochs: int = 24
    lr: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 5e-4
    milestones: tuple = (10, 16, 22)   # epochs where LR drops x0.1
    warmup_steps: int = 1000

    s: float = 64.0                    # ArcFace scale
    m: float = 0.5                     # ArcFace margin

    eval_every: int = 2000             # steps between LFW evals
    max_steps: int = 0                 # 0 = run full schedule; >0 = stop early (debug)
    seed: int = 42
    smoke: bool = False                # train on random data to validate the loop


def lr_at(step: int, epoch: int, cfg: TrainConfig) -> float:
    base = cfg.lr * (0.1 ** sum(epoch >= m for m in cfg.milestones))
    if step < cfg.warmup_steps:
        base *= (step + 1) / cfg.warmup_steps
    return base


def make_amp(device):
    """Return (autocast_ctx_factory, scaler). AMP active only on CUDA."""
    use_amp = (device.type == "cuda")
    try:
        from torch.amp import autocast, GradScaler
        return (lambda: autocast("cuda", enabled=use_amp)), GradScaler("cuda", enabled=use_amp)
    except Exception:
        from torch.cuda.amp import autocast, GradScaler
        return (lambda: autocast(enabled=use_amp)), GradScaler(enabled=use_amp)


def _smoke_loader(num_classes=8, n_batches=20, batch_size=16):
    for _ in range(n_batches):
        yield torch.randn(batch_size, 3, 112, 112), torch.randint(0, num_classes, (batch_size,))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--root", type=str, default=None)
    ap.add_argument("--bins", type=str, default=None)
    args = ap.parse_args()

    cfg = TrainConfig(smoke=args.smoke, max_steps=args.max_steps)
    if args.root:
        cfg.root_dir = args.root
    if args.bins:
        cfg.bin_dir = args.bins

    torch.manual_seed(cfg.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(cfg.out_dir, exist_ok=True)
    print(f"[i] device: {device}")

    # ---- data ----
    val = None
    if cfg.smoke:
        num_classes = 8
        steps_per_epoch = 20
        cfg.warmup_steps = 5
        cfg.epochs = 1
        def loader_factory():
            return _smoke_loader(num_classes)
        print("[i] SMOKE mode: training on random data to validate the loop.")
    else:
        from latfacenas.ms1mv2_data_imagefolder import DataConfig, build_train_loader, load_bin
        dcfg = DataConfig(root_dir=cfg.root_dir, bin_dir=cfg.bin_dir,
                          batch_size=cfg.batch_size, num_workers=cfg.num_workers)
        loader, num_classes = build_train_loader(dcfg)
        steps_per_epoch = len(loader)
        def loader_factory():
            return loader
        lfw = os.path.join(cfg.bin_dir, "lfw.bin")
        if os.path.isfile(lfw):
            val = load_bin(lfw)
            print(f"[i] LFW val loaded: {len(val[1]):,} pairs")
        else:
            print("[!] lfw.bin not found - training will run without periodic LFW eval.")
        print(f"[i] images: {len(loader.dataset):,} | classes: {num_classes:,} | "
              f"steps/epoch: {steps_per_epoch:,}")

    # ---- model / head / optim ----
    model = MobileFaceNet(cfg.embedding_size).to(device)
    head = ArcFaceHead(cfg.embedding_size, num_classes, cfg.s, cfg.m).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        [{"params": model.parameters()}, {"params": head.parameters()}],
        lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay,
    )
    amp_ctx, scaler = make_amp(device)
    print(f"[i] backbone params: {count_parameters(model)/1e6:.2f} M | "
          f"head classes: {num_classes:,}")

    # ---- train ----
    step = 0
    best = 0.0
    running = None
    t0 = time.time()
    for epoch in range(cfg.epochs):
        model.train(); head.train()
        pbar = tqdm(loader_factory(), total=steps_per_epoch,
                    desc=f"Epoch {epoch + 1}/{cfg.epochs}",
                    dynamic_ncols=True, leave=True, unit="batch")
        for imgs, labels in pbar:
            lr = lr_at(step, epoch, cfg)
            for g in optimizer.param_groups:
                g["lr"] = lr

            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with amp_ctx():
                emb = model(imgs)
                logits = head(emb, labels)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            step += 1
            l = loss.item()
            running = l if running is None else 0.98 * running + 0.02 * l
            ips = (step * imgs.size(0)) / (time.time() - t0)
            pbar.set_postfix(loss=f"{l:.3f}", avg=f"{running:.3f}",
                             lr=f"{lr:.4f}", img_s=f"{ips:.0f}", LFW=f"{best * 100:.2f}")

            if val is not None and step % cfg.eval_every == 0:
                from latfacenas.ms1mv2_data_imagefolder import evaluate_verification
                acc, std = evaluate_verification(model, val[0], val[1], device)
                tqdm.write(f"  [eval] step {step}: LFW {acc * 100:.3f} +/- {std * 100:.3f}")
                if acc > best:
                    best = acc
                    torch.save({"model": model.state_dict(), "head": head.state_dict(),
                                "step": step, "acc": acc},
                               os.path.join(cfg.out_dir, "best.pt"))
                    tqdm.write(f"  [ckpt] new best LFW {acc * 100:.3f} -> best.pt")
                model.train(); head.train()

            if cfg.max_steps and step >= cfg.max_steps:
                pbar.close()
                tqdm.write(f"[i] reached max_steps={cfg.max_steps}, stopping.")
                if cfg.smoke:
                    tqdm.write("[ok] smoke test passed: forward/backward/optimizer/AMP path works.")
                return

        pbar.close()
        torch.save({"model": model.state_dict(), "head": head.state_dict(),
                    "epoch": epoch, "step": step},
                   os.path.join(cfg.out_dir, f"epoch_{epoch}.pt"))
        tqdm.write(f"[ckpt] saved epoch_{epoch}.pt")

    print(f"[done] best LFW {best * 100:.3f} | elapsed {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()