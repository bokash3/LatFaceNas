"""
train_supernet.py  (Stage 8 — train the weight-sharing supernet)
================================================================
Trains the SuperNet (from search_space.py) so that EVERY subnet in the ~10^16 space
works without retraining (the Once-for-All idea). Uses:

  - Sandwich rule: each step samples MAX + MIN + 2 random subnets, accumulates their
    losses, and updates the shared weights. MAX/MIN pin the corners; random covers
    the middle.
  - Knowledge distillation: your trained baseline (LFW 99.60%) is a frozen TEACHER.
    Subnets match the teacher's embeddings (cosine/MSE), which speeds convergence.
  - ArcFace head for the classification signal (same head family as the baseline).

START SMALL: run a smoke test first to confirm everything learns, THEN the full run.

    # smoke test (tiny subset, 1 short epoch, frequent prints) -- minutes:
    python train_supernet.py --root <ms1m_imagefolder> --bins <faces_emore> \
        --teacher checkpoints/best.pt --smoke

    # full run (3-4 days on a 16 GB GPU) -- same script, no --smoke:
    python train_supernet.py --root <ms1m_imagefolder> --bins <faces_emore> \
        --teacher checkpoints/best.pt --epochs 40

Resumable: pass --resume supernet_ckpt/last.pt to continue.
"""

from __future__ import annotations
import os
import copy
import time
import math
import random
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler

from latfacenas.model import MobileFaceNet, ArcFaceHead
from latfacenas.search_space import SuperNet, SpaceConfig
from latfacenas.ms1mv2_data_imagefolder import (DataConfig, build_train_loader,
                                     load_bin, evaluate_verification)

try:
    from tqdm import tqdm
except ImportError:
    print("[!] tqdm not installed -> run: pip install tqdm  (using plain prints for now)")
    class tqdm:  # minimal fallback so the loop still runs
        def __init__(self, iterable=None, **kw): self.iterable = iterable
        def __iter__(self): return iter(self.iterable)
        def set_postfix(self, **kw): pass
        def close(self): pass
        @staticmethod
        def write(msg): print(msg)


def _middle_arch(net):
    """A balanced subnet: mid expansion, mid kernel, ~half depth."""
    cfg = net.cfg
    em = sorted(cfg.expansions)[len(cfg.expansions) // 2]
    km = sorted(cfg.kernels)[len(cfg.kernels) // 2]
    depths = [max(cfg.min_depth, s[3] // 2) for s in cfg.stages]
    return {"depths": depths, "t": [[em] * d for d in depths], "k": [[km] * d for d in depths]}


@torch.no_grad()
def _recalibrate_bn(net, arch, loader, device, n_batches=50):
    """Reset BN running stats and recompute them for THIS subnet over a few batches."""
    for m in net.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.reset_running_stats()
            m.momentum = None
    net.train()
    seen = 0
    for imgs, _ in loader:
        net(imgs.to(device), arch)
        seen += 1
        if seen >= n_batches:
            break
    net.eval()
    return net


# --------------------------------------------------------------------------- #
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="MS1MV2 ImageFolder root")
    ap.add_argument("--bins", required=True, help="folder with lfw.bin etc.")
    ap.add_argument("--teacher", default="checkpoints/best.pt", help="trained baseline = teacher")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--embedding-size", type=int, default=512)
    ap.add_argument("--n-random", type=int, default=2, help="random subnets per step")
    ap.add_argument("--bn-recal-batches", type=int, default=30,
                    help="batches used to recalibrate BN before each epoch's honest eval")
    ap.add_argument("--distill-weight", type=float, default=0.5)
    ap.add_argument("--warmup-steps", type=int, default=500,
                    help="linear LR warmup steps (supernets need this)")
    ap.add_argument("--smoke-steps", type=int, default=200,
                    help="number of steps in --smoke mode")
    ap.add_argument("--steps-per-epoch", type=int, default=None,
                    help="cap steps per epoch (random subset each epoch via reshuffle). "
                         "Use this to control training time precisely.")
    ap.add_argument("--save-every", type=int, default=2000,
                    help="also save a checkpoint every N steps within an epoch "
                         "(limits work lost on a sudden interruption)")
    ap.add_argument("--out", default="supernet_ckpt")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--smoke", action="store_true",
                    help="tiny subset + 1 short epoch to validate the pipeline fast")
    return ap.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    print(f"[i] device: {device} | smoke={args.smoke}")

    # ---- data ----
    dcfg = DataConfig(root_dir=args.root, bin_dir=args.bins, batch_size=args.batch_size)
    train_loader, n_classes = build_train_loader(dcfg)
    print(f"[i] classes: {n_classes:,}")

    # per-epoch step cap: smoke overrides; else optional --steps-per-epoch; else full epoch
    if args.smoke:
        step_cap = args.smoke_steps
        args.warmup_steps = max(20, args.smoke_steps // 4)
    else:
        step_cap = args.steps_per_epoch  # may be None = full epoch
    epochs = 1 if args.smoke else args.epochs

    # ---- supernet (student) + ArcFace head ----
    net = SuperNet(SpaceConfig(embedding_size=args.embedding_size)).to(device)
    head = ArcFaceHead(args.embedding_size, n_classes).to(device)

    # ---- teacher (frozen baseline) ----
    teacher = MobileFaceNet(args.embedding_size).to(device).eval()
    if os.path.isfile(args.teacher):
        teacher.load_state_dict(torch.load(args.teacher, map_location=device)["model"])
        for p in teacher.parameters():
            p.requires_grad_(False)
        print(f"[i] teacher loaded from {args.teacher} (frozen)")
        use_teacher = True
    else:
        print(f"[!] teacher {args.teacher} not found -> training without distillation")
        use_teacher = False

    params = list(net.parameters()) + list(head.parameters())
    opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = GradScaler()
    rng = random.Random(0)
    global_step = 0
    base_lr = args.lr
    best_acc = 0.0

    def set_warmup_lr(gstep):
        # linear warmup: lr ramps 0 -> base_lr over warmup_steps, then scheduler takes over
        if gstep < args.warmup_steps:
            warm = base_lr * (gstep + 1) / args.warmup_steps
            for g in opt.param_groups:
                g["lr"] = warm
            return True
        return False

    start_epoch = 0
    if args.resume and os.path.isfile(args.resume):
        ck = torch.load(args.resume, map_location=device)
        net.load_state_dict(ck["net"]); head.load_state_dict(ck["head"])
        opt.load_state_dict(ck["opt"])
        global_step = ck.get("global_step", 0)
        best_acc = ck.get("best_acc", ck.get("acc") or 0.0)
        # if the saved epoch finished, resume at the next one; if interrupted mid-epoch, redo it
        start_epoch = ck["epoch"] + (1 if ck.get("completed", True) else 0)
        print(f"[i] resumed from {args.resume} at epoch {start_epoch} "
              f"(global_step {global_step}, {'completed' if ck.get('completed', True) else 'mid-epoch'})")

    def distill_loss(student_emb, teacher_emb):
        # 1 - cosine similarity (embeddings should point the same way)
        return (1 - F.cosine_similarity(student_emb, teacher_emb, dim=1)).mean()

    # wraps the supernet at a FIXED arch so evaluate_verification (which calls
    # model(x) with no arch) can score a specific subnet unchanged.
    class FixedArch(nn.Module):
        def __init__(self, supernet, arch):
            super().__init__()
            self.supernet, self.arch = supernet, arch
        def forward(self, x):
            return self.supernet(x, self.arch)

    # ---- train ----
    steps_per_epoch = step_cap if step_cap else len(train_loader)
    for epoch in range(start_epoch, epochs):
        net.train()
        t0 = time.time()
        running = 0.0
        pbar = tqdm(train_loader, total=steps_per_epoch,
                    desc=f"Epoch {epoch+1}/{epochs}", ncols=130)
        step = 0
        for imgs, labels in pbar:
            if step_cap and step >= step_cap:
                break
            imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            in_warmup = set_warmup_lr(global_step)
            global_step += 1

            with torch.no_grad():
                t_emb = teacher(imgs) if use_teacher else None

            # sandwich: MAX, MIN, + N random
            archs = [net.max_arch(), net.min_arch()] + \
                    [net.sample_arch(rng) for _ in range(args.n_random)]

            opt.zero_grad()
            total = 0.0
            for arch in archs:
                with autocast():
                    emb = net(imgs, arch)
                    logits = head(emb, labels)
                    loss = F.cross_entropy(logits, labels)
                    if use_teacher:
                        loss = loss + args.distill_weight * distill_loss(emb, t_emb)
                    loss = loss / len(archs)         # average over the sandwich
                scaler.scale(loss).backward()
                total += loss.item()
            scaler.step(opt)
            scaler.update()
            running += total

            cur_lr = opt.param_groups[0]["lr"]
            pbar.set_postfix(loss=f"{total:.3f}", avg=f"{running/(step+1):.3f}",
                             lr=f"{cur_lr:.5f}", phase="warmup" if in_warmup else "cos")
            step += 1

            # periodic in-epoch save so a sudden stop loses minutes, not hours
            if args.save_every and step % args.save_every == 0:
                torch.save({"net": net.state_dict(), "head": head.state_dict(),
                            "opt": opt.state_dict(), "epoch": epoch,
                            "global_step": global_step, "completed": False},
                           os.path.join(args.out, "last.pt"))

        pbar.close()
        if global_step >= args.warmup_steps:
            sched.step()
        dt = (time.time() - t0) / 60
        tqdm.write(f"[epoch {epoch}] avg loss {running/max(1,step):.4f} | {dt:.1f} min")

        # HONEST eval: BN-recalibrate each of MIN/MID/MAX, then test on LFW.
        # (Evaluating without BN recalibration gives falsely optimistic numbers and
        #  hides supernet degradation -- the bug that misled us before.)
        epoch_acc = None
        try:
            data, issame = load_bin(os.path.join(args.bins, "lfw.bin"), 112)
            probes = {"MIN": net.min_arch(), "MID": _middle_arch(net), "MAX": net.max_arch()}
            accs = {}
            for tag, arch in probes.items():
                tmp = copy.deepcopy(net)
                _recalibrate_bn(tmp, arch, train_loader, device,
                                n_batches=args.bn_recal_batches)
                a, _ = evaluate_verification(FixedArch(tmp, arch), data, issame,
                                             device, batch_size=256)
                accs[tag] = a * 100
                del tmp
            # the family's health = average of the three (not just MAX)
            epoch_acc = sum(accs.values()) / len(accs) / 100.0
            tqdm.write(f"[epoch {epoch}] BN-recal LFW  "
                       f"MIN {accs['MIN']:.2f} | MID {accs['MID']:.2f} | MAX {accs['MAX']:.2f}"
                       f"  (avg {epoch_acc*100:.2f})")
        except Exception as e:
            tqdm.write(f"[i] (BN-recal LFW check skipped: {e})")

        # best = highest FAMILY-AVERAGE accuracy so far (healthier than MAX-only)
        is_best = epoch_acc is not None and epoch_acc > best_acc
        if is_best:
            best_acc = epoch_acc

        ckpt = {"net": net.state_dict(), "head": head.state_dict(),
                "opt": opt.state_dict(), "epoch": epoch,
                "global_step": global_step, "completed": True,
                "acc": epoch_acc, "best_acc": best_acc}
        torch.save(ckpt, os.path.join(args.out, "last.pt"))
        # per-epoch snapshot so you can roll back to any epoch
        torch.save(ckpt, os.path.join(args.out, f"epoch_{epoch}.pt"))
        # best.pt: keep ONLY the highest MAX-subnet LFW so far (like the baseline did)
        if is_best:
            torch.save(ckpt, os.path.join(args.out, "best.pt"))
            tqdm.write(f"[epoch {epoch}] new best family-avg LFW "
                       f"{epoch_acc*100:.3f} -> best.pt")

    print(f"[done] supernet training finished. checkpoints in {args.out}/")
    if args.smoke:
        print("[smoke] If loss went DOWN and LFW > random (>60%), the pipeline works. "
              "Re-run without --smoke for the full training.")


if __name__ == "__main__":
    main()
