"""
Stand-alone retraining of one selected architecture (stage2/PROTOCOL.md sections 6 and 9).

Recipe = the stand-alone teacher (hardware_aware_FR/training/train_baseline.py), unchanged:
  MS1MV2 ImageFolder, random horizontal flip, [-1,1] normalisation; ArcFace s=64, m=0.5 (same head class);
  SGD momentum 0.9, weight decay 5e-4 on all parameters; batch 512; lr 0.1, linear warm-up 1,000 steps,
  x0.1 at epochs 10, 16, 22; 24 epochs; AMP on CUDA; cudnn.benchmark; seed 42; same weight initialisation.
Corrections relative to the teacher script (documented in stage2/PROTOCOL.md section 9):
  1. No checkpoint selection on LFW: the reported model is the LAST epoch (final.pt). LFW is evaluated every
     --monitor-every steps for monitoring only (logged, never used to choose anything).
  2. Crash-safe resume: last.pt (atomic, kept with one backup) every --save-every steps and at every epoch end,
     holding model, head, optimizer, GradScaler, epoch, position in the epoch and RNG states. Each epoch's
     sample order is a fixed permutation (seed, epoch), so a resumed run sees exactly the same batches.
  3. Exact-size network (StandaloneSubnet), checked against the supernet slicing before training.
  4. --accum N: gradient accumulation keeping the effective batch at 512 (protocol section 11: default N=2 for all
     six models, i.e. micro-batch 256; BN then sees 512/N samples per forward -- the only change to the recipe).

Smoke test (--smoke-steps K): equivalence check, parameter count, K optimizer steps on real data at the
real batch size, peak GPU memory, throughput and estimated duration -> <out>/smoke.json. No checkpoint.

usage:
  python stage2/train_standalone.py --name pc_cuda_fastest --smoke-steps 60
  python stage2/train_standalone.py --name pc_cuda_fastest          (train / resume automatically)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import BatchSampler, DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from latfacenas.model import ArcFaceHead  # noqa: E402
from latfacenas.ms1mv2_data_imagefolder import DataConfig, build_train_loader, evaluate_verification, load_bin  # noqa: E402
from standalone_model import StandaloneSubnet, check_equivalence, check_mobilefacenet, n_params  # noqa: E402

RECIPE = dict(embedding_size=512, batch_size=512, epochs=24, lr=0.1, momentum=0.9, weight_decay=5e-4,
              milestones=(10, 16, 22), warmup_steps=1000, s=64.0, m=0.5, seed=42)


def lr_at(step: int, epoch: int) -> float:
    base = RECIPE["lr"] * (0.1 ** sum(epoch >= m for m in RECIPE["milestones"]))
    if step < RECIPE["warmup_steps"]:
        base *= (step + 1) / RECIPE["warmup_steps"]
    return base


def atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    if path.exists():
        os.replace(path, path.with_suffix(".bak"))      # keep one backup in case the new file is damaged
    os.replace(tmp, path)


def load_latest(out: Path):
    for p in (out / "last.pt", out / "last.bak"):
        if p.exists():
            try:
                return torch.load(p, map_location="cpu", weights_only=False), p
            except Exception as exc:  # damaged file (e.g. power loss during write): fall back
                print(f"[!] could not read {p.name}: {exc}")
    return None, None


def epoch_order(n: int, epoch: int) -> torch.Tensor:
    g = torch.Generator()
    g.manual_seed(RECIPE["seed"] * 1000 + epoch)
    return torch.randperm(n, generator=g)


def make_loader(ds, indices, micro_bs, args):
    bs = BatchSampler(indices.tolist(), batch_size=micro_bs, drop_last=True)
    return DataLoader(ds, batch_sampler=bs, num_workers=args.num_workers, pin_memory=True,
                      persistent_workers=False, prefetch_factor=4 if args.num_workers > 0 else None)


def rng_state():
    st = {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st):
    torch.set_rng_state(st["torch"]); np.random.set_state(st["numpy"]); random.setstate(st["python"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="entry name in results/stage2/standalone/selection.json")
    ap.add_argument("--selection", default=str(ROOT / "results" / "stage2" / "standalone" / "selection.json"))
    ap.add_argument("--root", default=r"D:\hardware_aware_FR\archive (3)\ms1m-arcface")
    ap.add_argument("--bins", default=r"D:\hardware_aware_FR\faces_emore")
    ap.add_argument("--out-root", default=str(ROOT / "results" / "stage2" / "standalone"))
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)   # protocol section 11: micro-batch 256 x 2, effective batch 512
    ap.add_argument("--save-every", type=int, default=1000, help="optimizer steps between last.pt saves")
    ap.add_argument("--monitor-every", type=int, default=2000, help="optimizer steps between LFW monitoring evals")
    ap.add_argument("--smoke-steps", type=int, default=0)
    args = ap.parse_args()

    sel = json.loads(Path(args.selection).read_text(encoding="utf-8"))
    entry = next((s for s in sel["selection"] if s["name"] == args.name), None)
    if entry is None:
        raise SystemExit(f"{args.name} not in {args.selection}")
    arch = entry["arch"]
    out = Path(args.out_root) / args.name
    out.mkdir(parents=True, exist_ok=True)
    if RECIPE["batch_size"] % args.accum:
        raise SystemExit("--accum must divide 512")
    micro_bs = RECIPE["batch_size"] // args.accum

    # ---- pre-flight checks (always) ----
    eq = check_equivalence(arch)
    mfn = check_mobilefacenet()
    print(f"[check] supernet-slice equivalence: eval {eq['eval']:.2e}, train {eq['train']:.2e} -> {'OK' if eq['ok'] else 'FAIL'}")
    print(f"[check] MobileFaceNet builder: {mfn['standalone_mfn_params']} vs {mfn['teacher_mfn_params']} params -> {'OK' if mfn['ok'] else 'FAIL'}")
    if not (eq["ok"] and mfn["ok"]):
        raise SystemExit("pre-flight check failed; nothing trained")

    torch.backends.cudnn.benchmark = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type != "cuda":
        raise SystemExit("CUDA is required")

    torch.manual_seed(RECIPE["seed"]); np.random.seed(RECIPE["seed"]); random.seed(RECIPE["seed"])
    model = StandaloneSubnet(arch).to(dev)
    base_loader, num_classes = build_train_loader(DataConfig(root_dir=args.root, bin_dir=args.bins,
                                                            batch_size=micro_bs, num_workers=args.num_workers))
    ds = base_loader.dataset
    n_img = len(ds)
    steps_per_epoch = n_img // RECIPE["batch_size"]
    head = ArcFaceHead(RECIPE["embedding_size"], num_classes, RECIPE["s"], RECIPE["m"]).to(dev)
    crit = nn.CrossEntropyLoss()
    opt = torch.optim.SGD([{"params": model.parameters()}, {"params": head.parameters()}],
                          lr=RECIPE["lr"], momentum=RECIPE["momentum"], weight_decay=RECIPE["weight_decay"])
    scaler = torch.amp.GradScaler("cuda")
    print(f"[i] {args.name}: {entry['arch_id'][:12]} | {entry['macs_m']:.1f} M MACs | {entry['n_blocks']} blocks | "
          f"{n_params(model) / 1e6:.3f} M params | images {n_img:,} | classes {num_classes:,} | "
          f"steps/epoch {steps_per_epoch:,} | micro-batch {micro_bs} x accum {args.accum}")

    def train_steps(epoch, start_step_in_epoch, global_step, max_steps=None, on_step=None):
        order = epoch_order(n_img, epoch)[start_step_in_epoch * RECIPE["batch_size"]:steps_per_epoch * RECIPE["batch_size"]]
        loader = make_loader(ds, order, micro_bs, args)
        model.train(); head.train()
        it = iter(loader)
        s = start_step_in_epoch
        while s < steps_per_epoch:
            lr = lr_at(global_step, epoch)
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for _ in range(args.accum):
                imgs, labels = next(it)
                imgs = imgs.to(dev, non_blocking=True); labels = labels.to(dev, non_blocking=True)
                with torch.autocast("cuda"):
                    loss = crit(head(model(imgs), labels), labels) / args.accum
                scaler.scale(loss).backward()
                loss_sum += loss.item()
            scaler.step(opt); scaler.update()
            s += 1; global_step += 1
            if on_step is not None:
                on_step(epoch, s, global_step, loss_sum, lr)
            if max_steps is not None and global_step >= max_steps:
                break
        return s, global_step

    # ---------------- smoke test ----------------
    if args.smoke_steps:
        torch.cuda.reset_peak_memory_stats()
        times = []
        def on_step(ep, s, gs, loss, lr):
            torch.cuda.synchronize(); times.append(time.time())
            if gs % 10 == 0:
                print(f"  smoke step {gs}/{args.smoke_steps} loss {loss:.3f}", flush=True)
        status, err = "ok", None
        try:
            train_steps(0, 0, 0, max_steps=args.smoke_steps, on_step=on_step)
        except torch.cuda.OutOfMemoryError as exc:
            status, err = "out_of_memory", str(exc).splitlines()[0]
        res = {"name": args.name, "arch_id": entry["arch_id"], "status": status, "error": err,
               "equivalence": eq, "mobilefacenet_builder": mfn, "params": n_params(model),
               "micro_batch": micro_bs, "accum": args.accum,
               "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
               "peak_gpu_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2),
               "gpu_total_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)}
        if status == "ok" and len(times) > 20:
            dt = (times[-1] - times[10]) / (len(times) - 11)            # skip warm-up steps
            res["img_per_s"] = round(RECIPE["batch_size"] / dt, 1)
            res["est_hours_24_epochs"] = round(steps_per_epoch * RECIPE["epochs"] * dt / 3600, 1)
        # accum 1 keeps the original file name; other settings never overwrite the baseline measurement
        smoke_name = "smoke.json" if args.accum == 1 else f"smoke_accum{args.accum}.json"
        (out / smoke_name).write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(f"[smoke] {json.dumps(res)}")
        if status != "ok":
            print("[smoke] out of memory at batch 512: rerun the smoke test with --accum 2")
        return 0 if status == "ok" else 3

    # ---------------- training (with resume) ----------------
    if (out / "final.pt").exists():
        print(f"[done] {out / 'final.pt'} already exists; nothing to do")
        return 0
    epoch, s_in_epoch, global_step = 0, 0, 0
    ck, src = load_latest(out)
    if ck is not None:
        if ck["arch_id"] != entry["arch_id"] or ck["recipe"] != {k: (list(v) if isinstance(v, tuple) else v) for k, v in RECIPE.items()} \
                or ck["accum"] != args.accum:
            raise SystemExit("checkpoint belongs to another architecture/recipe; refusing to resume")
        model.load_state_dict(ck["model"]); head.load_state_dict(ck["head"])
        opt.load_state_dict(ck["optimizer"]); scaler.load_state_dict(ck["scaler"])
        set_rng_state(ck["rng"])
        epoch, s_in_epoch, global_step = ck["epoch"], ck["step_in_epoch"], ck["global_step"]
        print(f"[resume] from {src.name}: epoch {epoch + 1}, step {s_in_epoch}/{steps_per_epoch}, global step {global_step}")

    lfw = load_bin(str(Path(args.bins) / "lfw.bin"))
    log_path = out / "train_log.csv"
    if not log_path.exists():
        log_path.write_text("time,epoch,step_in_epoch,global_step,lr,loss,loss_ema,img_per_s,lfw_monitor\n", encoding="utf-8")
    state = {"ema": None, "t": time.time(), "gs0": global_step}

    def snapshot(ep, s, gs):
        atomic_save({"model": model.state_dict(), "head": head.state_dict(), "optimizer": opt.state_dict(),
                     "scaler": scaler.state_dict(), "rng": rng_state(), "epoch": ep, "step_in_epoch": s,
                     "global_step": gs, "arch_id": entry["arch_id"], "arch": arch, "accum": args.accum,
                     "recipe": {k: (list(v) if isinstance(v, tuple) else v) for k, v in RECIPE.items()}}, out / "last.pt")

    def on_step(ep, s, gs, loss, lr):
        state["ema"] = loss if state["ema"] is None else 0.98 * state["ema"] + 0.02 * loss
        mon = ""
        if gs % args.monitor_every == 0:
            acc, _ = evaluate_verification(model, lfw[0], lfw[1], dev)
            mon = f"{acc * 100:.3f}"; model.train()
        if gs % 100 == 0 or mon:
            ips = (gs - state["gs0"]) * RECIPE["batch_size"] / max(time.time() - state["t"], 1e-6)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},{ep + 1},{s},{gs},{lr:.6f},{loss:.4f},{state['ema']:.4f},{ips:.0f},{mon}\n")
            print(f"  epoch {ep + 1}/{RECIPE['epochs']} step {s}/{steps_per_epoch} | loss {state['ema']:.3f} | lr {lr:.4f} | "
                  f"{ips:.0f} img/s" + (f" | LFW(monitor) {mon}" if mon else ""), flush=True)
        if s % args.save_every == 0 and s < steps_per_epoch:
            snapshot(ep, s, gs)

    t0 = time.time()
    while epoch < RECIPE["epochs"]:
        s_in_epoch, global_step = train_steps(epoch, s_in_epoch, global_step, on_step=on_step)
        epoch += 1; s_in_epoch = 0
        snapshot(epoch, 0, global_step)
        print(f"[epoch] {epoch}/{RECIPE['epochs']} done | global step {global_step} | {(time.time() - t0) / 3600:.2f} h this session", flush=True)

    torch.save({"model": model.state_dict(), "head": head.state_dict(), "arch_id": entry["arch_id"], "arch": arch,
                "epochs": RECIPE["epochs"], "global_step": global_step,
                "recipe": {k: (list(v) if isinstance(v, tuple) else v) for k, v in RECIPE.items()},
                "note": "last epoch; no checkpoint selection"}, out / "final.pt")
    print(f"[done] saved {out / 'final.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
