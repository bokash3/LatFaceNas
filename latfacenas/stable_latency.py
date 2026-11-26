"""
stable_latency.py — repeated-measurement latency with stability reporting
=========================================================================
The single-shot benchmark gave wildly different numbers between runs (CPU 36 -> 82 ms),
which is unusable for a paper. This tool runs the FULL measurement protocol N separate times
(each: warmup + 200 timed iters -> one p50), then reports across those N repeats:

    mean, std, min, max, and CV (coefficient of variation = std/mean).

CV tells you if a number is trustworthy:
    CV < 5%   -> stable, paper-ready
    CV 5-15%  -> noisy, report mean +/- std, prefer median of repeats
    CV > 15%  -> unstable, the machine is not isolated (close background apps, fix clocks)

Two modes
---------
1. BASELINE (default): measures MobileFaceNet from a checkpoint.
       python stable_latency.py --ckpt checkpoints/best.pt --repeats 5

2. SUBNET FAMILY: measures every architecture in a pareto_*.json through the SuperNet,
   using the EXACT same repeated protocol, so the baseline and your families are
   compared on equal, stable footing. Latency does not depend on trained weights
   (it is a function of the architecture), so a SuperNet checkpoint is OPTIONAL here;
   pass --supernet only if you want to be extra faithful.
       python stable_latency.py --arch-json pareto_pc_cpu.json  --device cpu  --repeats 5
       python stable_latency.py --arch-json pareto_phone_rtx.json --device cuda --repeats 5

Notes
-----
- For the PC-CPU family use --device cpu; for the PC-CUDA family use --device cuda.
- Phone families (Phone-GPU / Phone-CPU) cannot be measured here — they require TFLite
  on the device. This tool covers the PC side of the comparison.
"""

from __future__ import annotations
import argparse
import time
import statistics
import json
import torch


# --------------------------------------------------------------------------- #
# Timing core — shared by baseline and subnet paths via a forward closure.     #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def one_pass(forward_fn, device, warmup, iters):
    """One full protocol pass -> a single p50 latency (ms).

    forward_fn(x) performs a single forward of whatever model/subnet is being timed.
    """
    x = torch.randn(1, 3, 112, 112, device=device)
    is_cuda = device.type == "cuda"
    for _ in range(warmup):
        forward_fn(x)
        if is_cuda:
            torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        forward_fn(x)
        if is_cuda:
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times)


def measure_stable(forward_fn, device, repeats, warmup, iters, quiet=False):
    """Run the protocol `repeats` times, return stability stats over the repeats."""
    passes = []
    for r in range(repeats):
        p = one_pass(forward_fn, device, warmup, iters)
        passes.append(p)
        if not quiet:
            print(f"      pass {r+1}/{repeats}: {p:.3f} ms")
    mean = statistics.mean(passes)
    std = statistics.stdev(passes) if len(passes) > 1 else 0.0
    cv = (std / mean * 100) if mean else 0.0
    return {"mean_ms": round(mean, 3), "std_ms": round(std, 3),
            "min_ms": round(min(passes), 3), "max_ms": round(max(passes), 3),
            "cv_pct": round(cv, 1), "passes": [round(p, 3) for p in passes]}


def verdict(cv):
    if cv < 5:
        return "STABLE (paper-ready)"
    if cv < 15:
        return "NOISY (report mean +/- std)"
    return "UNSTABLE (isolate machine: close apps, lock clocks)"


def pick_devices(which):
    devices = []
    if which in ("cpu", "both"):
        devices.append(torch.device("cpu"))
    if which in ("cuda", "both") and torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    if not devices:
        raise SystemExit("[!] no usable device (asked for cuda but it is unavailable).")
    return devices


# --------------------------------------------------------------------------- #
# Mode 1: baseline MobileFaceNet                                               #
# --------------------------------------------------------------------------- #
def run_baseline(args):
    from model import MobileFaceNet, count_parameters

    model = MobileFaceNet(embedding_size=512)
    ck = torch.load(args.ckpt, map_location="cpu")
    state = ck.get("model", ck.get("state_dict", ck))
    model.load_state_dict(state, strict=False)
    model.eval()
    print(f"[i] baseline MobileFaceNet | {count_parameters(model)/1e6:.2f}M params")
    print(f"[i] {args.repeats} repeats x (warmup {args.warmup} + {args.iters} iters)\n")

    results = {}
    for dev in pick_devices(args.device):
        model.to(dev)
        print(f"  [{dev.type}]")
        fwd = lambda x: model(x)
        s = measure_stable(fwd, dev, args.repeats, args.warmup, args.iters)
        results[dev.type] = s
        print(f"    -> mean {s['mean_ms']:.2f} +/- {s['std_ms']:.2f} ms "
              f"(min {s['min_ms']:.2f}, max {s['max_ms']:.2f}) | CV {s['cv_pct']:.1f}% "
              f"-> {verdict(s['cv_pct'])}\n")

    out = args.out or "baseline_stable.json"
    json.dump(results, open(out, "w"), indent=2)
    print(f"[saved] {out}")


# --------------------------------------------------------------------------- #
# Mode 2: subnet family from a pareto_*.json                                   #
# --------------------------------------------------------------------------- #
def run_family(args):
    from search_space import SuperNet, SpaceConfig

    fam = json.load(open(args.arch_json))
    home_device = fam.get("device", "?")
    budget = fam.get("budget_ms", None)
    entries = fam["pareto"]
    print(f"[i] family file: {args.arch_json}")
    print(f"[i] home device: {home_device} | budget: {budget} ms | archs: {len(entries)}")

    net = SuperNet(SpaceConfig()).eval()
    if args.supernet:
        ck = torch.load(args.supernet, map_location="cpu")
        state = ck.get("model", ck.get("state_dict", ck))
        missing, unexpected = net.load_state_dict(state, strict=False)
        print(f"[i] loaded supernet weights ({len(missing)} missing, {len(unexpected)} unexpected)")
    else:
        print("[i] no --supernet given: using random init (latency is weight-independent)")
    print(f"[i] {args.repeats} repeats x (warmup {args.warmup} + {args.iters} iters)\n")

    out_all = {"arch_json": args.arch_json, "home_device": home_device,
               "budget_ms": budget, "repeats": args.repeats,
               "warmup": args.warmup, "iters": args.iters, "measured": {}}

    for dev in pick_devices(args.device):
        net.to(dev)
        print(f"  [{dev.type}]  measuring {len(entries)} architectures")
        rows = []
        for i, e in enumerate(entries):
            arch = e["arch"]
            macs = e.get("macs", None)
            acc = e.get("acc", None)
            nblk = sum(arch["depths"])
            fwd = lambda x, a=arch: net(x, a)
            s = measure_stable(fwd, dev, args.repeats, args.warmup, args.iters, quiet=True)
            rows.append({"idx": i, "blocks": nblk, "macs_m": macs, "acc": acc,
                         "search_ms": e.get("ms", None), **s})
            tag = verdict(s["cv_pct"]).split()[0]
            print(f"    [{i+1:>2}/{len(entries)}] blk={nblk} macs={macs:.0f}M "
                  f"-> {s['mean_ms']:.3f} +/- {s['std_ms']:.3f} ms | CV {s['cv_pct']:.1f}% [{tag}]")
        out_all["measured"][dev.type] = rows

        means = [r["mean_ms"] for r in rows]
        cvs = [r["cv_pct"] for r in rows]
        print(f"    --- {dev.type}: fastest {min(means):.3f} ms, slowest {max(means):.3f} ms, "
              f"max CV {max(cvs):.1f}% ---\n")

    out = args.out or _default_family_out(args.arch_json)
    json.dump(out_all, open(out, "w"), indent=2)
    print(f"[saved] {out}")


def _default_family_out(arch_json):
    base = arch_json.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    base = base[:-5] if base.endswith(".json") else base
    return f"{base}_stable.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/best.pt",
                    help="baseline MobileFaceNet checkpoint (baseline mode)")
    ap.add_argument("--arch-json", default=None,
                    help="pareto_*.json to measure the whole family (subnet mode)")
    ap.add_argument("--supernet", default=None,
                    help="optional supernet checkpoint (subnet mode; latency is weight-independent)")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--device", choices=["cpu", "cuda", "both"], default="both")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.arch_json:
        run_family(args)
    else:
        run_baseline(args)

    print("\nUse the MEAN +/- STD in the paper, not a single run. If any CV > 15%, the machine")
    print("was not isolated during that measurement — close background apps and re-run before")
    print("trusting the number. Baseline and families are measured with the identical protocol,")
    print("so they sit on equal, stable footing in the comparison.")


if __name__ == "__main__":
    main()