"""Canonical LAT-FaceNAS PC profiling benchmark.

Measures one architecture pool on exactly one PC target per invocation.
Supports both frozen-pool profiling and final-candidate validation.
Protocol:
- optional discarded burn-in round(s), fully logged but excluded from statistics
- randomized round-robin order each recorded round
- adaptive iterations targeting a fixed wall-time per architecture
- CUDA-only performance-state conditioning before round 1 and readiness gate before every round
- anchor architecture at start/middle/end of every round
- CPU: batched wall-clock timing
- CUDA: CUDA Events for execution timing; optional synchronized end-to-end timing
- rank-stability gates across rounds
- aggregate paper statistic from per-architecture median latency across all rounds
- bootstrap 95% CI for the aggregate Kendall tau

Outputs in --out-dir:
  burnin.csv      burn-in candidate timings, excluded from final statistics
  burnin_anchor.csv burn-in anchor trace
  rounds.csv      one row per architecture per recorded round
  anchor.csv      anchor trace
  summary.csv     per-architecture median/std/CV across rounds
  stabilization.csv CUDA readiness/conditioning trace (CUDA only)
  provenance.json configuration, hashes, diagnostics, hardware/runtime metadata
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from itertools import combinations

import torch

# Allow direct execution from measurement/pc while importing project package.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from latfacenas.architecture import architecture_id
from latfacenas.macs import subnet_macs
from latfacenas.search_space import SpaceConfig, SuperNet


def fail(msg: str, code: int = 2) -> None:
    print(f"\n[REFUSED] {msg}\n", file=sys.stderr)
    raise SystemExit(code)


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_pool(path: str | Path, expect_n: int | None) -> list[dict]:
    p = Path(path)
    if not p.is_file():
        fail(f"architecture file not found: {p}")
    d = json.loads(p.read_text(encoding="utf-8"))
    items = d.get("pareto", d) if isinstance(d, dict) else d
    if not isinstance(items, list) or not items:
        fail(f"{p} contains no architecture list")
    if expect_n is not None and len(items) != expect_n:
        fail(f"pool contains {len(items)} architectures; expected {expect_n}")

    seen: set[str] = set()
    worst = 0.0
    for i, e in enumerate(items):
        if not isinstance(e, dict) or "arch" not in e:
            fail(f"architecture entry {i} has no 'arch' field")
        aid = architecture_id(e["arch"])
        if aid in seen:
            fail(f"duplicate architecture at entry {i}: {aid[:12]}")
        seen.add(aid)
        recomputed = float(subnet_macs(e["arch"]))
        stored_macs = e.get("macs_m", e.get("macs"))
        if stored_macs is not None:
            worst = max(worst, abs(recomputed - float(stored_macs)))
    if worst >= 0.5:
        fail(f"stored MACs disagree with recomputed MACs; max deviation {worst:.3f} M")
    print(f"[OK] architecture pool: {len(items)} unique architectures")
    print(f"[OK] stored/recomputed MACs max deviation: {worst:.3f} M")
    return items



def load_external_anchor(path: str | Path, id_prefix: str) -> dict:
    """Load one fixed anchor architecture from an independent architecture pool."""
    p = Path(path)
    if not p.is_file():
        fail(f"anchor architecture file not found: {p}")
    d = json.loads(p.read_text(encoding="utf-8"))
    items = d.get("pareto", d) if isinstance(d, dict) else d
    if not isinstance(items, list) or not items:
        fail(f"{p} contains no anchor architecture list")

    matches = []
    for idx, e in enumerate(items):
        if not isinstance(e, dict) or "arch" not in e:
            continue
        arch = e["arch"]
        aid = architecture_id(arch)
        if aid.startswith(id_prefix):
            matches.append((idx, e, aid))

    if len(matches) != 1:
        fail(
            f"expected exactly one external anchor matching prefix {id_prefix!r}; "
            f"found {len(matches)} in {p}"
        )

    idx, e, aid = matches[0]
    recomputed = float(subnet_macs(e["arch"]))
    stored_macs = e.get("macs_m", e.get("macs"))
    if stored_macs is not None and abs(recomputed - float(stored_macs)) >= 0.5:
        fail(
            f"external anchor MAC mismatch: stored={float(stored_macs):.3f} M, "
            f"recomputed={recomputed:.3f} M"
        )
    return {
        "arch_idx": -1,
        "source_index": idx,
        "arch_id": aid,
        "name": e.get("name", "external_anchor"),
        "macs_m": recomputed,
        "blocks": int(sum(e["arch"]["depths"])),
        "arch": e["arch"],
        "source_path": str(p.resolve()),
        "source_sha256": sha256_file(p),
    }




@torch.no_grad()
def _run(model: SuperNet, arch: dict, x: torch.Tensor, n: int) -> None:
    for _ in range(n):
        model(x, arch)


@torch.no_grad()
def calibrate(model, arch, device, target_ms, min_iters, max_iters):
    x = torch.randn(1, 3, 112, 112, device=device)
    _run(model, arch, x, 3)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    _run(model, arch, x, 5)
    if device.type == "cuda":
        torch.cuda.synchronize()
    per_ms = (time.perf_counter() - t0) * 1000.0 / 5.0
    iters = int(target_ms / max(per_ms, 1e-6))
    return max(min_iters, min(max_iters, iters)), per_ms


@torch.no_grad()
def time_cpu(model, arch, device, iters, warmup):
    x = torch.randn(1, 3, 112, 112, device=device)
    _run(model, arch, x, warmup)
    t0 = time.perf_counter()
    _run(model, arch, x, iters)
    return (time.perf_counter() - t0) * 1000.0 / iters


@torch.no_grad()
def time_cuda_exec(model, arch, device, iters, warmup):
    x = torch.randn(1, 3, 112, 112, device=device)
    _run(model, arch, x, warmup)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    _run(model, arch, x, iters)
    end.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(end) / iters)


@torch.no_grad()
def time_cuda_e2e(model, arch, device, iters, warmup):
    x = torch.randn(1, 3, 112, 112, device=device)
    for _ in range(warmup):
        model(x, arch)
        torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        model(x, arch)
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return float(statistics.median(ts))


def measure_once(model, arch, device, args, iter_cache, key):
    if key not in iter_cache:
        iters, probe_ms = calibrate(
            model, arch, device, args.target_ms, args.min_iters, args.max_iters
        )
        iter_cache[key] = (iters, probe_ms)
    iters, probe_ms = iter_cache[key]
    warmup = max(args.min_warmup, int(iters * args.warmup_frac))
    if device.type == "cuda":
        out = {"exec_ms": time_cuda_exec(model, arch, device, iters, warmup)}
        if args.also_e2e:
            n_e2e = min(iters, args.e2e_iters)
            out["e2e_ms"] = time_cuda_e2e(model, arch, device, n_e2e, min(warmup, 30))
        else:
            out["e2e_ms"] = None
    else:
        out = {"exec_ms": time_cpu(model, arch, device, iters, warmup), "e2e_ms": None}
    return out, iters, warmup, probe_ms



@torch.no_grad()
def cuda_condition_anchor(model, arch, device, seconds: float) -> None:
    """Apply sustained anchor work so CUDA clocks/power state reach a repeatable regime.

    This is deliberately architecture-based rather than temperature-threshold based: the project
    does not have a validated numeric PC-GPU thermal threshold. The subsequent readiness gate uses
    the anchor's measured execution latency itself as the observable state variable.
    """
    if seconds <= 0:
        return
    x = torch.randn(1, 3, 112, 112, device=device)
    deadline = time.perf_counter() + seconds
    while time.perf_counter() < deadline:
        _run(model, arch, x, 50)
        torch.cuda.synchronize()


@torch.no_grad()
def cuda_anchor_exec_sample(model, arch, device, args, iter_cache, key):
    """One CUDA-event anchor sample used only by the readiness gate."""
    if key not in iter_cache:
        iters, probe_ms = calibrate(
            model, arch, device, args.stability_target_ms, args.min_iters, args.max_iters
        )
        iter_cache[key] = (iters, probe_ms)
    iters, probe_ms = iter_cache[key]
    warmup = max(args.min_warmup, int(iters * args.warmup_frac))
    ms = time_cuda_exec(model, arch, device, iters, warmup)
    return ms, iters, warmup, probe_ms


def wait_for_cuda_stability(model, arch_meta, device, args, iter_cache, trace_rows, phase: str) -> None:
    """Hard readiness gate based on a rolling window of anchor execution latencies.

    Gate: relative spread of the last N anchor samples must be <= configured percentage.
    The test is prospective and identical before each round; no samples are deleted post hoc.
    """
    n = args.stability_samples
    if n < 2:
        fail('--stability-samples must be >= 2')
    t0 = time.perf_counter()
    window = []
    sample_no = 0
    print(f"[CUDA readiness] {phase}: need {n} consecutive anchor samples with spread <= {args.stability_spread_pct:.1f}%")
    while True:
        sample_no += 1
        ms, iters, warmup, probe_ms = cuda_anchor_exec_sample(
            model, arch_meta['arch'], device, args, iter_cache, ('stability', arch_meta['arch_idx'])
        )
        window.append(ms)
        if len(window) > n:
            window.pop(0)
        rel_spread = None
        if len(window) == n:
            med = statistics.median(window)
            rel_spread = ((max(window) - min(window)) / med * 100.0) if med else float('inf')
        trace_rows.append({
            'phase': phase,
            'sample': sample_no,
            'elapsed_s': round(time.perf_counter() - t0, 3),
            'exec_ms': round(ms, 6),
            'iters': iters,
            'warmup': warmup,
            'probe_ms': round(probe_ms, 6),
            'window_spread_pct': '' if rel_spread is None else round(rel_spread, 4),
        })
        spread_txt = 'warming' if rel_spread is None else f'{rel_spread:.2f}%'
        print(f"    sample {sample_no}: {ms:.3f} ms | rolling spread={spread_txt}")
        if rel_spread is not None and rel_spread <= args.stability_spread_pct:
            print(f"[CUDA readiness] PASS: {phase} | rolling spread={rel_spread:.2f}%")
            return True
        if (time.perf_counter() - t0) >= args.stability_max_wait_s:
            print(
                f"[CUDA readiness] FAIL: {phase} | last rolling spread "
                f"{rel_spread if rel_spread is not None else float('nan'):.2f}% > "
                f"{args.stability_spread_pct:.2f}%",
                file=sys.stderr,
            )
            return False
        if args.stability_interval_s > 0:
            time.sleep(args.stability_interval_s)

def kendall_tau(xs, ys):
    try:
        from scipy.stats import kendalltau
        return float(kendalltau(xs, ys)[0])
    except Exception:
        c = d = 0
        for i, j in combinations(range(len(xs)), 2):
            v = (xs[i] - xs[j]) * (ys[i] - ys[j])
            if v > 0:
                c += 1
            elif v < 0:
                d += 1
        return (c - d) / (c + d) if c + d else float("nan")


def per_round_tau(macs, round_values):
    return [kendall_tau(macs, vals) for vals in round_values]


def inter_round_agreement(round_values):
    out = []
    for a, b in combinations(range(len(round_values)), 2):
        out.append(kendall_tau(round_values[a], round_values[b]))
    return out


def _percentile(values, q: float) -> float:
    """Linear-interpolated percentile without adding a NumPy dependency."""
    vals = sorted(float(v) for v in values)
    if not vals:
        return float("nan")
    if len(vals) == 1:
        return vals[0]
    pos = (len(vals) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(vals) - 1)
    frac = pos - lo
    return vals[lo] * (1.0 - frac) + vals[hi] * frac


def bootstrap_kendall_ci(xs, ys, reps: int = 10000, seed: int = 2025):
    """Architecture-level nonparametric bootstrap CI for Kendall tau.

    The resampling unit is the architecture, not an individual timing iteration. This preserves
    the protocol hierarchy: each architecture first contributes its across-round median latency,
    and uncertainty is then estimated over the finite architecture pool.
    """
    if len(xs) != len(ys):
        raise ValueError("xs and ys must have equal length")
    n = len(xs)
    if n < 2 or reps <= 0:
        return float("nan"), float("nan"), 0
    rng = random.Random(seed)
    boots = []
    for _ in range(reps):
        idx = [rng.randrange(n) for _ in range(n)]
        bx = [xs[i] for i in idx]
        by = [ys[i] for i in idx]
        t = kendall_tau(bx, by)
        if t == t:  # not NaN
            boots.append(t)
    if not boots:
        return float("nan"), float("nan"), 0
    return _percentile(boots, 0.025), _percentile(boots, 0.975), len(boots)


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fieldnames})


def read_csv_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def atomic_write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--supernet", required=True)
    ap.add_argument("--archs", required=True)
    ap.add_argument("--device", choices=["cpu", "cuda"], required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rounds", type=int, default=5, help="recorded rounds used in final statistics")
    ap.add_argument("--burn-in-rounds", type=int, default=0,
                    help="full randomized warm-up rounds; logged but excluded from all reported statistics")
    ap.add_argument("--cool-s", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--target-ms", type=float, default=1500.0)
    ap.add_argument("--min-iters", type=int, default=20)
    ap.add_argument("--max-iters", type=int, default=3000)
    ap.add_argument("--warmup-frac", type=float, default=0.15)
    ap.add_argument("--min-warmup", type=int, default=10)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--also-e2e", action="store_true", default=False,
                    help="also collect synchronized wall-clock E2E timing; off by default because CUDA-event exec_ms is canonical")
    ap.add_argument("--no-e2e", dest="also_e2e", action="store_false")
    ap.add_argument("--e2e-iters", type=int, default=200)
    ap.add_argument("--anchor-idx", type=int, default=None,
                    help="candidate-pool anchor index; ignored when --anchor-archs is supplied")
    ap.add_argument("--anchor-archs", default=None,
                    help="independent anchor architecture pool for final validation")
    ap.add_argument("--anchor-id-prefix", default="5776f7f65fad",
                    help="canonical architecture-id prefix selecting the fixed anchor")
    ap.add_argument("--tau-tol", type=float, default=0.05)
    ap.add_argument("--min-agreement", type=float, default=0.80)
    ap.add_argument("--max-anchor-drift", type=float, default=20.0)
    ap.add_argument("--bootstrap-reps", type=int, default=10000,
                    help="architecture-level bootstrap replicates for aggregate Kendall tau CI")
    ap.add_argument("--bootstrap-seed", type=int, default=2025,
                    help="deterministic bootstrap seed")
    ap.add_argument("--cuda-precondition-s", type=float, default=90.0,
                    help="sustained anchor work before the first CUDA readiness gate")
    ap.add_argument("--stability-samples", type=int, default=4,
                    help="rolling CUDA anchor samples required by the readiness gate")
    ap.add_argument("--stability-spread-pct", type=float, default=8.0,
                    help="max relative spread of the rolling anchor window")
    ap.add_argument("--stability-interval-s", type=float, default=3.0,
                    help="pause between CUDA readiness samples")
    ap.add_argument("--stability-max-wait-s", type=float, default=600.0,
                    help="hard timeout for each CUDA readiness gate")
    ap.add_argument("--stability-target-ms", type=float, default=750.0,
                    help="target duration used to calibrate each CUDA readiness sample")
    ap.add_argument("--expect-n", type=int, default=42)
    ap.add_argument("--allow-overwrite", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="resume from the last fully checkpointed burn-in/recorded round")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "session_state.json"
    output_paths = [out_dir / x for x in (
        "burnin.csv", "burnin_anchor.csv", "rounds.csv", "anchor.csv",
        "summary.csv", "stabilization.csv", "provenance.json", "session_state.json"
    )]
    existing = [p for p in output_paths if p.exists()]
    if existing and not args.allow_overwrite and not args.resume and not args.dry_run:
        fail(
            "output evidence already exists; use a fresh directory, --resume, or "
            "--allow-overwrite for an intentional clean rerun: "
            + ", ".join(str(p) for p in existing)
        )
    if args.resume and existing and not state_path.is_file():
        fail("--resume requested but session_state.json is missing")

    if args.threads is not None:
        torch.set_num_threads(args.threads)

    if args.rounds < 2:
        fail("--rounds must be >= 2 for rank-stability diagnostics")
    if args.burn_in_rounds < 0:
        fail("--burn-in-rounds must be >= 0")
    items = load_pool(args.archs, args.expect_n)
    ckpt_path = Path(args.supernet)
    if not ckpt_path.is_file():
        fail(f"supernet checkpoint not found: {ckpt_path}")

    print(f"[i] architecture SHA256: {sha256_file(args.archs)}")
    print(f"[i] checkpoint SHA256:   {sha256_file(ckpt_path)}")
    print(f"[i] torch threads: {torch.get_num_threads()}")
    if args.device == "cuda":
        if not torch.cuda.is_available():
            fail("--device cuda requested but CUDA is not available")
        print(f"[i] CUDA device: {torch.cuda.get_device_name(0)}")
    device = torch.device(args.device)
    net = SuperNet(SpaceConfig())
    ck = torch.load(str(ckpt_path), map_location="cpu")
    state = ck.get("net") if isinstance(ck, dict) else None
    if state is None:
        fail("checkpoint does not contain expected key 'net'")
    net.load_state_dict(state)
    net = net.to(device).eval()
    checkpoint_epoch = ck.get("epoch", None) if isinstance(ck, dict) else None
    print(f"[i] loaded checkpoint epoch field: {checkpoint_epoch}")
    print(
        f"[i] target: {args.device}; recorded_rounds={args.rounds}; "
        f"burn_in_rounds={args.burn_in_rounds}; target_ms={args.target_ms}; cool_s={args.cool_s}"
    )

    arch_meta = []
    for idx, e in enumerate(items):
        arch = e["arch"]
        arch_meta.append({
            "arch_idx": idx,
            "arch_id": architecture_id(arch),
            "name": e.get("name", f"arch_{idx:02d}"),
            "macs_m": float(e.get("macs", subnet_macs(arch))),
            "blocks": int(sum(arch["depths"])),
            "arch": arch,
        })
    macs = [x["macs_m"] for x in arch_meta]
    if args.anchor_archs:
        anchor_meta = load_external_anchor(args.anchor_archs, args.anchor_id_prefix)
        anchor_idx = -1
        print(
            f"[i] fixed external anchor: arch_id={anchor_meta['arch_id'][:12]}, "
            f"MACs={anchor_meta['macs_m']:.1f}M | source={anchor_meta['source_path']}"
        )
    else:
        anchor_idx = args.anchor_idx
        if anchor_idx is None:
            anchor_idx = sorted(range(len(arch_meta)), key=lambda i: macs[i])[len(arch_meta) // 2]
        if not 0 <= anchor_idx < len(arch_meta):
            fail(f"anchor index out of range: {anchor_idx}")
        anchor_meta = arch_meta[anchor_idx]
        anchor_meta["source_path"] = str(Path(args.archs).resolve())
        anchor_meta["source_sha256"] = sha256_file(args.archs)
        print(
            f"[i] candidate-pool anchor: idx={anchor_idx}, "
            f"arch_id={anchor_meta['arch_id'][:12]}, MACs={anchor_meta['macs_m']:.1f}M"
        )

    if args.dry_run:
        print("[dry-run] inputs, checkpoint, device, candidate pool, and fixed anchor are valid; nothing measured.")
        return

    pool_sha = sha256_file(args.archs)
    checkpoint_sha = sha256_file(ckpt_path)
    resume_context = {
        "protocol_version": "latfacenas-final-hardware-validation-v1.0",
        "device": args.device,
        "pool_sha256": pool_sha,
        "checkpoint_sha256": checkpoint_sha,
        "checkpoint_epoch_field": checkpoint_epoch,
        "candidate_count": len(items),
        "fixed_anchor_arch_id": anchor_meta["arch_id"],
        "fixed_anchor_source_sha256": anchor_meta.get("source_sha256"),
        "recorded_rounds": args.rounds,
        "burn_in_rounds": args.burn_in_rounds,
        "cool_s": args.cool_s,
        "seed": args.seed,
        "target_ms": args.target_ms,
        "min_iters": args.min_iters,
        "max_iters": args.max_iters,
        "warmup_frac": args.warmup_frac,
        "min_warmup": args.min_warmup,
        "threads": torch.get_num_threads(),
        "also_e2e": bool(args.also_e2e and args.device == "cuda"),
        "tau_tol": args.tau_tol,
        "min_agreement": args.min_agreement,
        "bootstrap_reps": args.bootstrap_reps,
        "bootstrap_seed": args.bootstrap_seed,
        "cuda_precondition_s": args.cuda_precondition_s if args.device == "cuda" else None,
        "stability_samples": args.stability_samples if args.device == "cuda" else None,
        "stability_spread_pct": args.stability_spread_pct if args.device == "cuda" else None,
        "stability_interval_s": args.stability_interval_s if args.device == "cuda" else None,
        "stability_max_wait_s": args.stability_max_wait_s if args.device == "cuda" else None,
        "stability_target_ms": args.stability_target_ms if args.device == "cuda" else None,
    }

    completed_burnin = 0
    completed_recorded = 0
    started_at = datetime.now(timezone.utc).isoformat()

    if args.resume and state_path.is_file():
        resume_state = json.loads(state_path.read_text(encoding="utf-8"))
        if resume_state.get("context") != resume_context:
            fail("resume context mismatch; refusing to mix different measurement protocols or inputs")
        if resume_state.get("status") == "COMPLETE" and (out_dir / "provenance.json").is_file():
            print("[resume] session already COMPLETE; nothing to do.")
            return
        completed_burnin = int(resume_state.get("completed_burnin_rounds", 0))
        completed_recorded = int(resume_state.get("completed_recorded_rounds", 0))
        started_at = str(resume_state.get("started_at_utc", started_at))
        print(
            f"[resume] completed burn-in rounds={completed_burnin}/{args.burn_in_rounds}; "
            f"recorded rounds={completed_recorded}/{args.rounds}"
        )

    iter_cache = {}
    burnin_rows = (
        [r for r in read_csv_rows(out_dir / "burnin.csv") if int(r["round"]) <= completed_burnin]
        if completed_burnin else []
    )
    burnin_anchor_rows = (
        [r for r in read_csv_rows(out_dir / "burnin_anchor.csv") if int(r["round"]) <= completed_burnin]
        if completed_burnin else []
    )
    round_rows = (
        [r for r in read_csv_rows(out_dir / "rounds.csv") if int(r["round"]) <= completed_recorded]
        if completed_recorded else []
    )
    anchor_rows = (
        [r for r in read_csv_rows(out_dir / "anchor.csv") if int(r["round"]) <= completed_recorded]
        if completed_recorded else []
    )
    stabilization_rows = read_csv_rows(out_dir / "stabilization.csv") if args.resume else []
    per_round_exec = []

    if completed_recorded:
        by_id = {m["arch_id"]: i for i, m in enumerate(arch_meta)}
        for rnd in range(1, completed_recorded + 1):
            vals = [None] * len(arch_meta)
            rows_this_round = [r for r in round_rows if int(r["round"]) == rnd]
            if len(rows_this_round) != len(arch_meta):
                fail(
                    f"resume evidence for round {rnd} has {len(rows_this_round)} rows; "
                    f"expected {len(arch_meta)}"
                )
            for row in rows_this_round:
                aid = row["arch_id"]
                if aid not in by_id:
                    fail(f"resume evidence contains unknown architecture {aid}")
                vals[by_id[aid]] = float(row["exec_ms"])
            if any(v is None for v in vals):
                fail(f"resume evidence for round {rnd} is incomplete")
            per_round_exec.append(vals)

    session_start = time.time()

    def save_state(status: str, burnin_done: int, recorded_done: int) -> None:
        atomic_write_json(
            state_path,
            {
                "schema_version": "latfacenas-pc-final-validation-state-v1",
                "status": status,
                "started_at_utc": started_at,
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                "context": resume_context,
                "completed_burnin_rounds": burnin_done,
                "completed_recorded_rounds": recorded_done,
            },
        )

    if not args.resume:
        save_state("IN_PROGRESS", 0, 0)

    if device.type == "cuda":
        phase_txt = "resume continuation" if args.resume and (completed_burnin or completed_recorded) else "session start"
        print(f"[CUDA conditioning] sustained anchor workload for {args.cuda_precondition_s:.0f}s before {phase_txt}...")
        cuda_condition_anchor(net, anchor_meta["arch"], device, args.cuda_precondition_s)
        ready = wait_for_cuda_stability(
            net, anchor_meta, device, args, iter_cache, stabilization_rows, phase="session_start"
        )
        if not ready:
            write_csv(out_dir / "stabilization.csv", stabilization_rows, [
                "phase", "sample", "elapsed_s", "exec_ms", "iters", "warmup", "probe_ms", "window_spread_pct"
            ])
            fail("CUDA did not reach the predefined performance-state stability gate before round 1")

    def measure_anchor(round_no: int, point: str, sink: list[dict]):
        metrics, iters, warmup, probe_ms = measure_once(
            net, anchor_meta["arch"], device, args, iter_cache, ("anchor", anchor_meta["arch_id"])
        )
        row = {
            "round": round_no,
            "point": point,
            "arch_idx": anchor_idx,
            "arch_id": anchor_meta["arch_id"],
            "name": anchor_meta["name"],
            "macs_m": round(anchor_meta["macs_m"], 4),
            "iters": iters,
            "warmup": warmup,
            "probe_ms": round(probe_ms, 6),
            "exec_ms": round(metrics["exec_ms"], 6),
            "e2e_ms": "" if metrics["e2e_ms"] is None else round(metrics["e2e_ms"], 6),
        }
        sink.append(row)
        return metrics["exec_ms"]

    # Full burn-in rounds are executed with the same measurement machinery but are never
    # included in per-round tau, agreement, medians, CVs, bootstrap CIs, or final latency.
    # They are retained as evidence so the exclusion is prospective and auditable.
    for burn in range(completed_burnin + 1, args.burn_in_rounds + 1):
        if device.type == "cuda" and burn > 1:
            ready = wait_for_cuda_stability(
                net, anchor_meta, device, args, iter_cache, stabilization_rows, phase=f"burnin_{burn}_start"
            )
            if not ready:
                write_csv(out_dir / "stabilization.csv", stabilization_rows, [
                    "phase", "sample", "elapsed_s", "exec_ms", "iters", "warmup", "probe_ms", "window_spread_pct"
                ])
                fail(f"CUDA did not reach the predefined performance-state stability gate before burn-in {burn}")

        order = list(range(len(arch_meta)))
        order_seed = args.seed * 1000 - burn
        random.Random(order_seed).shuffle(order)
        print(
            f"\n--- burn-in {burn}/{args.burn_in_rounds} | order seed={order_seed} | "
            f"elapsed={time.time()-session_start:.0f}s ---"
        )
        b_start = measure_anchor(burn, "start", burnin_anchor_rows)
        for pos, idx in enumerate(order, 1):
            m = arch_meta[idx]
            metrics, iters, warmup, probe_ms = measure_once(
                net, m["arch"], device, args, iter_cache, idx
            )
            burnin_rows.append({
                "round": burn,
                "order_seed": order_seed,
                "order_pos": pos,
                "arch_idx": idx,
                "arch_id": m["arch_id"],
                "name": m["name"],
                "macs_m": round(m["macs_m"], 4),
                "blocks": m["blocks"],
                "iters": iters,
                "warmup": warmup,
                "probe_ms": round(probe_ms, 6),
                "exec_ms": round(metrics["exec_ms"], 6),
                "e2e_ms": "" if metrics["e2e_ms"] is None else round(metrics["e2e_ms"], 6),
            })
            if pos == len(order) // 2:
                measure_anchor(burn, "mid", burnin_anchor_rows)
            if pos % 10 == 0 or pos == len(order):
                print(f"    {pos}/{len(order)} burn-in candidates measured")
        b_end = measure_anchor(burn, "end", burnin_anchor_rows)
        print(f"    burn-in anchor start/end: {b_start:.3f} -> {b_end:.3f} ms")
        write_csv(out_dir / "burnin.csv", burnin_rows, [
            "round", "order_seed", "order_pos", "arch_idx", "arch_id", "name", "macs_m", "blocks",
            "iters", "warmup", "probe_ms", "exec_ms", "e2e_ms"
        ])
        write_csv(out_dir / "burnin_anchor.csv", burnin_anchor_rows, [
            "round", "point", "arch_idx", "arch_id", "name", "macs_m", "iters", "warmup", "probe_ms", "exec_ms", "e2e_ms"
        ])
        write_csv(out_dir / "stabilization.csv", stabilization_rows, [
            "phase", "sample", "elapsed_s", "exec_ms", "iters", "warmup", "probe_ms", "window_spread_pct"
        ])
        save_state("IN_PROGRESS", burn, completed_recorded)
        print(f"    checkpoint saved after burn-in {burn}")
        if args.cool_s > 0:
            print(f"    post-burn-in recovery {args.cool_s:.0f}s...")
            time.sleep(args.cool_s)

    # If CUDA burn-in was used, prospectively re-establish the readiness criterion before
    # the first recorded round. This keeps recorded round 1 comparable to later rounds.
    if device.type == "cuda" and args.burn_in_rounds > 0 and completed_recorded == 0:
        ready = wait_for_cuda_stability(
            net, anchor_meta, device, args, iter_cache, stabilization_rows, phase="recorded_round_1_start"
        )
        if not ready:
            write_csv(out_dir / "stabilization.csv", stabilization_rows, [
                "phase", "sample", "elapsed_s", "exec_ms", "iters", "warmup", "probe_ms", "window_spread_pct"
            ])
            fail("CUDA did not reach the predefined performance-state stability gate before recorded round 1")

    for rnd in range(completed_recorded + 1, args.rounds + 1):
        if device.type == "cuda" and rnd > 1:
            ready = wait_for_cuda_stability(
                net, anchor_meta, device, args, iter_cache, stabilization_rows, phase=f"round_{rnd}_start"
            )
            if not ready:
                write_csv(out_dir / "stabilization.csv", stabilization_rows, [
                    "phase", "sample", "elapsed_s", "exec_ms", "iters", "warmup", "probe_ms", "window_spread_pct"
                ])
                fail(f"CUDA did not reach the predefined performance-state stability gate before round {rnd}")
        order = list(range(len(arch_meta)))
        order_seed = args.seed * 1000 + rnd
        random.Random(order_seed).shuffle(order)
        print(f"\n--- round {rnd}/{args.rounds} | order seed={order_seed} | elapsed={time.time()-session_start:.0f}s ---")
        a_start = measure_anchor(rnd, "start", anchor_rows)
        vals = [None] * len(arch_meta)
        for pos, idx in enumerate(order, 1):
            m = arch_meta[idx]
            metrics, iters, warmup, probe_ms = measure_once(net, m["arch"], device, args, iter_cache, idx)
            vals[idx] = metrics["exec_ms"]
            round_rows.append({
                "round": rnd,
                "order_seed": order_seed,
                "order_pos": pos,
                "arch_idx": idx,
                "arch_id": m["arch_id"],
                "name": m["name"],
                "macs_m": round(m["macs_m"], 4),
                "blocks": m["blocks"],
                "iters": iters,
                "warmup": warmup,
                "probe_ms": round(probe_ms, 6),
                "exec_ms": round(metrics["exec_ms"], 6),
                "e2e_ms": "" if metrics["e2e_ms"] is None else round(metrics["e2e_ms"], 6),
            })
            if pos == len(order) // 2:
                measure_anchor(rnd, "mid", anchor_rows)
            if pos % 10 == 0 or pos == len(order):
                print(f"    {pos}/{len(order)} measured")
        a_end = measure_anchor(rnd, "end", anchor_rows)
        per_round_exec.append(vals)
        print(f"    anchor start/end: {a_start:.3f} -> {a_end:.3f} ms")
        write_csv(out_dir / "rounds.csv", round_rows, [
            "round", "order_seed", "order_pos", "arch_idx", "arch_id", "name", "macs_m", "blocks",
            "iters", "warmup", "probe_ms", "exec_ms", "e2e_ms"
        ])
        write_csv(out_dir / "anchor.csv", anchor_rows, [
            "round", "point", "arch_idx", "arch_id", "name", "macs_m", "iters", "warmup", "probe_ms", "exec_ms", "e2e_ms"
        ])
        write_csv(out_dir / "stabilization.csv", stabilization_rows, [
            "phase", "sample", "elapsed_s", "exec_ms", "iters", "warmup", "probe_ms", "window_spread_pct"
        ])
        save_state("IN_PROGRESS", args.burn_in_rounds, rnd)
        print(f"    checkpoint saved after recorded round {rnd}")
        if rnd < args.rounds and args.cool_s > 0:
            print(f"    cooling {args.cool_s:.0f}s...")
            time.sleep(args.cool_s)

    # Aggregate summary.
    summary_rows = []
    for idx, m in enumerate(arch_meta):
        vals = [r[idx] for r in per_round_exec]
        med = statistics.median(vals)
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        summary_rows.append({
            "arch_idx": idx,
            "arch_id": m["arch_id"],
            "name": m["name"],
            "macs_m": round(m["macs_m"], 4),
            "blocks": m["blocks"],
            "exec_median_ms": round(med, 6),
            "exec_std_ms": round(sd, 6),
            "exec_cv_pct": round((sd / med * 100.0) if med else 0.0, 4),
            **{f"exec_r{r+1}_ms": round(vals[r], 6) for r in range(len(vals))},
        })

    taus = per_round_tau(macs, per_round_exec)
    tau_spread = max(taus) - min(taus) if taus else float("nan")
    agreements = inter_round_agreement(per_round_exec)
    mean_agreement = statistics.mean(agreements) if agreements else 1.0
    anchor_vals = [float(r["exec_ms"]) for r in anchor_rows]
    anchor_drift_pct = ((max(anchor_vals) - min(anchor_vals)) / min(anchor_vals) * 100.0) if anchor_vals else 0.0

    # Canonical paper statistic: one latency per architecture, defined prospectively as the
    # median across all randomized rounds. Per-round tau remains a stability diagnostic; it is
    # not averaged to obtain the reported MACs-vs-latency correlation.
    median_latencies = [float(r["exec_median_ms"]) for r in summary_rows]
    blocks = [int(r["blocks"]) for r in summary_rows]
    aggregate_tau_macs = kendall_tau(macs, median_latencies)
    aggregate_tau_blocks = kendall_tau(blocks, median_latencies)
    ci_lo, ci_hi, ci_valid_reps = bootstrap_kendall_ci(
        macs, median_latencies, reps=args.bootstrap_reps, seed=args.bootstrap_seed
    )

    # The strict session gate remains unchanged and is kept separate from the aggregate statistic.
    # This prevents a post-hoc change in acceptance rules while still making the paper statistic
    # available directly from the original measurement command.
    accepted = bool(tau_spread <= args.tau_tol and mean_agreement >= args.min_agreement)

    print("\n" + "=" * 76)
    print("SESSION DIAGNOSTICS [exec_ms]")
    print("=" * 76)
    print("  per-round Kendall tau (MACs vs latency): " + ", ".join(f"{x:.3f}" for x in taus))
    print(f"  tau spread: {tau_spread:.3f} (gate <= {args.tau_tol})")
    print(f"  mean inter-round rank agreement: {mean_agreement:.3f} (gate >= {args.min_agreement})")
    print(f"  anchor drift: {anchor_drift_pct:.1f}% (informational threshold {args.max_anchor_drift}%)")
    print("-" * 76)
    print("AGGREGATE PAPER STATISTIC [median latency across all rounds]")
    print(f"  Kendall tau (MACs vs median latency):   {aggregate_tau_macs:.3f}")
    print(f"  bootstrap 95% CI:                       [{ci_lo:.3f}, {ci_hi:.3f}] ")
    print(f"  Kendall tau (blocks vs median latency): {aggregate_tau_blocks:.3f}")
    print(f"  bootstrap reps: {ci_valid_reps}/{args.bootstrap_reps} valid | seed={args.bootstrap_seed}")
    print("=" * 76)
    print("SESSION ACCEPTED" if accepted else "SESSION REJECTED BY STRICT RANK-STABILITY GATE")
    print("=" * 76)

    write_csv(out_dir / "burnin.csv", burnin_rows, [
        "round", "order_seed", "order_pos", "arch_idx", "arch_id", "name", "macs_m", "blocks",
        "iters", "warmup", "probe_ms", "exec_ms", "e2e_ms"
    ])
    write_csv(out_dir / "burnin_anchor.csv", burnin_anchor_rows, [
        "round", "point", "arch_idx", "arch_id", "name", "macs_m", "iters", "warmup", "probe_ms", "exec_ms", "e2e_ms"
    ])
    write_csv(out_dir / "rounds.csv", round_rows, [
        "round", "order_seed", "order_pos", "arch_idx", "arch_id", "name", "macs_m", "blocks",
        "iters", "warmup", "probe_ms", "exec_ms", "e2e_ms"
    ])
    write_csv(out_dir / "anchor.csv", anchor_rows, [
        "round", "point", "arch_idx", "arch_id", "name", "macs_m", "iters", "warmup", "probe_ms", "exec_ms", "e2e_ms"
    ])
    write_csv(out_dir / "stabilization.csv", stabilization_rows, [
        "phase", "sample", "elapsed_s", "exec_ms", "iters", "warmup", "probe_ms", "window_spread_pct"
    ])
    summary_fields = [
        "arch_idx", "arch_id", "name", "macs_m", "blocks", "exec_median_ms", "exec_std_ms", "exec_cv_pct"
    ] + [f"exec_r{r}_ms" for r in range(1, args.rounds + 1)]
    write_csv(out_dir / "summary.csv", summary_rows, summary_fields)

    provenance = {
        "schema_version": "latfacenas-pc-final-validation-v1.0",
        "protocol_version": "latfacenas-final-hardware-validation-v1.0",
        "started_at_utc": started_at,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "accepted": accepted,
        "measurement_quality": "stable" if accepted else "noise_limited",
        "strict_rank_stability_is_diagnostic": True,
        "device": args.device,
        "pool_count": len(items),
        "pool_sha256": sha256_file(args.archs),
        "checkpoint_path": str(ckpt_path.resolve()),
        "checkpoint_sha256": sha256_file(ckpt_path),
        "checkpoint_epoch_field": checkpoint_epoch,
        "config": {
            "recorded_rounds": args.rounds,
            "burn_in_rounds": args.burn_in_rounds,
            "total_executed_rounds": args.rounds + args.burn_in_rounds,
            "cool_s": args.cool_s,
            "seed": args.seed,
            "target_ms": args.target_ms,
            "min_iters": args.min_iters,
            "max_iters": args.max_iters,
            "warmup_frac": args.warmup_frac,
            "min_warmup": args.min_warmup,
            "threads": torch.get_num_threads(),
            "also_e2e": bool(args.also_e2e and args.device == "cuda"),
            "e2e_iters": args.e2e_iters,
            "anchor_idx": anchor_idx if anchor_idx >= 0 else None,
            "fixed_anchor_arch_id": anchor_meta["arch_id"],
            "fixed_anchor_source": anchor_meta.get("source_path"),
            "fixed_anchor_source_sha256": anchor_meta.get("source_sha256"),
            "tau_tol": args.tau_tol,
            "min_agreement": args.min_agreement,
            "max_anchor_drift": args.max_anchor_drift,
            "bootstrap_reps": args.bootstrap_reps,
            "bootstrap_seed": args.bootstrap_seed,
            "reported_latency_statistic": "median_across_recorded_rounds",
            "burn_in_excluded_from_all_statistics": True,
            "cuda_precondition_s": args.cuda_precondition_s if args.device == "cuda" else None,
            "stability_samples": args.stability_samples if args.device == "cuda" else None,
            "stability_spread_pct": args.stability_spread_pct if args.device == "cuda" else None,
            "stability_interval_s": args.stability_interval_s if args.device == "cuda" else None,
            "stability_max_wait_s": args.stability_max_wait_s if args.device == "cuda" else None,
            "stability_target_ms": args.stability_target_ms if args.device == "cuda" else None,
        },
        "diagnostics": {
            "per_round_kendall_tau_macs_latency": taus,
            "tau_spread": tau_spread,
            "pairwise_round_kendall_tau": agreements,
            "mean_inter_round_agreement": mean_agreement,
            "anchor_drift_pct": anchor_drift_pct,
            "aggregate_kendall_tau_macs_median_latency": aggregate_tau_macs,
            "aggregate_kendall_tau_blocks_median_latency": aggregate_tau_blocks,
            "aggregate_kendall_tau_macs_bootstrap95": [ci_lo, ci_hi],
            "aggregate_bootstrap_valid_reps": ci_valid_reps,
            "strict_rank_stability_gate_passed": accepted,
        },
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "elapsed_minutes": (time.time() - session_start) / 60.0,
    }
    (out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    save_state("COMPLETE", args.burn_in_rounds, args.rounds)

    print(f"\n[saved] {out_dir / 'burnin.csv'}")
    print(f"[saved] {out_dir / 'burnin_anchor.csv'}")
    print(f"[saved] {out_dir / 'rounds.csv'}")
    print(f"[saved] {out_dir / 'anchor.csv'}")
    print(f"[saved] {out_dir / 'summary.csv'}")
    print(f"[saved] {out_dir / 'stabilization.csv'}")
    print(f"[saved] {out_dir / 'provenance.json'}")
    print(f"[i] total session time: {provenance['elapsed_minutes']:.1f} min")

    if not accepted:
        print(
            "[warning] strict rank-stability gate did not pass; measurement evidence is complete "
            "and retained as noise-limited. Do not relabel this session as a strict PASS."
        )


if __name__ == "__main__":
    main()
