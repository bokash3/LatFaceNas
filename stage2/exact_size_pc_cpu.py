"""
PC-CPU: supernet path versus exact-size networks (exploratory; not specified in the analysis plan).

Question: all PC-CPU latencies of the article were measured through SuperNet.forward (weight slicing). Does timing the
same architectures as exact-size networks change (i) their ranking by MACs and by the predictor, (ii) the pre-specified
rule on PC-CPU, and (iii) the PC-CPU speed-ups against published models (Table 5)?

Same laptop and protocol as the PC-CPU validation session (measurement/final_validation_protocol.json, "pc"):
eager PyTorch on the CPU, 8 threads, batch 1, fp32, 1 x 3 x 112 x 112 input, 1 burn-in + 15 recorded rounds,
iterations calibrated once per (architecture, path) to about 5 s, 15% warm-up, wall clock around the loop
(as measurement/pc/benchmark_pc.py time_cpu), 90 s cooling between rounds, random order of (architecture, path) cells
in every round, fixed anchor (frozen pool, id 5776f7f65fad) timed on the supernet path at the start, middle and end of
every round; latency = median over recorded rounds.
Paths: supernet_eager = SuperNet.forward(x, arch) with the trained checkpoint (replicates the article);
       standalone_eager = the exact-size network (stage2/standalone_model.py) holding the same trained weights
                          (load_from_supernet), so both paths compute the same function.
Pools: frozen42 (profiling pool) and the PC-CPU validation pool (65 finalists).

usage (repository root, main environment):
  python stage2/exact_size_pc_cpu.py --supernet checkpoints/epoch_7.pt --smoke      # 3 archs, 1 short round
  python stage2/exact_size_pc_cpu.py --supernet checkpoints/epoch_7.pt              # full session, resumable
  python stage2/exact_size_pc_cpu.py --analyze                                       # report + wide files
"""
from __future__ import annotations

import argparse, csv, json, os, platform, random, sys, time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from latfacenas.architecture import architecture_id  # noqa: E402
from latfacenas.macs import subnet_macs  # noqa: E402
from latfacenas.search_space import SpaceConfig, SuperNet  # noqa: E402
from standalone_model import StandaloneSubnet, load_from_supernet  # noqa: E402

FIELDS = ["round", "pos", "pool", "arch_id", "name", "macs_m", "blocks", "mode", "iters", "warmup", "latency_ms", "timestamp"]
ANCHOR_PREFIX = "5776f7f65fad"
MODES = ["supernet_eager", "standalone_eager"]


def load_pools(which):
    out = {}
    if "frozen42" in which:
        for e in json.load(open(ROOT / "frozen" / "diverse_archs.json", encoding="utf-8-sig"))["pareto"]:
            a = architecture_id(e["arch"])
            out[a] = {"arch_id": a, "arch": e["arch"], "name": e["name"], "pool": "frozen42"}
    if "validation" in which:
        for e in json.load(open(ROOT / "results" / "stage2" / "latency" / "pools" / "pc_cpu.json", encoding="utf-8-sig"))["pareto"]:
            if e["arch_id"] in out:
                out[e["arch_id"]]["pool"] += "+validation"; continue
            out[e["arch_id"]] = {"arch_id": e["arch_id"], "arch": e["arch"], "name": e.get("name", e["arch_id"][:12]), "pool": "validation"}
    for v in out.values():
        v["macs_m"] = subnet_macs(v["arch"]); v["blocks"] = int(sum(v["arch"]["depths"]))
    return out


class Cell:
    @torch.no_grad()
    def __init__(self, mode, arch, sup):
        self.x = torch.randn(1, 3, 112, 112)
        if mode == "supernet_eager":
            self.fn = lambda: sup(self.x, arch)
        else:
            self.m = StandaloneSubnet(arch).eval()
            load_from_supernet(self.m, sup)
            self.fn = lambda: self.m(self.x)

    @torch.no_grad()
    def loop(self, n):
        for _ in range(n): self.fn()

    @torch.no_grad()
    def calibrate(self, target_ms, lo, hi):      # as benchmark_pc.calibrate: 3 warm-up, 5 timed
        self.loop(3); t0 = time.perf_counter(); self.loop(5)
        per = (time.perf_counter() - t0) * 1000.0 / 5.0
        return max(lo, min(hi, int(target_ms / max(per, 1e-6))))

    @torch.no_grad()
    def time(self, iters, warmup):               # as benchmark_pc.time_cpu
        self.loop(warmup); t0 = time.perf_counter(); self.loop(iters)
        return (time.perf_counter() - t0) * 1000.0 / iters


def measure(args):
    torch.set_num_threads(args.threads)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    pools = load_pools(args.pools.split(","))
    ids = sorted(pools)
    anchor = next(a for a in pools if a.startswith(ANCHOR_PREFIX))
    if args.smoke:
        ids = ids[:3]; args.rounds = 1; args.burn_in_rounds = 0; args.target_ms = min(args.target_ms, 300.0); args.cool_s = 0
    sup = SuperNet(SpaceConfig())
    if args.supernet:
        ck = torch.load(args.supernet, map_location="cpu")
        sup.load_state_dict(ck["net"])
    elif not args.smoke:
        raise SystemExit("--supernet is required for a full session (the article's PC-CPU latencies used the trained weights)")
    sup.eval()
    pre = "smoke_" if args.smoke else ""
    rows_path = out / f"{pre}rounds_{args.tag}.csv"
    done = set()
    if rows_path.exists():
        for r in csv.DictReader(open(rows_path, encoding="utf-8")):
            done.add((int(r["round"]), r["arch_id"] if r["pool"] != "anchor" else f"anchor{r['pos']}", r["mode"]))
    new = not rows_path.exists()
    f = open(rows_path, "a", newline="", encoding="utf-8"); w = csv.DictWriter(f, fieldnames=FIELDS)
    if new: w.writeheader()
    prov = {"started_utc": datetime.now(timezone.utc).isoformat(), "python": sys.version, "torch": torch.__version__,
            "threads": torch.get_num_threads(), "platform": platform.platform(),
            "cpu": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()), "machine": platform.node(),
            "checkpoint": str(args.supernet), "modes": MODES, "n_archs": len(ids), "pools": args.pools,
            "protocol": {k: getattr(args, k) for k in ("burn_in_rounds", "rounds", "target_ms", "min_iters", "max_iters",
                                                        "warmup_frac", "min_warmup", "cool_s", "threads", "seed")},
            "tag": args.tag}
    json.dump(prov, open(out / f"{pre}provenance_{args.tag}.json", "w"), indent=1)
    iters = {}
    total = args.burn_in_rounds + args.rounds
    for rnd in range(1 - args.burn_in_rounds, args.rounds + 1):          # burn-in rounds are <= 0
        cells = [(a, m) for a in ids for m in MODES]
        random.Random(args.seed + 1000 * (rnd + args.burn_in_rounds)).shuffle(cells)
        third = len(cells) // 2
        plan = [("anchor", 0)] + [("cell", c) for c in cells[:third]] + [("anchor", 1)] + [("cell", c) for c in cells[third:]] + [("anchor", 2)]
        if all(((rnd, f"anchor{p}", "supernet_eager") in done) if k == "anchor" else ((rnd, p[0], p[1]) in done) for k, p in plan):
            continue
        print(f"[round {rnd} of {args.rounds} recorded ({args.burn_in_rounds} burn-in)] {len(cells)} cells", flush=True)
        for pos, (kind, p) in enumerate(plan):
            if kind == "anchor":
                aid, mode, key = anchor, "supernet_eager", f"anchor{p}"
                if (rnd, key, mode) in done: continue
                pool = "anchor"
            else:
                (aid, mode) = p; key = aid; pool = pools[aid]["pool"]
                if (rnd, key, mode) in done: continue
            c = Cell(mode, pools[aid]["arch"], sup)
            if (aid, mode) not in iters:
                iters[(aid, mode)] = c.calibrate(args.target_ms, args.min_iters, args.max_iters)
            n = iters[(aid, mode)]; wu = max(args.min_warmup, int(n * args.warmup_frac))
            lat = c.time(n, wu)
            w.writerow({"round": rnd, "pos": p if kind == "anchor" else pos, "pool": pool, "arch_id": aid,
                        "name": pools[aid]["name"], "macs_m": round(pools[aid]["macs_m"], 6), "blocks": pools[aid]["blocks"],
                        "mode": mode, "iters": n, "warmup": wu, "latency_ms": round(lat, 6),
                        "timestamp": datetime.now().isoformat(timespec="seconds")})
            f.flush(); del c
        if args.cool_s > 0 and rnd < args.rounds:
            print(f"  cooling {args.cool_s:.0f} s", flush=True); time.sleep(args.cool_s)
    f.close()
    print(f"[saved] {rows_path}")


# ------------------------------------------------------------------ analysis
def taub(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    dx = np.sign(x[:, None] - x[None, :]); dy = np.sign(y[:, None] - y[None, :])
    iu = np.triu_indices(len(x), 1); dx, dy = dx[iu], dy[iu]
    nx, ny = np.sum(dx != 0), np.sum(dy != 0)
    return float(np.sum(dx * dy) / np.sqrt(nx * ny)) if nx and ny else float("nan")


def analyze(args):
    out = Path(args.out)
    excl = {int(v) for v in args.exclude_rounds.split(",")} if args.exclude_rounds else set()
    rows = [r for r in csv.DictReader(open(out / f"rounds_{args.tag}.csv", encoding="utf-8")) if int(r["round"]) >= 1 and int(r["round"]) not in excl]
    sfx = "_excl" + "-".join(str(v) for v in sorted(excl)) if excl else ""
    pools = load_pools(args.pools.split(","))
    lat = {}
    for r in rows:
        if r["pool"] == "anchor": continue
        lat.setdefault((r["arch_id"], r["mode"]), {})[int(r["round"])] = float(r["latency_ms"])
    rounds = sorted({int(r["round"]) for r in rows})
    med = {k: float(np.median(list(v.values()))) for k, v in lat.items()}
    pred = {}
    pool_doc = json.load(open(ROOT / "results" / "stage2" / "latency" / "pools" / "pc_cpu.json", encoding="utf-8-sig"))
    for path in pool_doc["fronts"].values():
        for e in json.load(open(ROOT / path, encoding="utf-8-sig"))["pareto"]:
            pred.setdefault(e["arch_id"], e.get("predicted_latency_ms_by_target", {}).get("PC-torch-cpu", e.get("predicted_latency_ms")))
    old = {}
    sp = ROOT / "results" / "stage2" / "latency" / "pc_cpu" / "summary.csv"
    if sp.exists():
        old = {r["arch_id"]: float(r["exec_median_ms"]) for r in csv.DictReader(open(sp, encoding="utf-8-sig"))}
    rng = np.random.default_rng(2025)
    lines = [f"PC-CPU supernet path vs exact-size networks (exploratory). Session '{args.tag}': {len(rounds)} recorded rounds"
             + (f" (excluded: {sorted(excl)}, documented deviation)" if excl else "") + "."]
    anc = [float(r["latency_ms"]) for r in rows if r["pool"] == "anchor"]
    if anc:
        per_round = [np.mean([float(r["latency_ms"]) for r in rows if r["pool"] == "anchor" and int(r["round"]) == k]) for k in rounds]
        lines.append(f"anchor (supernet path): median {np.median(anc):.3f} ms; CV of per-round means {100 * np.std(per_round) / np.mean(per_round):.1f}%")
    for pool in ("frozen42", "validation"):
        ids = [a for a, v in pools.items() if pool in v["pool"] and all((a, m) in med for m in MODES)]
        if not ids: continue
        macs = np.array([pools[a]["macs_m"] for a in ids]); blocks = np.array([pools[a]["blocks"] for a in ids], float)
        Y = {m: np.array([med[(a, m)] for a in ids]) for m in MODES}
        lines.append(f"\n== pool {pool} (n={len(ids)})")
        B = [rng.integers(0, len(ids), len(ids)) for _ in range(2000)]
        for m in MODES:
            s = f"  {m:17s} median {np.median(Y[m]):7.3f} ms (range {Y[m].min():.2f}-{Y[m].max():.2f}) | MACs tau-b {taub(macs, Y[m]):.3f} | blocks {taub(blocks, Y[m]):.3f}"
            if pool == "validation":
                p = np.array([pred[a] for a in ids]); s += f" | predictor {taub(p, Y[m]):.3f}"
            lines.append(s)
        d = np.array([taub(macs[b], Y["standalone_eager"][b]) - taub(macs[b], Y["supernet_eager"][b]) for b in B])
        lines.append(f"  paired difference in MACs tau-b, exact-size - supernet path: {taub(macs, Y['standalone_eager']) - taub(macs, Y['supernet_eager']):+.3f} "
                     f"[{np.nanpercentile(d, 2.5):+.3f}, {np.nanpercentile(d, 97.5):+.3f}]")
        if pool == "validation":
            p = np.array([pred[a] for a in ids])
            d = np.array([taub(p[b], Y["standalone_eager"][b]) - taub(p[b], Y["supernet_eager"][b]) for b in B])
            lines.append(f"  paired difference in predictor tau-b, exact-size - supernet path: {taub(p, Y['standalone_eager']) - taub(p, Y['supernet_eager']):+.3f} "
                         f"[{np.nanpercentile(d, 2.5):+.3f}, {np.nanpercentile(d, 97.5):+.3f}]")
        ratio = Y["supernet_eager"] / Y["standalone_eager"]
        from scipy.stats import spearmanr
        lines.append(f"  supernet/exact latency ratio: median {np.median(ratio):.3f} (range {ratio.min():.3f}-{ratio.max():.3f}); "
                     f"Spearman rho with blocks {spearmanr(ratio, blocks).statistic:+.2f}, with MACs {spearmanr(ratio, macs).statistic:+.2f}")
        lines.append(f"  tau-b between the two paths: {taub(Y['supernet_eager'], Y['standalone_eager']):.3f}")
        com = [i for i, a in enumerate(ids) if a in old]
        if pool == "validation" and com:
            o = np.array([old[ids[i]] for i in com]); s_ = Y["supernet_eager"][com]
            lines.append(f"  reproduction of the article's PC-CPU session (supernet path, {len(com)} archs): new/old median ratio "
                         f"{np.mean(s_ / o):.3f} (range {np.min(s_ / o):.3f}-{np.max(s_ / o):.3f}); tau-b {taub(s_, o):.3f}")
    for m in MODES:      # wide per-round file in the layout of results/stage2/latency/<t>/summary.csv for rule_robustness.py
        ids = [a for a, v in pools.items() if "validation" in v["pool"] and (a, m) in lat]
        with open(out / f"wide_{m}_{args.tag}{sfx}.csv", "w", newline="", encoding="utf-8") as fw:
            ww = csv.writer(fw); ww.writerow(["arch_id", "macs_m", "exec_median_ms"] + [f"exec_r{k}_ms" for k in rounds])
            for a in ids:
                ww.writerow([a, pools[a]["macs_m"], med[(a, m)]] + [lat[(a, m)].get(k, "") for k in rounds])
    ctl = "b4d202d3f9d1"      # fastest PC-CPU front member used as session control in Table 5
    hit = [a for a in pools if a.startswith(ctl)]
    if hit and all((hit[0], m) in med for m in MODES):
        lines.append(f"\nTable 5 control {ctl} (fastest PC-CPU front member): supernet {med[(hit[0], 'supernet_eager')]:.3f} ms, "
                     f"exact-size {med[(hit[0], 'standalone_eager')]:.3f} ms, ratio {med[(hit[0], 'supernet_eager')] / med[(hit[0], 'standalone_eager')]:.3f}")
    txt = "\n".join(lines); print(txt)
    open(out / f"report_{args.tag}{sfx}.txt", "w", encoding="utf-8").write(txt + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--supernet", default=None)
    ap.add_argument("--out", default=str(ROOT / "results" / "stage2" / "exact_pc_cpu"))
    ap.add_argument("--pools", default="frozen42,validation")
    ap.add_argument("--burn-in-rounds", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--target-ms", type=float, default=5000.0)
    ap.add_argument("--min-iters", type=int, default=20)
    ap.add_argument("--max-iters", type=int, default=3000)
    ap.add_argument("--warmup-frac", type=float, default=0.15)
    ap.add_argument("--min-warmup", type=int, default=20)
    ap.add_argument("--cool-s", type=float, default=90.0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--tag", default="full")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--exclude-rounds", default="", help="analysis only: comma list of recorded rounds to leave out (documented deviation)")
    args = ap.parse_args()
    analyze(args) if args.analyze else measure(args)


if __name__ == "__main__":
    main()
