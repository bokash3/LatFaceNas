"""
PC-CUDA: why does eager PyTorch rank latency by depth? (exploratory; not specified in the analysis plan)

Part 1, clocks. The runtime check timed PyTorch paths with CUDA events and ONNX Runtime paths with the wall clock.
Here every PyTorch measurement of the 42 profiling architectures (exact-size network, eager and CUDA Graph) is timed
with both clocks around the same loop (synchronize, perf_counter + start event, loop, end event, synchronize,
perf_counter), so the two clocks can be compared directly.

Part 2, launch-bound test (torch.profiler records no GPU kernels on this Windows build, so none is used). For every
profiling architecture: eager latency and CUDA Graph latency of the exact-size network (CUDA events), the number of
kernels in one forward pass (nodes of its CUDA Graph, cudaGraphDebugDotPrint) and the CPU time needed to issue a forward
pass without waiting for the GPU. If eager latency is bound by per-operator launches, the CPU dispatch time is close to
the eager latency, the GPU work alone (graph replay) is a small part of it, and eager latency grows with the number of
kernels rather than with MACs; the deep-shallow pair of the article (17 blocks, 219.8 M MACs; 5 blocks, 237.7 M) is
listed separately.

Batch 1, fp32, random weights (latency does not depend on weight values), BatchNorm in eval mode.
usage (repository root; the environment of the runtime check, e.g. latort):
  python stage2/profile_deep_shallow.py            # about 15 minutes
  python stage2/profile_deep_shallow.py --smoke    # 3 architectures, short loops
"""
from __future__ import annotations

import argparse, json, platform, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from latfacenas.macs import subnet_macs  # noqa: E402
from latfacenas.search_space import SpaceConfig, SuperNet  # noqa: E402
from standalone_model import StandaloneSubnet  # noqa: E402


def taub(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    dx = np.sign(x[:, None] - x[None, :]); dy = np.sign(y[:, None] - y[None, :])
    iu = np.triu_indices(len(x), 1); dx, dy = dx[iu], dy[iu]
    nx, ny = np.sum(dx != 0), np.sum(dy != 0)
    return float(np.sum(dx * dy) / np.sqrt(nx * ny)) if nx and ny else float("nan")


class Path_:
    @torch.no_grad()
    def __init__(self, mode, arch, sup, dev):
        self.x = torch.randn(1, 3, 112, 112, device=dev)
        if mode == "supernet_eager":
            self.fn = lambda: sup(self.x, arch)
        else:
            self.m = StandaloneSubnet(arch).to(dev).eval()
            if mode == "standalone_eager":
                self.fn = lambda: self.m(self.x)
            else:
                s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(3): self.m(self.x)
                torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
                self.g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.g):
                    self.y = self.m(self.x)
                self.fn = self.g.replay

    @torch.no_grad()
    def loop(self, n):
        for _ in range(n): self.fn()

    @torch.no_grad()
    def both_clocks(self, n, warmup):
        self.loop(warmup); torch.cuda.synchronize()
        st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter(); st.record(); self.loop(n); en.record(); torch.cuda.synchronize(); t1 = time.perf_counter()
        return st.elapsed_time(en) / n, (t1 - t0) * 1000.0 / n

    @torch.no_grad()
    def calibrate(self, target_ms):
        self.loop(5); torch.cuda.synchronize(); t0 = time.perf_counter(); self.loop(20); torch.cuda.synchronize()
        return max(50, int(target_ms / max((time.perf_counter() - t0) * 1000.0 / 20, 1e-4)))


def graph_kernels(m, x):
    """kernel nodes of the CUDA Graph of one forward pass (cudaGraphDebugDotPrint), i.e. the kernels eager mode launches"""
    import tempfile, os
    g = torch.cuda.CUDAGraph(); g.enable_debug_mode()
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3): m(x)
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    with torch.cuda.graph(g):
        m(x)
    fd, path = tempfile.mkstemp(suffix=".dot"); os.close(fd)
    g.debug_dump(path)
    txt = open(path, encoding="utf-8", errors="ignore").read(); os.remove(path)
    import re
    return sum(1 for _, body in re.findall(r'"?(\w+)"?\s*\[(.*?)\];', txt, flags=re.S) if "KERNEL" in body.upper())


def aten_ops(m, x):
    """aten operators dispatched in one forward pass (each launches one or more kernels in eager mode)"""
    from torch.utils._python_dispatch import TorchDispatchMode

    class Count(TorchDispatchMode):
        n = 0
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            Count.n += 1
            return func(*args, **(kwargs or {}))
    with torch.no_grad(), Count():
        m(x)
    torch.cuda.synchronize()
    return Count.n


@torch.no_grad()
def dispatch_ms(fn, k=3, reps=50):
    """CPU time to issue k forward passes without waiting for the GPU (queue kept short), per forward pass"""
    out = []
    for _ in range(reps):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(k): fn()
        out.append((time.perf_counter() - t0) * 1000.0 / k)
    torch.cuda.synchronize()
    return float(np.median(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "results" / "stage2" / "profile_pc_cuda"))
    ap.add_argument("--target-ms", type=float, default=2000.0)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    assert torch.cuda.is_available(), "CUDA is required"
    dev = torch.device("cuda"); out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    sup = SuperNet(SpaceConfig()).to(dev).eval()
    pool = json.load(open(ROOT / "frozen" / "diverse_archs.json", encoding="utf-8-sig"))["pareto"]
    archs = [(e["name"], e["arch"], subnet_macs(e["arch"]), sum(e["arch"]["depths"])) for e in pool]
    if args.smoke: archs = archs[:3]; args.target_ms = 200.0; args.repeats = 1
    lines = [f"PC-CUDA clocks and launch-bound test (exploratory). GPU {torch.cuda.get_device_name(0)}; torch {torch.__version__}, "
             f"CUDA {torch.version.cuda}; {platform.platform()}"]
    res = {"clock": {}, "profile": {}}

    # Part 1: both clocks around the same loop
    for mode in ("standalone_eager", "cudagraph"):
        ev, wc = [], []
        for name, a, _, _ in archs:
            p = Path_(mode, a, sup, dev); n = p.calibrate(args.target_ms)
            r = [p.both_clocks(n, max(20, n // 7)) for _ in range(args.repeats)]
            ev.append(float(np.median([x[0] for x in r]))); wc.append(float(np.median([x[1] for x in r])))
            del p; torch.cuda.empty_cache()
        ratio = np.array(wc) / np.array(ev); macs = [x[2] for x in archs]
        lines.append(f"\n[clocks] {mode:17s} n={len(archs)}: wall/event ratio median {np.median(ratio):.4f} (range {ratio.min():.4f}-{ratio.max():.4f}); "
                     f"tau-b(event, wall) {taub(ev, wc):.3f}; MACs tau-b event {taub(macs, ev):.3f} / wall {taub(macs, wc):.3f}")
        res["clock"][mode] = {"names": [x[0] for x in archs], "event_ms": ev, "wall_ms": wc}

    # Part 2: launch-bound test on every profiling architecture (no CUPTI needed)
    rows = []; err = "no kernel node found in the CUDA Graph dump"
    for name, a, macs, blocks in archs:
        e = Path_("standalone_eager", a, sup, dev); g = Path_("cudagraph", a, sup, dev)
        ne, ng = e.calibrate(args.target_ms), g.calibrate(args.target_ms)
        le = float(np.median([e.both_clocks(ne, max(20, ne // 7))[0] for _ in range(args.repeats)]))
        lg = float(np.median([g.both_clocks(ng, max(20, ng // 7))[0] for _ in range(args.repeats)]))
        try:
            nk = graph_kernels(e.m, e.x)
        except Exception as ex:          # debug dump not available in this build
            nk = None; err = repr(ex)
        rows.append({"name": name, "macs_m": macs, "blocks": blocks, "eager_ms": le, "graph_ms": lg,
                     "kernels": nk, "aten_ops": aten_ops(e.m, e.x), "dispatch_ms": dispatch_ms(e.fn)})
        del e, g; torch.cuda.empty_cache()
    res["launch"] = rows
    E_ = np.array([r["eager_ms"] for r in rows]); G_ = np.array([r["graph_ms"] for r in rows]); D_ = np.array([r["dispatch_ms"] for r in rows])
    M_ = np.array([r["macs_m"] for r in rows]); Bk = np.array([r["blocks"] for r in rows], float)
    lines.append(f"\n[launch] exact-size eager, {len(rows)} profiling architectures: CPU dispatch time / eager latency median "
                 f"{np.median(D_ / E_):.2f} (range {np.min(D_ / E_):.2f}-{np.max(D_ / E_):.2f}); graph latency / eager latency median "
                 f"{np.median(G_ / E_):.2f} (range {np.min(G_ / E_):.2f}-{np.max(G_ / E_):.2f})")
    O_ = np.array([r["aten_ops"] for r in rows], float)
    A = np.vstack([np.ones_like(O_), O_]).T; coef, *_ = np.linalg.lstsq(A, E_, rcond=None)
    r2 = 1 - np.sum((E_ - A @ coef) ** 2) / np.sum((E_ - E_.mean()) ** 2)
    lines.append(f"[launch] aten operators per forward pass {O_.min():.0f}-{O_.max():.0f}; eager latency = {coef[0]:.3f} ms + "
                 f"{1000 * coef[1]:.1f} us x operators (R^2 {r2:.3f}); (eager - graph) per operator median {np.median((E_ - G_) / O_ * 1000):.1f} us")
    lines.append(f"[launch] tau-b with eager latency: MACs {taub(M_, E_):.3f}, blocks {taub(Bk, E_):.3f}, operators {taub(O_, E_):.3f}, CPU dispatch time {taub(D_, E_):.3f}; "
                 f"with graph latency: MACs {taub(M_, G_):.3f}, blocks {taub(Bk, G_):.3f}")
    if all(r["kernels"] for r in rows):
        K = np.array([r["kernels"] for r in rows], float)
        A = np.vstack([np.ones_like(K), K]).T; coef, *_ = np.linalg.lstsq(A, E_, rcond=None)
        r2 = 1 - np.sum((E_ - A @ coef) ** 2) / np.sum((E_ - E_.mean()) ** 2)
        per = (E_ - G_) / K * 1000.0
        lines.append(f"[launch] kernels per forward pass {K.min():.0f}-{K.max():.0f}; tau-b(kernels, eager latency) {taub(K, E_):.3f}; "
                     f"eager latency = {coef[0]:.3f} ms + {1000 * coef[1]:.1f} us x kernels (R^2 {r2:.3f}); "
                     f"(eager - graph) per kernel median {np.median(per):.1f} us (range {per.min():.1f}-{per.max():.1f})")
    else:
        lines.append(f"[launch] kernel count unavailable (CUDA Graph debug dump failed: {err})")
    for label, nb, mm in (("deep", 17, 219.8), ("shallow", 5, 237.7)):
        r = min((r for r in rows if r["blocks"] == nb), key=lambda r: abs(r["macs_m"] - mm), default=None)
        if r:
            lines.append(f"[pair] {label:7s} {r['name']} ({nb} blocks, {r['macs_m']:.1f} M): eager {r['eager_ms']:.3f} ms, graph {r['graph_ms']:.3f} ms, "
                         f"CPU dispatch {r['dispatch_ms']:.3f} ms, operators {r['aten_ops']}, kernels {r['kernels']}")
    txt = "\n".join(lines); print(txt)
    pre = "smoke_" if args.smoke else ""
    (out / f"{pre}report.txt").write_text(txt + "\n", encoding="utf-8")
    json.dump(res, open(out / f"{pre}profile.json", "w"), indent=1)


if __name__ == "__main__":
    main()
