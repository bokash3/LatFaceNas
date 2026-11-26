"""
PC-CUDA: does MACs fidelity recover when per-kernel launch overhead is removed?  (PROTOCOL.md section 12)

Exploratory experiment added after the main results, in response to the question whether the PC-CUDA result is
specific to PyTorch eager execution. Same laptop, same GPU, batch size 1, fp32, input 1 x 3 x 112 x 112.

Modes (each architecture is timed in every mode in the same round, in random mode order, so drift is shared):
  supernet_eager     SuperNet.forward(x, arch): the path used for all PC-CUDA latencies of the article (replication)
  standalone_eager   the exact-size network (stage2/standalone_model.py), eager PyTorch
  cudagraph          the same exact-size network captured once as a CUDA Graph and replayed: identical kernels,
                     but one launch per forward instead of one per operator (removes CPU launch overhead only)
  ort_cuda           ONNX Runtime, CUDA execution provider, all graph optimizations (operator fusion + no Python);
                     skipped automatically if onnxruntime-gpu is not installed or has no CUDA provider
  ort_trt            ONNX Runtime TensorRT provider, fp32 (only with --with-trt and if the provider is available)
  ort_cuda_graph     ort_cuda with the provider's CUDA Graph capture (enable_cuda_graph): same fused kernels, one launch per run
  ort_trt_graph      ort_trt with TensorRT CUDA Graph capture (trt_cuda_graph_enable)

Timing: per measurement, iterations calibrated to about --target-ms; warm-up 15%. PyTorch modes use CUDA events
around the whole loop (as benchmark_pc.py); ORT modes use the wall clock around the loop of synchronous runs with
inputs and outputs bound on the GPU (io_binding). Latency of an architecture = median over recorded rounds.
Weights are random (latency does not depend on weight values); BatchNorm in eval mode.

Pre-specified reading (written before running):
  If launch overhead explains the low MACs fidelity on PC-CUDA, Kendall tau(MACs, latency) on the 42-architecture
  profiling pool rises clearly under cudagraph (and ort_cuda) relative to eager -- towards the 0.82-0.93 seen on the
  other targets -- and the deep-shallow inversion (17-block 219.8 M vs 5-block 237.7 M MACs, 3.33x under eager) shrinks.
  If MACs tau stays near the eager value, the explanation in the article is wrong and must be revised.
  The paired difference tau(MACs, mode) - tau(MACs, standalone_eager) is reported with a 95% bootstrap interval
  over architectures (2,000 resamples, seed 2025). supernet_eager vs standalone_eager checks that the supernet's
  weight slicing is not what makes eager latency depth-bound.

usage (from the repository root; runner: stage2/run_runtime_experiments.ps1):
  defaults reproduce the PC protocol of the validation sessions (measurement/final_validation_protocol.json):
  1 burn-in + 15 recorded rounds, 5 s of timed iterations per measurement, 15% warm-up, 90 s preconditioning,
  readiness gate (4 anchor samples within 8%) before every round, 90 s cooling, random orders, median over rounds.
    python stage2/compiled_runtime_pc_cuda.py --smoke --tag full          # 3 archs, 1 short round
    python stage2/compiled_runtime_pc_cuda.py --tag full [--with-trt]     # full session, resumable
    python stage2/compiled_runtime_pc_cuda.py --analyze                    # one report section per session
  ONNX Runtime modes need onnxruntime-gpu built for the same CUDA major version as torch (see the runner header).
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
from standalone_model import StandaloneSubnet  # noqa: E402

_TRT_DLL_DIR_ADDED = False   # tensorrt_libs directory is registered once per process
_ORT_CHECKED = set()          # (arch_id, mode) whose ORT output was compared with a CPU reference

FIELDS = ["round", "pos", "pool", "arch_id", "name", "macs_m", "blocks", "mode", "iters", "warmup", "latency_ms", "timestamp"]
ANCHOR_PREFIX = "5776f7f65fad"


# ------------------------------------------------------------------ pools
def load_pools(which):
    out = {}
    if "frozen42" in which:
        for e in json.load(open(ROOT / "frozen" / "diverse_archs.json", encoding="utf-8-sig"))["pareto"]:
            a = architecture_id(e["arch"])
            out[a] = {"arch_id": a, "arch": e["arch"], "name": e["name"], "pool": "frozen42"}
    if "validation" in which:
        for e in json.load(open(ROOT / "results" / "stage2" / "latency" / "pools" / "pc_cuda.json", encoding="utf-8-sig"))["pareto"]:
            if e["arch_id"] in out: out[e["arch_id"]]["pool"] += "+validation"; continue
            out[e["arch_id"]] = {"arch_id": e["arch_id"], "arch": e["arch"], "name": e.get("name", e["arch_id"][:12]), "pool": "validation"}
    for v in out.values():
        v["macs_m"] = subnet_macs(v["arch"]); v["blocks"] = int(sum(v["arch"]["depths"]))
    return out


# ------------------------------------------------------------------ runners
class Runner:
    """Builds a callable for one (architecture, mode); .close() frees GPU memory."""
    @torch.no_grad()
    def __init__(self, mode, arch, dev, supernet, onnx_dir, aid, trt_cache):
        self.mode, self.dev = mode, dev
        self.kind = "torch"
        if not mode.startswith("ort_"):
            self.x = torch.randn(1, 3, 112, 112, device=dev)
        if mode == "supernet_eager":
            self.fn = lambda: supernet(self.x, arch)
        elif mode in ("standalone_eager", "cudagraph"):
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
                self.g.replay(); torch.cuda.synchronize()
                ref = self.m(self.x)            # sanity check (random weights give ~1e-6 outputs; not a precision test)
                if not torch.isfinite(self.y).all() or not torch.allclose(self.y, ref, rtol=1e-3, atol=1e-9):
                    raise RuntimeError(f"CUDA Graph output differs from eager output (max abs {(self.y - ref).abs().max().item():.2e})")
                self.fn = self.g.replay
        else:
            import onnxruntime as ort
            if hasattr(ort, "preload_dlls"):
                try: ort.preload_dlls()
                except Exception: pass
            path = onnx_dir / f"{aid}.onnx"
            if not path.exists():
                m = StandaloneSubnet(arch).eval()
                torch.onnx.export(m, torch.randn(1, 3, 112, 112), str(path), input_names=["input"], output_names=["emb"],
                                  opset_version=17, do_constant_folding=True)
            global _TRT_DLL_DIR_ADDED
            if mode.startswith("ort_trt") and not _TRT_DLL_DIR_ADDED:
                try:   # pip package tensorrt-cu12 ships its DLLs in tensorrt_libs; register once, never grow PATH again
                    import tensorrt_libs
                    dd = os.path.dirname(tensorrt_libs.__file__)
                    if hasattr(os, "add_dll_directory"): os.add_dll_directory(dd)
                    if dd not in os.environ.get("PATH", "").split(os.pathsep):
                        os.environ["PATH"] = dd + os.pathsep + os.environ.get("PATH", "")
                except ImportError:
                    pass
                _TRT_DLL_DIR_ADDED = True
            so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            graph = mode.endswith("_graph")
            if mode.startswith("ort_cuda"):
                opts = {"device_id": 0, "cudnn_conv_algo_search": "EXHAUSTIVE"}
                if graph: opts["enable_cuda_graph"] = "1"
                prov = [("CUDAExecutionProvider", opts)]
            else:
                opts = {"device_id": 0, "trt_fp16_enable": False, "trt_engine_cache_enable": True, "trt_engine_cache_path": str(trt_cache)}
                if graph: opts["trt_cuda_graph_enable"] = True
                prov = [("TensorrtExecutionProvider", opts), ("CUDAExecutionProvider", {"device_id": 0})]
            self.sess = ort.InferenceSession(str(path), sess_options=so, providers=prov)
            used = self.sess.get_providers()[0]
            want = "CUDAExecutionProvider" if mode.startswith("ort_cuda") else "TensorrtExecutionProvider"
            if used != want:
                raise RuntimeError(f"{mode}: provider {want} not active (got {self.sess.get_providers()})")
            # input and output live on the GPU (no host-device copies inside the timed loop)
            self.xv = ort.OrtValue.ortvalue_from_numpy(np.random.default_rng(0).standard_normal((1, 3, 112, 112)).astype(np.float32), "cuda", 0)
            self.b = self.sess.io_binding()
            self.b.bind_ortvalue_input("input", self.xv)
            if graph:   # CUDA Graph replay needs fixed input and output addresses
                self.yv = ort.OrtValue.ortvalue_from_shape_and_type([1, SpaceConfig().embedding_size], np.float32, "cuda", 0)
                self.b.bind_ortvalue_output("emb", self.yv)
            else:
                self.b.bind_output("emb", "cuda")
            self.kind = "ort"
            self.fn = lambda: self.sess.run_with_iobinding(self.b)
            if (aid, mode) not in _ORT_CHECKED:   # output must match a CPU reference of the same ONNX file
                for _ in range(3): self.fn()
                self.b.synchronize_outputs()
                got = (self.yv.numpy() if graph else self.b.copy_outputs_to_cpu()[0]).ravel()
                ref = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"input": self.xv.numpy()})[0].ravel()
                cos = float(np.dot(got, ref) / (np.linalg.norm(got) * np.linalg.norm(ref) + 1e-12))
                # sanity check only: with random weights the embeddings are ~1e-6 and ill-conditioned, so float32
                # reordering alone gives cosines of ~0.99 (CPU vs CPU); this catches wrong bindings, zeros or NaN
                if not np.isfinite(got).all() or cos < 0.9:
                    raise RuntimeError(f"{mode}: output fails the sanity check against the CPU reference (cosine {cos:.6f})")
                _ORT_CHECKED.add((aid, mode))

    @torch.no_grad()
    def loop(self, n):
        for _ in range(n): self.fn()

    def sync(self):
        if self.kind == "torch": torch.cuda.synchronize()
        else: self.b.synchronize_outputs()

    @torch.no_grad()
    def time(self, iters, warmup):
        self.loop(warmup); self.sync()
        if self.kind == "torch":
            st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            st.record(); self.loop(iters); en.record(); torch.cuda.synchronize()
            return float(st.elapsed_time(en) / iters)
        t0 = time.perf_counter(); self.loop(iters); self.sync()
        return (time.perf_counter() - t0) * 1000.0 / iters

    @torch.no_grad()
    def calibrate(self, target_ms, lo, hi):
        self.loop(3); self.sync()
        t0 = time.perf_counter(); self.loop(10); self.sync()
        per = (time.perf_counter() - t0) * 100.0
        return max(lo, min(hi, int(target_ms / max(per, 1e-4))))

    def close(self):
        for k in ("g", "y", "m", "b", "yv", "xv", "sess", "x"):
            if hasattr(self, k): delattr(self, k)
        if self.kind == "torch": torch.cuda.empty_cache()


def available_modes(args):
    modes = ["supernet_eager", "standalone_eager", "cudagraph"]
    try:
        import onnxruntime as ort
        prov = ort.get_available_providers()
        if "CUDAExecutionProvider" in prov: modes += ["ort_cuda", "ort_cuda_graph"]
        else: print(f"[i] onnxruntime {ort.__version__} has no CUDA provider ({prov}) -> ort_cuda skipped")
        if args.with_trt:
            if "TensorrtExecutionProvider" in prov: modes += ["ort_trt", "ort_trt_graph"]
            else: print("[i] TensorRT provider not available -> ort_trt skipped")
    except ImportError:
        print("[i] onnxruntime not installed -> ort_cuda skipped (see PROTOCOL.md section 12 for the install note)")
    if args.modes:
        modes = [m for m in modes if m in args.modes.split(",")]
    return modes


# ------------------------------------------------------------------ measurement
def measure(args):
    modes = available_modes(args)
    if not modes: raise SystemExit("no mode available")
    if [m for m in modes if not m.startswith("ort_")]:
        assert torch.cuda.is_available(), "torch was built without CUDA in this environment"
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    onnx_dir = out / "onnx"; onnx_dir.mkdir(exist_ok=True); trt_cache = out / "trt_cache"; trt_cache.mkdir(exist_ok=True)
    pools = load_pools(args.pools.split(","))
    ids = sorted(pools)
    if args.smoke:
        ids = ids[:3]; args.rounds = 1; args.burn_in_rounds = 0; args.target_ms = min(args.target_ms, 300.0)
        args.precondition_s = min(args.precondition_s, 10.0); args.gate_max_wait_s = min(args.gate_max_wait_s, 60.0); args.cool_s = 0
    anchor = next(a for a in pools if a.startswith(ANCHOR_PREFIX))
    anchor_mode = "standalone_eager" if "standalone_eager" in modes else modes[0]
    torch.manual_seed(0)
    supernet = SuperNet(SpaceConfig()).to(dev).eval() if "supernet_eager" in modes else None
    pre = "smoke_" if args.smoke else ""
    rows_path = out / f"{pre}rounds_{args.tag}.csv"; gate_path = out / f"{pre}gate_{args.tag}.csv"
    done, done_anchor, failed = set(), set(), set()
    if rows_path.exists():
        for r in csv.DictReader(open(rows_path, encoding="utf-8")):
            if r["pool"] == "anchor": done_anchor.add((int(r["round"]), int(r["pos"])))
            else: done.add((int(r["round"]), r["arch_id"], r["mode"]))
    fail_path = out / f"{pre}failures_{args.tag}.txt"
    if fail_path.exists() and not args.retry_failed:   # failed cells are recorded, not re-measured out of order
        for line in open(fail_path, encoding="utf-8"):
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3: failed.add((int(parts[0]), parts[1], parts[2]))
    new = not rows_path.exists()
    f = open(rows_path, "a", newline="", encoding="utf-8"); w = csv.DictWriter(f, fieldnames=FIELDS)
    if new: w.writeheader()
    gnew = not gate_path.exists()
    gf = open(gate_path, "a", newline="", encoding="utf-8")
    gw = csv.DictWriter(gf, fieldnames=["round", "sample", "elapsed_s", "anchor_ms", "window_spread_pct", "passed", "timestamp"])
    if gnew: gw.writeheader()
    prov = {"started_utc": datetime.now(timezone.utc).isoformat(), "python": sys.version, "torch": torch.__version__,
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "n/a (torch without CUDA)",
            "platform": platform.platform(), "cpu": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
            "machine": platform.node(), "modes": modes, "n_archs": len(ids), "pools": args.pools,
            "protocol": {k: getattr(args, k) for k in ("burn_in_rounds", "rounds", "target_ms", "min_iters", "max_iters", "warmup_frac",
                                                        "min_warmup", "cool_s", "precondition_s", "gate_samples", "gate_spread_pct",
                                                        "gate_interval_s", "gate_max_wait_s", "gate_target_ms")},
            "anchor_mode": anchor_mode, "tag": args.tag}
    try:
        import onnxruntime as ort; prov["onnxruntime"] = ort.__version__; prov["ort_providers"] = ort.get_available_providers()
    except ImportError:
        pass
    (out / f"{pre}provenance_{args.tag}.json").write_text(json.dumps(prov, indent=1), encoding="utf-8")
    print(f"[i] {len(ids)} architectures x {len(modes)} modes x ({args.burn_in_rounds} burn-in + {args.rounds}) rounds -> {rows_path}")
    iters_cache = {}

    def one(rnd, pos, aid, mode, tag=None):
        p = pools[aid]
        r = Runner(mode, p["arch"], dev, supernet, onnx_dir, aid, trt_cache)
        key = (aid, mode)
        if key not in iters_cache: iters_cache[key] = r.calibrate(args.target_ms, args.min_iters, args.max_iters)
        it = iters_cache[key]; wu = max(args.min_warmup, int(args.warmup_frac * it))
        ms = r.time(it, wu); r.close()
        w.writerow({"round": rnd, "pos": pos, "pool": tag or p["pool"], "arch_id": aid, "name": p["name"], "macs_m": f"{p['macs_m']:.4f}",
                    "blocks": p["blocks"], "mode": mode, "iters": it, "warmup": wu, "latency_ms": f"{ms:.6f}",
                    "timestamp": datetime.now().isoformat(timespec="seconds")}); f.flush()
        return ms

    def gate(rnd):
        """Readiness gate of the validation protocol: rolling window of anchor samples with spread <= threshold."""
        r = Runner(anchor_mode, pools[anchor]["arch"], dev, supernet, onnx_dir, anchor, trt_cache)
        it = r.calibrate(args.gate_target_ms, args.min_iters, args.max_iters); wu = max(args.min_warmup, int(args.warmup_frac * it))
        t0 = time.perf_counter(); win = []; k = 0; ok = False
        while True:
            k += 1; ms = r.time(it, wu); win = (win + [ms])[-args.gate_samples:]
            spread = (max(win) - min(win)) / float(np.median(win)) * 100 if len(win) == args.gate_samples else None
            ok = spread is not None and spread <= args.gate_spread_pct
            gw.writerow({"round": rnd, "sample": k, "elapsed_s": round(time.perf_counter() - t0, 1), "anchor_ms": f"{ms:.6f}",
                         "window_spread_pct": "" if spread is None else f"{spread:.3f}", "passed": int(ok),
                         "timestamp": datetime.now().isoformat(timespec="seconds")}); gf.flush()
            if ok or time.perf_counter() - t0 >= args.gate_max_wait_s: break
            time.sleep(args.gate_interval_s)
        r.close()
        print(f"   readiness gate: {'PASS' if ok else 'FAIL (recorded, round kept)'} after {k} samples")
        return ok

    print(f"[i] preconditioning: {args.precondition_s:.0f} s of anchor work")
    r = Runner(anchor_mode, pools[anchor]["arch"], dev, supernet, onnx_dir, anchor, trt_cache)
    t0 = time.time()
    while time.time() - t0 < args.precondition_s: r.loop(200); r.sync()
    r.close()
    first = 1 - args.burn_in_rounds
    ran_one = False
    for rnd in range(first, args.rounds + 1):
        rng = random.Random(args.seed * 1000 + rnd); order = ids[:]; rng.shuffle(order)
        todo = [(aid, m) for aid in order for m in modes if (rnd, aid, m) not in done and (rnd, aid, m) not in failed]
        anchors_todo = [p_ for p_ in (-1, -2, -3) if (rnd, p_) not in done_anchor]
        label = "burn-in (not used)" if rnd < 1 else f"{rnd}/{args.rounds}"
        if not todo and not anchors_todo:
            print(f"== round {label}: already complete, skipped"); continue
        if ran_one and args.cool_s > 0:
            print(f"   cooling {args.cool_s:.0f} s"); time.sleep(args.cool_s)
        print(f"== round {label}" + (f" (resumed: {len(todo)} measurements left)" if (rnd, -1) in done_anchor else ""), flush=True)
        if args.gate_samples > 1: gate(rnd)
        ran_one = True
        for pos, aid in enumerate(order):
            if pos in (0, len(order) // 2) and (rnd, -1 if pos == 0 else -2) not in done_anchor:
                one(rnd, -1 if pos == 0 else -2, anchor, anchor_mode, tag="anchor")
            ms_order = modes[:]; rng.shuffle(ms_order)
            for mode in ms_order:
                if (rnd, aid, mode) in done or (rnd, aid, mode) in failed: continue
                try:
                    one(rnd, pos, aid, mode)
                except Exception as e:  # keep going; failures are listed in failures_<tag>.txt
                    with open(fail_path, "a", encoding="utf-8") as ff: ff.write(f"{rnd}\t{aid}\t{mode}\t{e!r}\n")
                    print(f"[!] {pools[aid]['name']} {mode}: {e!r}")
            if pos % 10 == 0: print(f"   {pos + 1}/{len(order)}", flush=True)
        if (rnd, -3) not in done_anchor: one(rnd, -3, anchor, anchor_mode, tag="anchor")
    f.close(); gf.close()
    print("[i] measurement finished")


# ------------------------------------------------------------------ analysis
def taub(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    dx = np.sign(x[:, None] - x[None, :]); dy = np.sign(y[:, None] - y[None, :])
    iu = np.triu_indices(len(x), 1); dx, dy = dx[iu], dy[iu]
    return float(np.sum(dx * dy) / np.sqrt(np.sum(dx != 0) * np.sum(dy != 0)))


def analyze(args):
    """One section per rounds_<tag>.csv (sessions are never pooled); burn-in round 0 excluded."""
    out = Path(args.out)
    files = sorted(out.glob("rounds_*.csv"))
    if not files: raise SystemExit(f"no rounds_*.csv in {out}")
    pools = load_pools(args.pools.split(","))
    pred = {}
    pj = json.load(open(ROOT / "results" / "stage2" / "latency" / "pools" / "pc_cuda.json", encoding="utf-8-sig"))
    for path in pj["fronts"].values():
        for e in json.load(open(ROOT / path, encoding="utf-8-sig"))["pareto"]:
            pred.setdefault(e["arch_id"], e.get("predicted_latency_ms_by_target", {}).get("PC-torch-cuda", e.get("predicted_latency_ms")))
    rk = lambda v: np.argsort(np.argsort(v)).astype(float)
    L = ["PC-CUDA runtime experiment (PROTOCOL.md section 12; exploratory). One section per session file; sessions are not pooled.", ""]
    for fpath in files:
        allrows = [r for r in csv.DictReader(open(fpath, encoding="utf-8")) if int(r["round"]) >= 1]
        rows = [r for r in allrows if r["pool"] != "anchor"]
        lat = {}
        for r in rows: lat.setdefault((r["arch_id"], r["mode"]), []).append(float(r["latency_ms"]))
        modes = [m for m in ["supernet_eager", "standalone_eager", "cudagraph", "ort_cuda", "ort_cuda_graph", "ort_trt", "ort_trt_graph"] if any(k[1] == m for k in lat)]
        med = {k: float(np.median(v)) for k, v in lat.items()}
        provf = out / fpath.name.replace("rounds_", "provenance_").replace(".csv", ".json")
        pv_ = json.loads(provf.read_text(encoding="utf-8")) if provf.exists() else {}
        L.append(f"######## session {fpath.name}: torch {pv_.get('torch')} CUDA {pv_.get('cuda')} onnxruntime {pv_.get('onnxruntime', '-')}; "
                 f"recorded rounds {sorted({int(r['round']) for r in rows})}; modes {modes}")
        rng = np.random.default_rng(2025)
        base = "standalone_eager"
        for pool in ("frozen42", "validation"):
            ids = sorted(a for a, p in pools.items() if pool in p["pool"] and all((a, m) in med for m in modes))
            if not ids: continue
            n = len(ids); B = [rng.integers(0, n, n) for _ in range(2000)]
            macs = np.array([pools[a]["macs_m"] for a in ids]); blk = np.array([pools[a]["blocks"] for a in ids], float)
            L.append(f"== pool {pool} (n={n}): Kendall tau-b with median latency [95% CI over architectures]")
            Y = {m: np.array([med[(a, m)] for a in ids]) for m in modes}
            for m in modes:
                y = Y[m]
                ci = lambda x: np.percentile([taub(x[b], y[b]) for b in B], [2.5, 97.5])
                cvs = [np.std(lat[(a, m)], ddof=1) / np.mean(lat[(a, m)]) * 100 for a in ids if len(lat[(a, m)]) > 1]
                nr = [len(lat[(a, m)]) for a in ids]
                line = (f"  {m:17s} median {np.median(y):6.3f} ms (range {y.min():.3f}-{y.max():.3f}; rounds per arch {min(nr)}-{max(nr)}; per-arch CV over rounds {np.median(cvs) if cvs else float('nan'):.1f}%)"
                        f" | MACs {taub(macs, y):.3f} [{ci(macs)[0]:.2f}, {ci(macs)[1]:.2f}] | blocks {taub(blk, y):.3f} [{ci(blk)[0]:.2f}, {ci(blk)[1]:.2f}]")
                if pool == "validation":
                    pv = np.array([pred[a] for a in ids]); line += f" | eager-fitted predictor {taub(pv, y):.3f} [{ci(pv)[0]:.2f}, {ci(pv)[1]:.2f}]"
                L.append(line)
            pairs = [(g_, b_) for g_, b_ in (("cudagraph", "standalone_eager"), ("ort_cuda_graph", "ort_cuda"), ("ort_trt_graph", "ort_trt"))
                     if g_ in modes and b_ in modes]
            if pairs:
                L.append("  paired difference in MACs tau, CUDA Graph capture minus the same runtime without it [95% CI]:")
                for g_, b_ in pairs:
                    d = [taub(macs[b], Y[g_][b]) - taub(macs[b], Y[b_][b]) for b in B]
                    L.append(f"    {g_} - {b_}: {taub(macs, Y[g_]) - taub(macs, Y[b_]):+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]")
            if base in modes:
                L.append(f"  paired difference in MACs tau vs {base} [95% CI]:")
                for m in modes:
                    if m == base: continue
                    d = [taub(macs[b], Y[m][b]) - taub(macs[b], Y[base][b]) for b in B]
                    L.append(f"    {m:17s} {taub(macs, Y[m]) - taub(macs, Y[base]):+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]")
                L.append(f"  speed-up {base}/mode (median over architectures [range]) and Spearman rho(speed-up, blocks):")
                for m in modes:
                    if m == base: continue
                    s_ = Y[base] / Y[m]
                    L.append(f"    {m:17s} x{np.median(s_):.2f} ({s_.min():.2f}-{s_.max():.2f}); rho {np.corrcoef(rk(s_), rk(blk))[0, 1]:+.2f}")
            if len(modes) > 1:
                L.append("  tau between modes (latency rankings): " + "; ".join(
                    f"{a_}~{b_} {taub(Y[a_], Y[b_]):.3f}" for i_, a_ in enumerate(modes) for b_ in modes[i_ + 1:]))
            if pool == "frozen42":
                deep = [a for a in ids if pools[a]["blocks"] == 17 and abs(pools[a]["macs_m"] - 219.8) < 0.5]
                shal = [a for a in ids if pools[a]["blocks"] == 5 and abs(pools[a]["macs_m"] - 237.7) < 0.5]
                if deep and shal:
                    L.append("  deep-shallow pair (17 blocks, 219.8 M vs 5 blocks, 237.7 M; MACs ratio 0.92): latency ratio " +
                             ", ".join(f"{m} {med[(deep[0], m)] / med[(shal[0], m)]:.2f}" for m in modes))
        an = [r for r in allrows if r["pool"] == "anchor"]
        if len(an) > 1:
            per = {}
            for r in an: per.setdefault(int(r["round"]), []).append(float(r["latency_ms"]))
            m_ = np.array([np.mean(v) for _, v in sorted(per.items())])
            L.append(f"  anchor ({an[0]['mode']}): {len(an)} timings, median {np.median([float(r['latency_ms']) for r in an]):.3f} ms; "
                     f"CV of per-round means {m_.std(ddof=1) / m_.mean() * 100:.1f}% (validation sessions report this statistic)")
        gp = out / fpath.name.replace("rounds_", "gate_")
        if gp.exists():
            G = list(csv.DictReader(open(gp, encoding="utf-8")))
            last = {}
            for g in G: last[int(g["round"])] = g
            L.append(f"  readiness gate: passed in {sum(int(g['passed']) for g in last.values())} of {len(last)} rounds")
        fp = out / fpath.name.replace("rounds_", "failures_").replace(".csv", ".txt")
        if fp.exists():
            fl = [l.rstrip("\n").split("\t") for l in open(fp, encoding="utf-8") if l.strip()]
            measured = {(int(r["round"]), r["arch_id"], r["mode"]) for r in csv.DictReader(open(fpath, encoding="utf-8")) if r["pool"] != "anchor"}
            unresolved = [x for x in fl if (int(x[0]), x[1], x[2]) not in measured]
            L.append(f"  failures logged: {len(fl)}; re-measured after a resume: {len(fl) - len(unresolved)}; still missing: {len(unresolved)} (see {fp.name})")
        L.append("")
    if len(files) > 1:   # agreement between sessions for modes measured in more than one session
        meds = {}
        for fpath in files:
            for r in csv.DictReader(open(fpath, encoding="utf-8")):
                if int(r["round"]) >= 1 and r["pool"] != "anchor":
                    meds.setdefault((fpath.name, r["mode"]), {}).setdefault(r["arch_id"], []).append(float(r["latency_ms"]))
        L.append("######## agreement between sessions (Kendall tau-b of median latencies; median ratio second/first)")
        for m in ["supernet_eager", "standalone_eager", "cudagraph", "ort_cuda", "ort_cuda_graph", "ort_trt", "ort_trt_graph"]:
            fs = [fn.name for fn in files if (fn.name, m) in meds]
            for i_ in range(len(fs)):
                for j_ in range(i_ + 1, len(fs)):
                    A_, B_ = meds[(fs[i_], m)], meds[(fs[j_], m)]; com = sorted(set(A_) & set(B_))
                    xa = np.array([np.median(A_[a]) for a in com]); xb = np.array([np.median(B_[a]) for a in com])
                    L.append(f"  {m:17s} {fs[i_]} vs {fs[j_]} (n={len(com)}): tau {taub(xa, xb):.3f}; ratio {np.median(xb / xa):.3f}")
    txt = "\n".join(L); print(txt); (out / "report.txt").write_text(txt + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "results" / "stage2" / "compiled_pc_cuda"))
    ap.add_argument("--pools", default="frozen42,validation")
    # defaults = PC part of measurement/final_validation_protocol.json (the validation sessions of the article)
    ap.add_argument("--burn-in-rounds", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--target-ms", type=float, default=5000.0)
    ap.add_argument("--min-iters", type=int, default=20)
    ap.add_argument("--max-iters", type=int, default=3000)
    ap.add_argument("--warmup-frac", type=float, default=0.15)
    ap.add_argument("--min-warmup", type=int, default=20)
    ap.add_argument("--cool-s", type=float, default=90.0)
    ap.add_argument("--precondition-s", type=float, default=90.0)
    ap.add_argument("--gate-samples", type=int, default=4)
    ap.add_argument("--gate-spread-pct", type=float, default=8.0)
    ap.add_argument("--gate-interval-s", type=float, default=3.0)
    ap.add_argument("--gate-max-wait-s", type=float, default=600.0)
    ap.add_argument("--gate-target-ms", type=float, default=750.0)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--modes", default=None, help="comma list to restrict the modes")
    ap.add_argument("--with-trt", action="store_true")
    ap.add_argument("--retry-failed", action="store_true", help="re-measure cells listed in failures_<tag>.txt (off: they stay missing)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--tag", default="torch", help="session label; every session gets its own files and report section")
    args = ap.parse_args()
    if args.analyze: analyze(args)
    else:
        measure(args)
        if not args.smoke: analyze(args)


if __name__ == "__main__":
    main()
