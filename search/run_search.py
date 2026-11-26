"""
LAT-FaceNAS Stage 09 wrapper / Stage-03 latency-aware evolutionary search.

This is the canonical search implementation for the rebuilt pipeline.

Search objectives:
  - maximize search-time LFW verification accuracy from the trained supernet
  - minimize per-device predicted latency from results/predictors.json

Important protocol boundary:
  - predicted latency is used ONLY to discover candidate architectures;
  - final accuracy is re-evaluated later;
  - final latency/feasibility must come from real-hardware measurement later.

The predictor safety guard is read from the Stage-07 artifact:
    safety_floor_ms = measured_min_ms * (1 - safety_margin_pct / 100)

The same safety floor is applied to linear, RandomForest, and Phys-NNLS models.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import sys
from typing import Any, Callable, Dict, List, Mapping, MutableMapping, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from latfacenas.search_space import SuperNet, SpaceConfig, space_size
    from latfacenas.macs import subnet_macs
    from latfacenas.features import arch_features
    from latfacenas.phys_features import arch_phys_features
except ModuleNotFoundError:
    from search_space import SuperNet, SpaceConfig, space_size
    from macs import subnet_macs
    from features import arch_features
    from phys_features import arch_phys_features

try:
    from latfacenas.ms1mv2_data_imagefolder import (
        DataConfig,
        build_train_loader,
        load_bin,
        evaluate_verification,
    )
except ModuleNotFoundError:
    try:
        from ms1mv2_data_imagefolder import (
            DataConfig,
            build_train_loader,
            load_bin,
            evaluate_verification,
        )
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Stage 09 requires ms1mv2_data_imagefolder.py in the project root "
            "or latfacenas package."
        ) from exc

SEARCH_VERSION = "latfacenas-rebuild-stage09-search-v1.0"
CACHE_VERSION = "latfacenas-stage03-accuracy-cache-v1.0"
ACCURACY_DECIMALS = 8

TARGET_MAP = {
    "phone_gpu": "Phone-GPU",
    "phone_cpu": "Phone-CPU",
    "pc_cpu": "PC-torch-cpu",
    "pc_cuda": "PC-torch-cuda",
}

def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    h = sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()

def atomic_write_json(path: Path, obj: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)

def architecture_id(arch: Mapping[str, Any]) -> str:
    payload = json.dumps(
        arch,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return sha256(payload).hexdigest()

def canonicalize_arch(raw: Mapping[str, Any], cfg: SpaceConfig) -> Dict[str, Any]:
    if not all(k in raw for k in ("depths", "t", "k")):
        raise ValueError("architecture must contain depths, t, and k")
    if len(raw["depths"]) != len(cfg.stages):
        raise ValueError("architecture stage count does not match search space")
    if len(raw["t"]) != len(cfg.stages) or len(raw["k"]) != len(cfg.stages):
        raise ValueError("architecture t/k stage count does not match search space")

    out = {"depths": [], "t": [], "k": []}
    allowed_t = {int(v) for v in cfg.expansions}
    allowed_k = {int(v) for v in cfg.kernels}

    for si, (_, _, _, max_depth) in enumerate(cfg.stages):
        depth = int(raw["depths"][si])
        if not int(cfg.min_depth) <= depth <= int(max_depth):
            raise ValueError(f"invalid depth at stage {si}: {depth}")
        ts = [int(v) for v in raw["t"][si]][:depth]
        ks = [int(v) for v in raw["k"][si]][:depth]
        if len(ts) != depth or len(ks) != depth:
            raise ValueError(f"stage {si} has fewer block choices than depth={depth}")
        if any(v not in allowed_t for v in ts):
            raise ValueError(f"invalid expansion ratio at stage {si}")
        if any(v not in allowed_k for v in ks):
            raise ValueError(f"invalid kernel size at stage {si}")
        out["depths"].append(depth)
        out["t"].append(ts)
        out["k"].append(ks)
    return out

def get_space_size(cfg: SpaceConfig) -> int:
    try:
        return int(space_size(cfg))
    except TypeError:
        return int(space_size())

class TrainedLatencyPredictor:
    def __init__(self, models: Dict[str, Dict]):
        self.models = models
        self._rf_cache: Dict[str, Any] = {}

    @classmethod
    def from_json(cls, path: str | Path):
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, dict):
            raise ValueError("predictor artifact must be a JSON object")
        return cls(raw)

    def _rf(self, device: str, meta: Dict):
        if device not in self._rf_cache:
            try:
                from sklearn.ensemble import RandomForestRegressor
            except ImportError as exc:
                raise ImportError(
                    f"{device} uses RandomForest; install scikit-learn"
                ) from exc
            rf = RandomForestRegressor(
                n_estimators=300,
                max_depth=8,
                random_state=0,
            )
            rf.fit(np.asarray(meta["X"], dtype=float), np.asarray(meta["y"], dtype=float))
            self._rf_cache[device] = rf
        return self._rf_cache[device]

    @staticmethod
    def _safety_floor(meta: Dict) -> float:
        floor = meta.get("safety_floor_ms", meta.get("floor_ms"))
        if floor is None:
            raise KeyError(
                "predictor entry has no safety_floor_ms/floor_ms; rerun Stage 07"
            )
        floor = float(floor)
        if not math.isfinite(floor) or floor <= 0:
            raise ValueError(f"invalid safety floor: {floor}")
        return floor

    def predict(self, arch: Dict, device: str) -> float:
        if device not in self.models:
            raise KeyError(
                f"no predictor for {device!r}; available={list(self.models)}"
            )

        meta = self.models[device]
        model_type = str(meta.get("type", "")).lower()
        floor = self._safety_floor(meta)

        if model_type == "phys_nnls":
            x = list(arch_phys_features(arch)) + list(arch_features(arch))
            w = [float(v) for v in meta["w"]]
            if len(w) != len(x) + 1:
                raise ValueError(
                    f"{device}: phys_nnls weight length {len(w)} != feature length+1 {len(x)+1}"
                )
            raw_ms = sum(float(x[i]) * w[i] for i in range(len(x))) + w[-1]

        elif model_type == "linear":
            x = [float(v) for v in arch_features(arch)]
            mean = [float(v) for v in meta["mean"]]
            std = [float(v) for v in meta["std"]]
            w = [float(v) for v in meta["w"]]
            if not (len(x) == len(mean) == len(std)):
                raise ValueError(f"{device}: linear feature dimensions do not match")
            if len(w) != len(x) + 1:
                raise ValueError(f"{device}: linear weight dimensions do not match")
            xs = [(x[i] - mean[i]) / std[i] for i in range(len(x))]
            xs.append(1.0)
            raw_ms = sum(xs[i] * w[i] for i in range(len(w)))

        elif model_type == "rf":
            x = [float(v) for v in arch_features(arch)]
            raw_ms = float(self._rf(device, meta).predict([x])[0])

        else:
            raise ValueError(f"{device}: unsupported predictor type {model_type!r}")

        if not math.isfinite(raw_ms):
            raise ValueError(f"{device}: predictor returned non-finite latency {raw_ms}")

        return max(float(raw_ms), floor)

class FixedArch(nn.Module):
    def __init__(self, supernet: SuperNet, arch: Dict):
        super().__init__()
        self.supernet = supernet
        self.arch = arch

    def forward(self, x):
        return self.supernet(x, self.arch)

def set_recalibration_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

@torch.no_grad()
def recalibrate_bn(
    net: SuperNet,
    arch: Dict,
    loader,
    device: torch.device,
    n_batches: int,
    recalibration_seed: int,
) -> None:
    set_recalibration_seed(recalibration_seed)
    for mod in net.modules():
        if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d)):
            mod.reset_running_stats()
            mod.momentum = None
    net.train()
    seen = 0
    for imgs, _ in loader:
        net(imgs.to(device), arch)
        seen += 1
        if seen >= n_batches:
            break
    if seen < n_batches:
        raise RuntimeError(
            f"BN recalibration loader yielded only {seen}/{n_batches} batches"
        )
    net.eval()

def make_search_accuracy_fn(
    base_net: SuperNet,
    *,
    lfw_bin: str,
    recal_loader,
    device: torch.device,
    n_pairs: int,
    recal_batches: int,
    recalibration_seed: int,
):
    if not os.path.isfile(lfw_bin):
        raise FileNotFoundError(f"LFW bin not found: {lfw_bin}")

    data, issame = load_bin(lfw_bin, 112)
    if len(issame) < n_pairs:
        raise ValueError(f"LFW contains {len(issame)} pairs, requested {n_pairs}")
    data = data[: n_pairs * 2]
    issame = issame[:n_pairs]

    def accuracy_fn(arch: Dict) -> float:
        model = copy.deepcopy(base_net)
        recalibrate_bn(
            model,
            arch,
            recal_loader,
            device,
            recal_batches,
            recalibration_seed,
        )
        acc, _ = evaluate_verification(
            FixedArch(model, arch),
            data,
            issame,
            device,
            batch_size=256,
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return float(acc) * 100.0

    return accuracy_fn

def load_accuracy_cache(path: Path, context: Dict) -> Dict:
    if not path.exists():
        return {
            "cache_version": CACHE_VERSION,
            "context": context,
            "entries": {},
        }
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("cache_version") != CACHE_VERSION:
        raise ValueError(f"accuracy cache version mismatch in {path}")

    old_ctx = dict(raw.get("context") or {})
    new_ctx = dict(context)
    old_ctx.pop("search_version", None)
    new_ctx.pop("search_version", None)

    if old_ctx != new_ctx:
        raise ValueError(
            "accuracy cache context mismatch. Use a new cache when checkpoint, "
            "LFW protocol, BN recalibration, seed, batch size, or evaluation device changes."
        )
    raw["context"] = context
    return raw

def normalize_accuracy(value: float) -> float:
    return round(float(value), ACCURACY_DECIMALS)

@dataclass(frozen=True)
class SearchConfig:
    pop_size: int = 50
    generations: int = 20
    mutation_prob: float = 0.30
    crossover_prob: float = 0.50
    seed: int = 1337
    max_attempt_factor: int = 200

    def validate(self) -> None:
        if self.pop_size < 2:
            raise ValueError("population must be >= 2")
        if self.generations < 1:
            raise ValueError("generations must be >= 1")
        if not 0.0 <= self.mutation_prob <= 1.0:
            raise ValueError("mutation must be in [0,1]")
        if not 0.0 <= self.crossover_prob <= 1.0:
            raise ValueError("crossover must be in [0,1]")

@dataclass
class SearchStats:
    attempted: int = 0
    unique_considered: int = 0
    duplicate_skips: int = 0
    accuracy_cache_hits: int = 0
    accuracy_evaluations: int = 0
    accepted_candidates: int = 0
    generations_completed: int = 0
    early_stop_reason: Optional[str] = None

def dominates(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    aa = normalize_accuracy(a["acc_search_pct"])
    ba = normalize_accuracy(b["acc_search_pct"])
    al = float(a["predicted_latency_ms"])
    bl = float(b["predicted_latency_ms"])
    return aa >= ba and al <= bl and (aa > ba or al < bl)

def pareto_front(points: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    front: List[Dict[str, Any]] = []
    for i, p in enumerate(points):
        if not any(i != j and dominates(q, p) for j, q in enumerate(points)):
            front.append(dict(p))
    front.sort(
        key=lambda d: (
            float(d["predicted_latency_ms"]),
            -float(d["acc_search_pct"]),
            str(d["arch_id"]),
        )
    )
    return front

def crossover_arch(
    a: Mapping[str, Any],
    b: Mapping[str, Any],
    rng: random.Random,
) -> Dict[str, Any]:
    out = {"depths": [], "t": [], "k": []}
    for si in range(len(a["depths"])):
        src = a if rng.random() < 0.5 else b
        out["depths"].append(int(src["depths"][si]))
        out["t"].append([int(v) for v in src["t"][si]])
        out["k"].append([int(v) for v in src["k"][si]])
    return out

def mutate_arch(
    arch: Mapping[str, Any],
    cfg: SpaceConfig,
    rng: random.Random,
    p: float,
) -> Dict[str, Any]:
    out = {
        "depths": [int(v) for v in arch["depths"]],
        "t": [[int(v) for v in st] for st in arch["t"]],
        "k": [[int(v) for v in st] for st in arch["k"]],
    }

    for si, (_, _, _, max_depth) in enumerate(cfg.stages):
        if rng.random() < p:
            depth = rng.randint(int(cfg.min_depth), int(max_depth))
            out["depths"][si] = depth
            out["t"][si] = [int(rng.choice(cfg.expansions)) for _ in range(depth)]
            out["k"][si] = [int(rng.choice(cfg.kernels)) for _ in range(depth)]
        else:
            depth = out["depths"][si]
            for bi in range(depth):
                if rng.random() < p:
                    out["t"][si][bi] = int(rng.choice(cfg.expansions))
                if rng.random() < p:
                    out["k"][si][bi] = int(rng.choice(cfg.kernels))
    return out

def evolutionary_search(
    *,
    net: SuperNet,
    cfg: SpaceConfig,
    predictor: TrainedLatencyPredictor,
    target: str,
    accuracy_fn: Callable[[Dict], float],
    config: SearchConfig,
    accuracy_cache: MutableMapping[str, float],
    on_new_accuracy: Callable[[str, Dict, float], None],
):
    config.validate()
    rng = random.Random(config.seed)
    stats = SearchStats()
    seen: set[str] = set()
    evaluated: List[Dict[str, Any]] = []

    def score(raw_arch: Mapping[str, Any], generation: int, origin: str):
        stats.attempted += 1
        arch = canonicalize_arch(raw_arch, cfg)
        aid = architecture_id(arch)

        if aid in seen:
            stats.duplicate_skips += 1
            return None
        seen.add(aid)
        stats.unique_considered += 1

        pred_ms = float(predictor.predict(arch, target))
        if not math.isfinite(pred_ms) or pred_ms <= 0:
            raise ValueError(f"predicted latency must be positive, got {pred_ms}")

        if aid in accuracy_cache:
            acc = normalize_accuracy(float(accuracy_cache[aid]))
            accuracy_cache[aid] = acc
            stats.accuracy_cache_hits += 1
        else:
            acc = normalize_accuracy(float(accuracy_fn(arch)))
            accuracy_cache[aid] = acc
            stats.accuracy_evaluations += 1
            on_new_accuracy(aid, arch, acc)

        item = {
            "arch_id": aid,
            "acc_search_pct": acc,
            "predicted_latency_ms": pred_ms,
            "macs_m": float(subnet_macs(arch, cfg=cfg)),
            "n_blocks": int(sum(arch["depths"])),
            "generation": int(generation),
            "origin": origin,
            "arch": arch,
        }
        evaluated.append(item)
        stats.accepted_candidates += 1
        return item

    population: List[Dict[str, Any]] = []
    max_attempts = config.pop_size * config.max_attempt_factor
    tries = 0
    while len(population) < config.pop_size and tries < max_attempts:
        tries += 1
        item = score(net.sample_arch(rng), generation=0, origin="random")
        if item is not None:
            population.append(item)

    if not population:
        raise RuntimeError("no candidate could initialize the search population")

    archive = pareto_front(population)

    for gen in range(1, config.generations + 1):
        children: List[Dict[str, Any]] = []
        tries = 0
        max_child_attempts = config.pop_size * config.max_attempt_factor

        while len(children) < config.pop_size and tries < max_child_attempts:
            tries += 1
            if rng.random() < config.crossover_prob and len(archive) >= 2:
                p1, p2 = rng.sample(archive, 2)
                raw = crossover_arch(p1["arch"], p2["arch"], rng)
                origin = "crossover"
            else:
                parent = rng.choice(archive)
                raw = mutate_arch(
                    parent["arch"],
                    cfg,
                    rng,
                    p=config.mutation_prob,
                )
                origin = "mutation"

            item = score(raw, generation=gen, origin=origin)
            if item is not None:
                children.append(item)

        if not children:
            stats.early_stop_reason = (
                f"generation {gen}: no new candidate after {tries} attempts"
            )
            break

        archive = pareto_front(archive + children)
        stats.generations_completed = gen

        best = max(archive, key=lambda x: x["acc_search_pct"])
        fastest = min(archive, key=lambda x: x["predicted_latency_ms"])
        print(
            f"  gen {gen:>2}: front={len(archive):>3} | "
            f"best={best['acc_search_pct']:.3f}% @ "
            f"{best['predicted_latency_ms']:.3f} ms | "
            f"fastest={fastest['predicted_latency_ms']:.3f} ms | "
            f"evals={stats.accuracy_evaluations} "
            f"cache={stats.accuracy_cache_hits}"
        )

        if len(children) < config.pop_size:
            stats.early_stop_reason = (
                f"generation {gen}: only {len(children)}/{config.pop_size} "
                f"new candidates after {tries} attempts"
            )
            break

    return pareto_front(archive), evaluated, stats

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--target",
        required=True,
        choices=["phone_gpu", "phone_cpu", "pc_cpu", "pc_cuda"],
    )
    ap.add_argument("--supernet", required=True)
    ap.add_argument("--predictors", required=True)
    ap.add_argument("--ms1mv2", required=True)
    ap.add_argument("--lfw-bin", required=True)
    ap.add_argument("--population", type=int, default=50)
    ap.add_argument("--generations", type=int, default=20)
    ap.add_argument("--mutation", type=float, default=0.30)
    ap.add_argument("--crossover", type=float, default=0.50)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--bn-seed", type=int, default=2025)
    ap.add_argument("--bn-batches", type=int, default=200)
    ap.add_argument("--lfw-pairs", type=int, default=2000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.bn_batches != 200:
        raise SystemExit(
            "[!] Canonical LAT-FaceNAS search requires --bn-batches 200."
        )
    if args.lfw_pairs != 2000:
        raise SystemExit(
            "[!] Canonical LAT-FaceNAS search requires --lfw-pairs 2000."
        )

    for label, path in (
        ("supernet", args.supernet),
        ("predictors", args.predictors),
        ("MS1MV2 root", args.ms1mv2),
        ("lfw.bin", args.lfw_bin),
    ):
        if not os.path.exists(path):
            raise FileNotFoundError(f"{label} not found: {path}")

    target = TARGET_MAP[args.target]
    predictor = TrainedLatencyPredictor.from_json(args.predictors)
    if target not in predictor.models:
        raise KeyError(
            f"predictors.json has no {target}; available={list(predictor.models)}"
        )

    eval_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = SpaceConfig()
    net = SuperNet(cfg).to(eval_device)

    ck = torch.load(args.supernet, map_location=eval_device)
    if not isinstance(ck, dict) or "net" not in ck:
        raise ValueError("supernet checkpoint must be a dict containing key 'net'")
    net.load_state_dict(ck["net"])
    net.eval()

    lfw_parent = str(Path(args.lfw_bin).resolve().parent)
    recal_loader, _ = build_train_loader(
        DataConfig(
            root_dir=args.ms1mv2,
            bin_dir=lfw_parent,
            batch_size=128,
        )
    )

    accuracy_fn = make_search_accuracy_fn(
        net,
        lfw_bin=args.lfw_bin,
        recal_loader=recal_loader,
        device=eval_device,
        n_pairs=args.lfw_pairs,
        recal_batches=args.bn_batches,
        recalibration_seed=args.bn_seed,
    )

    checkpoint_hash = file_sha256(args.supernet)
    predictor_hash = file_sha256(args.predictors)
    lfw_hash = file_sha256(args.lfw_bin)

    out_path = Path(args.out)
    cache_path = out_path.parent / "search_accuracy_cache.json"

    cache_context = {
        "search_accuracy_protocol": "LFW-subset-supernet-BN-recal",
        "checkpoint_sha256": checkpoint_hash,
        "lfw_sha256": lfw_hash,
        "n_pairs": args.lfw_pairs,
        "bn_recal_batches": args.bn_batches,
        "recalibration_seed": args.bn_seed,
        "recal_batch_size": 128,
        "evaluation_device": str(eval_device),
        "search_version": SEARCH_VERSION,
    }

    cache_doc = load_accuracy_cache(cache_path, cache_context)
    atomic_write_json(cache_path, cache_doc)

    acc_cache = {
        aid: float(v["acc_search_pct"])
        for aid, v in cache_doc.get("entries", {}).items()
    }

    def on_new_accuracy(aid: str, arch: Dict, acc: float) -> None:
        cache_doc["entries"][aid] = {
            "acc_search_pct": round(float(acc), ACCURACY_DECIMALS),
            "arch": arch,
        }
        atomic_write_json(cache_path, cache_doc)

    scfg = SearchConfig(
        pop_size=args.population,
        generations=args.generations,
        mutation_prob=args.mutation,
        crossover_prob=args.crossover,
        seed=args.seed,
    )

    meta = predictor.models[target]
    safety_floor = float(
        meta.get("safety_floor_ms", meta.get("floor_ms"))
    )

    print(f"[i] search version: {SEARCH_VERSION}")
    print(f"[i] target device: {target}")
    print(f"[i] evaluation device: {eval_device}")
    print(f"[i] search space: {get_space_size(cfg):,} architectures")
    print(
        f"[i] predictor: {meta.get('type')} | "
        f"LOO tau={meta.get('loo_tau')} | "
        f"LOO MAPE={meta.get('loo_mape_pct')}%"
    )
    print(
        f"[i] empirical safety guard: measured_min={meta.get('measured_min_ms')} ms | "
        f"margin={meta.get('safety_margin_pct')}% | "
        f"floor={safety_floor:.6f} ms"
    )
    print(
        f"[i] checkpoint: epoch={ck.get('epoch', '?')} | "
        f"sha256 {checkpoint_hash[:12]}"
    )
    print(
        f"[i] BN recalibration: {args.bn_batches} batches | "
        f"LFW subset: {args.lfw_pairs} pairs"
    )
    print("[i] hard deployment budget: OFF")
    print("[i] predicted latency is search-only; final feasibility requires real hardware")

    pareto, evaluated, stats = evolutionary_search(
        net=net,
        cfg=cfg,
        predictor=predictor,
        target=target,
        accuracy_fn=accuracy_fn,
        config=scfg,
        accuracy_cache=acc_cache,
        on_new_accuracy=on_new_accuracy,
    )

    output = {
        "stage": "03-latency-aware-search",
        "pipeline_stage": "09_run_search",
        "search_version": SEARCH_VERSION,
        "status": "PREDICTED_FRONT_ONLY",
        "device": target,
        "objective": {
            "maximize": "search-time LFW accuracy (%)",
            "minimize": "Stage-07 predicted latency (ms)",
            "final_latency_source": "real hardware validation",
            "final_accuracy_source": "full re-evaluation",
        },
        "provenance": {
            "supernet_path": str(Path(args.supernet).resolve()),
            "supernet_epoch_field": ck.get("epoch"),
            "supernet_sha256": checkpoint_hash,
            "predictor_path": str(Path(args.predictors).resolve()),
            "predictor_sha256": predictor_hash,
            "device_model_type": meta.get("type"),
            "device_feature_names": meta.get("features"),
            "measured_min_ms": meta.get("measured_min_ms"),
            "safety_margin_pct": meta.get("safety_margin_pct"),
            "safety_floor_ms": safety_floor,
            "selection_metric": meta.get("selection_metric"),
            "lfw_bin": str(Path(args.lfw_bin).resolve()),
            "lfw_sha256": lfw_hash,
        },
        "accuracy_protocol": {
            "benchmark": "LFW",
            "n_pairs": args.lfw_pairs,
            "bn_recal_batches": args.bn_batches,
            "recalibration_seed": args.bn_seed,
            "recal_batch_size": 128,
            "evaluation_device": str(eval_device),
        },
        "search_config": asdict(scfg),
        "stats": asdict(stats),
        "pareto": pareto,
    }

    atomic_write_json(out_path, output)

    ledger_path = out_path.with_name(out_path.stem + "_ledger.jsonl")
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("w", encoding="utf-8") as f:
        for row in evaluated:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")

    print(f"\n[done] predicted Pareto front: {len(pareto)} architectures")
    print(f"[saved] {out_path}")
    print(f"[saved] {ledger_path}")
    print(
        f"[saved] shared accuracy cache: {cache_path} "
        f"({len(cache_doc['entries'])} architectures)"
    )
    print("[next] Full accuracy re-evaluation, then real-hardware latency validation.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
