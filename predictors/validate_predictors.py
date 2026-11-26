"""
Canonical LAT-FaceNAS predictor validation.

Purpose
-------
Validate the predictors produced by Stage 07 against the same clean frozen-42
profiling table without relying on historical predictor artifacts.

This stage performs two different checks:

1) Artifact/integrity validation
   - 42 architecture IDs match exactly
   - all four devices are present
   - saved predictor type/feature dimensions are valid
   - saved full-fit predictor can produce finite positive predictions

2) Recomputed leave-one-out (LOO) validation
   - refits the CHOSEN model family 42 times, leaving one architecture out
   - reports raw LOO metrics
   - reports safety-clamped LOO metrics using the same margin-based empirical
     safety_floor_ms rule that the evolutionary search uses for saved predictors

Important
---------
The clamped metrics are the search-realistic metrics. The raw metrics are kept
for transparency. measured_min_ms is descriptive, while safety_floor_ms is an
empirical guard placed below it by the configured margin.

No historical predictor JSON is read. No model is selected or replaced here.
Stage 08 validates the Stage 07 choice; it does not silently change it.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

# Make project root importable when run directly from predictors/.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from latfacenas.features import FEATURE_NAMES, arch_features
    from latfacenas.phys_features import PHYS_FEATURE_NAMES, arch_phys_features
except ModuleNotFoundError:
    from features import FEATURE_NAMES, arch_features
    from phys_features import PHYS_FEATURE_NAMES, arch_phys_features

try:
    from sklearn.ensemble import RandomForestRegressor
    HAVE_SK = True
except ImportError:
    HAVE_SK = False

try:
    from scipy.optimize import nnls
    HAVE_NNLS = True
except ImportError:
    HAVE_NNLS = False


DEVICE_COLS = {
    "Phone-GPU": "phone_gpu_ms",
    "Phone-CPU": "phone_cpu_ms",
    "PC-torch-cpu": "pc_torch_cpu_ms",
    "PC-torch-cuda": "pc_torch_cuda_ms",
}


def architecture_id(arch: dict) -> str:
    payload = json.dumps(
        arch,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def kendall_tau(xs: np.ndarray, ys: np.ndarray) -> float:
    c = d = 0
    for i, j in combinations(range(len(xs)), 2):
        v = (xs[i] - xs[j]) * (ys[i] - ys[j])
        if v > 0:
            c += 1
        elif v < 0:
            d += 1
    return (c - d) / (c + d) if (c + d) else float("nan")


def mae(pred: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - y)))


def rmse(pred: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - y) ** 2)))


def mape_pct(pred: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - y) / y) * 100.0)


class RidgeLatency:
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.mean = None
        self.std = None
        self.w = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0) + 1e-8
        Xs = np.hstack([
            (X - self.mean) / self.std,
            np.ones((len(X), 1)),
        ])
        A = Xs.T @ Xs + self.alpha * np.eye(Xs.shape[1])
        A[-1, -1] -= self.alpha
        self.w = np.linalg.solve(A, Xs.T @ y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xs = np.hstack([
            (X - self.mean) / self.std,
            np.ones((len(X), 1)),
        ])
        return Xs @ self.w


def make_rf():
    if not HAVE_SK:
        raise RuntimeError("scikit-learn is required for rf validation")
    return RandomForestRegressor(
        n_estimators=300,
        max_depth=8,
        random_state=0,
    )


class PhysNNLS:
    def __init__(self):
        self.w = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        if not HAVE_NNLS:
            raise RuntimeError("scipy is required for phys_nnls validation")
        Xb = np.hstack([X, np.ones((len(X), 1))])
        self.w, _ = nnls(Xb, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xb = np.hstack([X, np.ones((len(X), 1))])
        return Xb @ self.w


def load_architectures(path: str):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    items = data.get("pareto", data)
    if not isinstance(items, list):
        raise SystemExit("[!] architecture file must contain a list or {'pareto': [...]}")

    ordered = []
    seen = set()
    for item in items:
        arch = item["arch"]
        aid = architecture_id(arch)
        if aid in seen:
            raise SystemExit(f"[!] duplicate architecture id in frozen pool: {aid}")
        seen.add(aid)
        ordered.append({"arch_id": aid, "arch": arch})

    if len(ordered) != 42:
        raise SystemExit(f"[!] expected 42 frozen architectures, found {len(ordered)}")
    return ordered


def load_latency(path: str, frozen_ids: set[str]):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    if len(rows) != 42:
        raise SystemExit(f"[!] expected 42 latency rows, found {len(rows)}")

    required = {"arch_id", *DEVICE_COLS.values()}
    missing = required.difference(rows[0].keys() if rows else [])
    if missing:
        raise SystemExit(f"[!] latency table missing columns: {sorted(missing)}")

    by_id = {}
    for row in rows:
        aid = row["arch_id"].strip()
        if aid in by_id:
            raise SystemExit(f"[!] duplicate arch_id in latency table: {aid}")

        vals = {}
        for dev, col in DEVICE_COLS.items():
            try:
                v = float(row[col])
            except (TypeError, ValueError):
                raise SystemExit(f"[!] invalid {col} for arch_id={aid}: {row.get(col)!r}")
            if not np.isfinite(v) or v <= 0:
                raise SystemExit(f"[!] non-positive/non-finite {col} for arch_id={aid}: {v}")
            vals[dev] = v
        by_id[aid] = vals

    table_ids = set(by_id)
    if table_ids != frozen_ids:
        raise SystemExit(
            f"[!] architecture-id mismatch: "
            f"missing={len(frozen_ids - table_ids)}, "
            f"extra={len(table_ids - frozen_ids)}"
        )
    return by_id


def load_predictors(path: str):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    missing = set(DEVICE_COLS) - set(data)
    extra = set(data) - set(DEVICE_COLS)
    if missing or extra:
        raise SystemExit(
            f"[!] predictor device keys mismatch: "
            f"missing={sorted(missing)}, extra={sorted(extra)}"
        )
    return data


def feature_matrix(ordered):
    rich = np.asarray([arch_features(r["arch"]) for r in ordered], dtype=float)
    phys = np.asarray([arch_phys_features(r["arch"]) for r in ordered], dtype=float)
    return rich, np.hstack([phys, rich])


def validate_saved_shape(dev: str, model: dict, rich_dim: int, phys_rich_dim: int):
    typ = model.get("type")

    if typ == "linear":
        mean = model.get("mean")
        std = model.get("std")
        w = model.get("w")
        if len(mean) != rich_dim or len(std) != rich_dim or len(w) != rich_dim + 1:
            raise SystemExit(
                f"[!] {dev}: invalid linear dimensions "
                f"(mean={len(mean)}, std={len(std)}, w={len(w)})"
            )

    elif typ == "rf":
        X = model.get("X")
        y = model.get("y")
        if len(X) != 42 or len(y) != 42:
            raise SystemExit(f"[!] {dev}: RF training artifact must contain 42 X/y rows")
        if any(len(row) != rich_dim for row in X):
            raise SystemExit(f"[!] {dev}: RF feature dimension mismatch")

    elif typ == "phys_nnls":
        w = model.get("w")
        if len(w) != phys_rich_dim + 1:
            raise SystemExit(
                f"[!] {dev}: invalid phys_nnls dimension "
                f"(w={len(w)}, expected={phys_rich_dim + 1})"
            )

    else:
        raise SystemExit(f"[!] {dev}: unsupported predictor type: {typ!r}")

    measured_min = float(model.get("measured_min_ms", float("nan")))
    safety_floor = float(model.get("safety_floor_ms", model.get("floor_ms", float("nan"))))
    margin = float(model.get("safety_margin_pct", float("nan")))
    if not np.isfinite(measured_min) or measured_min <= 0:
        raise SystemExit(f"[!] {dev}: invalid measured_min_ms={model.get('measured_min_ms')!r}")
    if not np.isfinite(safety_floor) or safety_floor <= 0:
        raise SystemExit(f"[!] {dev}: invalid safety_floor_ms={model.get('safety_floor_ms')!r}")
    if not np.isfinite(margin) or not (0.0 <= margin < 100.0):
        raise SystemExit(f"[!] {dev}: invalid safety_margin_pct={model.get('safety_margin_pct')!r}")
    expected = measured_min * (1.0 - margin / 100.0)
    if abs(safety_floor - expected) > 2e-5:
        raise SystemExit(
            f"[!] {dev}: safety floor mismatch: saved={safety_floor:.6f}, expected={expected:.6f}"
        )


def saved_full_fit_predict(model: dict, rich: np.ndarray, phys_rich: np.ndarray) -> np.ndarray:
    typ = model["type"]

    if typ == "linear":
        mean = np.asarray(model["mean"], dtype=float)
        std = np.asarray(model["std"], dtype=float)
        w = np.asarray(model["w"], dtype=float)
        Xs = np.hstack([
            (rich - mean) / std,
            np.ones((len(rich), 1)),
        ])
        pred = Xs @ w

    elif typ == "rf":
        rf = make_rf().fit(
            np.asarray(model["X"], dtype=float),
            np.asarray(model["y"], dtype=float),
        )
        pred = rf.predict(rich)

    elif typ == "phys_nnls":
        w = np.asarray(model["w"], dtype=float)
        Xb = np.hstack([phys_rich, np.ones((len(phys_rich), 1))])
        pred = Xb @ w

    else:
        raise RuntimeError(typ)

    safety_floor = float(model.get("safety_floor_ms", model["floor_ms"]))
    return np.maximum(pred, safety_floor)


def loo_predict_for_type(
    typ: str,
    rich: np.ndarray,
    phys_rich: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    pred = np.zeros(len(y), dtype=float)

    for i in range(len(y)):
        keep = np.ones(len(y), dtype=bool)
        keep[i] = False

        if typ == "linear":
            pred[i] = (
                RidgeLatency(1.0)
                .fit(rich[keep], y[keep])
                .predict(rich[i:i + 1])[0]
            )

        elif typ == "rf":
            pred[i] = (
                make_rf()
                .fit(rich[keep], y[keep])
                .predict(rich[i:i + 1])[0]
            )

        elif typ == "phys_nnls":
            pred[i] = (
                PhysNNLS()
                .fit(phys_rich[keep], y[keep])
                .predict(phys_rich[i:i + 1])[0]
            )

        else:
            raise RuntimeError(typ)

    return pred


def fmt(x: float) -> str:
    if not math.isfinite(x):
        return "nan"
    return f"{x:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archs", required=True)
    ap.add_argument("--latency-csv", required=True)
    ap.add_argument("--predictors", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ordered = load_architectures(args.archs)
    frozen_ids = {r["arch_id"] for r in ordered}
    latency = load_latency(args.latency_csv, frozen_ids)
    predictors = load_predictors(args.predictors)

    rich, phys_rich = feature_matrix(ordered)

    print(f"[i] frozen pool: {len(ordered)} architectures")
    print(f"[i] rich features: {rich.shape[1]}")
    print(f"[i] physical+rich features: {phys_rich.shape[1]}")
    print(f"[i] predictor artifact: {args.predictors}")
    print()

    rows_out = []

    header = (
        f"{'device':<16}"
        f"{'type':>12}"
        f"{'raw τ':>9}"
        f"{'clamp τ':>10}"
        f"{'raw MAPE':>11}"
        f"{'clamp MAPE':>13}"
        f"{'clamp MAE':>11}"
        f"{'clamp RMSE':>12}"
        f"{'raw min':>10}"
        f"{'safe floor':>11}"
        f"{'below':>8}"
        f"{'saved Δτ':>11}"
    )
    print(header)
    print("-" * len(header))

    for dev in DEVICE_COLS:
        model = predictors[dev]
        validate_saved_shape(dev, model, rich.shape[1], phys_rich.shape[1])

        y = np.asarray([latency[r["arch_id"]][dev] for r in ordered], dtype=float)
        measured_min = float(model["measured_min_ms"])
        margin = float(model["safety_margin_pct"])
        safety_floor = float(model.get("safety_floor_ms", model["floor_ms"]))

        current_measured_min = float(y.min())
        if abs(measured_min - current_measured_min) > 1e-5:
            raise SystemExit(
                f"[!] {dev}: predictor measured_min_ms={measured_min:.6f} does not match "
                f"current measured minimum={current_measured_min:.6f}"
            )
        expected_safety_floor = measured_min * (1.0 - margin / 100.0)
        if abs(safety_floor - expected_safety_floor) > 2e-5:
            raise SystemExit(
                f"[!] {dev}: safety_floor_ms={safety_floor:.6f} does not match "
                f"margin formula={expected_safety_floor:.6f}"
            )

        full_pred = saved_full_fit_predict(model, rich, phys_rich)
        if not np.all(np.isfinite(full_pred)) or np.any(full_pred <= 0):
            raise SystemExit(f"[!] {dev}: saved predictor produced invalid full-fit predictions")

        raw = loo_predict_for_type(model["type"], rich, phys_rich, y)
        clamped = np.maximum(raw, safety_floor)

        raw_tau = kendall_tau(raw, y)
        clamp_tau = kendall_tau(clamped, y)
        raw_mape = mape_pct(raw, y)
        clamp_mape = mape_pct(clamped, y)
        clamp_mae = mae(clamped, y)
        clamp_rmse = rmse(clamped, y)
        raw_min = float(raw.min())
        below = int(np.sum(raw < safety_floor))

        saved_raw_tau = float(model.get("raw_loo_tau", float("nan")))
        saved_safe_tau = float(model.get("loo_tau", float("nan")))
        saved_raw_mape = float(model.get("raw_loo_mape_pct", float("nan")))
        saved_safe_mape = float(model.get("loo_mape_pct", float("nan")))
        dtau = clamp_tau - saved_safe_tau if math.isfinite(saved_safe_tau) else float("nan")

        if math.isfinite(saved_raw_tau) and abs(raw_tau - saved_raw_tau) > 5e-6:
            raise SystemExit(
                f"[!] {dev}: recomputed raw LOO tau {raw_tau:.6f} != saved {saved_raw_tau:.6f}"
            )
        if math.isfinite(saved_safe_tau) and abs(clamp_tau - saved_safe_tau) > 5e-6:
            raise SystemExit(
                f"[!] {dev}: recomputed safe LOO tau {clamp_tau:.6f} != saved {saved_safe_tau:.6f}"
            )
        if math.isfinite(saved_raw_mape) and abs(raw_mape - saved_raw_mape) > 5e-3:
            raise SystemExit(
                f"[!] {dev}: recomputed raw LOO MAPE {raw_mape:.4f}% != saved {saved_raw_mape:.4f}%"
            )
        if math.isfinite(saved_safe_mape) and abs(clamp_mape - saved_safe_mape) > 5e-3:
            raise SystemExit(
                f"[!] {dev}: recomputed safe LOO MAPE {clamp_mape:.4f}% != saved {saved_safe_mape:.4f}%"
            )

        print(
            f"{dev:<16}"
            f"{model['type']:>12}"
            f"{raw_tau:>9.3f}"
            f"{clamp_tau:>10.3f}"
            f"{raw_mape:>10.2f}%"
            f"{clamp_mape:>12.2f}%"
            f"{clamp_mae:>11.3f}"
            f"{clamp_rmse:>12.3f}"
            f"{raw_min:>10.3f}"
            f"{safety_floor:>11.3f}"
            f"{below:>8d}"
            f"{dtau:>11.6f}"
        )

        rows_out.append({
            "device": dev,
            "type": model["type"],
            "n": len(y),
            "measured_min_ms": measured_min,
            "safety_margin_pct": margin,
            "safety_floor_ms": safety_floor,
            "raw_loo_tau": raw_tau,
            "clamped_loo_tau": clamp_tau,
            "raw_loo_mape_pct": raw_mape,
            "clamped_loo_mape_pct": clamp_mape,
            "clamped_loo_mae_ms": clamp_mae,
            "clamped_loo_rmse_ms": clamp_rmse,
            "raw_min_prediction_ms": raw_min,
            "raw_max_prediction_ms": float(raw.max()),
            "n_raw_predictions_below_floor": below,
            "saved_raw_loo_tau": saved_raw_tau,
            "saved_safe_loo_tau": saved_safe_tau,
            "saved_raw_loo_mape_pct": saved_raw_mape,
            "saved_safe_loo_mape_pct": saved_safe_mape,
            "recomputed_minus_saved_safe_tau": dtau,
            "full_fit_clamped_tau": kendall_tau(full_pred, y),
            "full_fit_clamped_mape_pct": mape_pct(full_pred, y),
            "status": "VALIDATED",
        })

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        writer.writeheader()
        writer.writerows(rows_out)

    print("-" * len(header))
    print(f"[OK] wrote validation report: {out}")
    print("[OK] Stage 07 predictor artifacts reproduced exactly under LOO.")
    print("[i] 'clamp' columns apply the same margin-based empirical safety floor used during search.")
    print("[i] This stage validates predictors; it does not silently replace the chosen model family.")


if __name__ == "__main__":
    main()
