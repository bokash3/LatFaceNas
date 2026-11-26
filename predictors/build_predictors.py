"""
Canonical LAT-FaceNAS latency-predictor fitting.

Fits every device predictor FROM SCRATCH from:
  1) frozen/diverse_archs.json
  2) results/latency_table.csv

No historical predictor file is read or copied.

Candidate models are evaluated by leave-one-out (LOO) Kendall tau:
  - rich ridge: 10 hardware-aware architecture features
  - rich RF:    same 10 features, RandomForest
  - phys NNLS:  10 per-stage physical features + 10 rich features, non-negative

For safety during evolutionary search, every predictor type uses the same empirical
margin-based safety guard:

    safety_floor_ms = measured_min_ms * (1 - safety_margin_pct / 100)

The default margin is 20%. The measured minimum is NOT treated as a physical lower
bound; the margin deliberately leaves room for unseen architectures to be faster.
Model selection uses LOO Kendall tau AFTER applying this same search-time guard.
A sensitivity audit is emitted for 10/15/20/25% margins by default.

The saved JSON is compatible with TrainedLatencyPredictor in evo_search.py:
  linear    -> 10 rich features
  rf        -> 10 rich features
  phys_nnls -> 20 [physical + rich] features
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

# Make the project root importable when this file is executed directly as:
#   python predictors/build_predictors.py
# Python otherwise puts only predictors/ on sys.path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Support the canonical project layout (root-level modules) and the optional
# package layout used by some earlier builds.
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


def mape_pct(pred: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - y) / y) * 100.0)


def mae_ms(pred: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - y)))


def rmse_ms(pred: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - y) ** 2)))


def apply_safety_floor(pred: np.ndarray, measured_min_ms: float, margin_pct: float) -> tuple[np.ndarray, float]:
    if not (0.0 <= margin_pct < 100.0):
        raise ValueError(f"safety margin must be in [0,100), got {margin_pct}")
    floor = measured_min_ms * (1.0 - margin_pct / 100.0)
    return np.maximum(pred, floor), float(floor)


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
            raise RuntimeError("scipy is required for phys_nnls")
        Xb = np.hstack([X, np.ones((len(X), 1))])
        self.w, _ = nnls(Xb, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xb = np.hstack([X, np.ones((len(X), 1))])
        return Xb @ self.w


def loo_predict_ridge(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    pred = np.zeros(len(y), dtype=float)
    for i in range(len(y)):
        keep = np.ones(len(y), dtype=bool)
        keep[i] = False
        pred[i] = RidgeLatency(1.0).fit(X[keep], y[keep]).predict(X[i:i + 1])[0]
    return pred


def loo_predict_rf(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    pred = np.zeros(len(y), dtype=float)
    for i in range(len(y)):
        keep = np.ones(len(y), dtype=bool)
        keep[i] = False
        pred[i] = make_rf().fit(X[keep], y[keep]).predict(X[i:i + 1])[0]
    return pred


def loo_predict_phys(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    pred = np.zeros(len(y), dtype=float)
    for i in range(len(y)):
        keep = np.ones(len(y), dtype=bool)
        keep[i] = False
        pred[i] = PhysNNLS().fit(X[keep], y[keep]).predict(X[i:i + 1])[0]
    return pred


def load_architectures(path: str):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    items = data.get("pareto", data)
    if not isinstance(items, list):
        raise SystemExit("[!] architecture file must contain a list or {'pareto': [...]}")

    by_id = {}
    ordered = []
    for item in items:
        arch = item["arch"]
        aid = architecture_id(arch)
        if aid in by_id:
            raise SystemExit(f"[!] duplicate architecture id in frozen pool: {aid}")
        record = {
            "arch_id": aid,
            "arch": arch,
            "name": item.get("name", ""),
            "stored_macs_m": item.get("macs"),
        }
        by_id[aid] = record
        ordered.append(record)

    if len(ordered) != 42:
        raise SystemExit(f"[!] expected 42 frozen architectures, found {len(ordered)}")
    return ordered, by_id


def load_latency(path: str, by_id: dict):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    if len(rows) != 42:
        raise SystemExit(f"[!] expected 42 latency rows, found {len(rows)}")

    required = {"arch_id", *DEVICE_COLS.values()}
    missing = required.difference(rows[0].keys() if rows else [])
    if missing:
        raise SystemExit(f"[!] latency table missing columns: {sorted(missing)}")

    seen = set()
    lat_by_id = {}
    for row in rows:
        aid = row["arch_id"].strip()
        if aid in seen:
            raise SystemExit(f"[!] duplicate arch_id in latency table: {aid}")
        seen.add(aid)
        if aid not in by_id:
            raise SystemExit(f"[!] latency arch_id is not in frozen pool: {aid}")

        vals = {}
        for dev, col in DEVICE_COLS.items():
            try:
                v = float(row[col])
            except (TypeError, ValueError):
                raise SystemExit(f"[!] invalid {col} for arch_id={aid}: {row.get(col)!r}")
            if not np.isfinite(v) or v <= 0:
                raise SystemExit(f"[!] non-positive/non-finite {col} for arch_id={aid}: {v}")
            vals[dev] = v
        lat_by_id[aid] = vals

    frozen_ids = set(by_id)
    if seen != frozen_ids:
        miss = frozen_ids - seen
        extra = seen - frozen_ids
        raise SystemExit(
            f"[!] architecture-id mismatch: missing={len(miss)}, extra={len(extra)}"
        )
    return lat_by_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archs", required=True)
    ap.add_argument("--latency-csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--safety-margin-pct",
        type=float,
        default=20.0,
        help="empirical safety margin below the measured minimum (default: 20%%)",
    )
    ap.add_argument(
        "--sensitivity-margins",
        default="10,15,20,25",
        help="comma-separated margins for the safety-floor sensitivity audit",
    )
    args = ap.parse_args()

    if not (0.0 <= args.safety_margin_pct < 100.0):
        raise SystemExit("[!] --safety-margin-pct must be in [0,100)")
    try:
        sensitivity_margins = [float(x.strip()) for x in args.sensitivity_margins.split(",") if x.strip()]
    except ValueError as exc:
        raise SystemExit(f"[!] invalid --sensitivity-margins: {exc}")
    if any(not (0.0 <= m < 100.0) for m in sensitivity_margins):
        raise SystemExit("[!] every sensitivity margin must be in [0,100)")
    if args.safety_margin_pct not in sensitivity_margins:
        sensitivity_margins.append(args.safety_margin_pct)
    sensitivity_margins = sorted(set(sensitivity_margins))

    ordered, by_id = load_architectures(args.archs)
    lat_by_id = load_latency(args.latency_csv, by_id)

    rich = np.asarray(
        [arch_features(r["arch"]) for r in ordered],
        dtype=float,
    )
    phys = np.asarray(
        [arch_phys_features(r["arch"]) for r in ordered],
        dtype=float,
    )
    physical_plus_rich = np.hstack([phys, rich])

    print(
        f"[i] frozen pool: {len(ordered)} architectures\n"
        f"[i] rich features: {rich.shape[1]}\n"
        f"[i] physical+rich features: {physical_plus_rich.shape[1]}\n"
        f"[i] scikit-learn: {'available' if HAVE_SK else 'NOT AVAILABLE'}\n"
        f"[i] scipy NNLS: {'available' if HAVE_NNLS else 'NOT AVAILABLE'}"
    )

    if not HAVE_SK and not HAVE_NNLS:
        raise SystemExit(
            "[!] neither scikit-learn nor scipy is available; install at least scipy"
        )

    saved = {}
    sensitivity_rows = []

    print()
    print(f"[i] empirical safety margin: {args.safety_margin_pct:.1f}% below measured minimum")
    print(f"[i] sensitivity margins: {', '.join(f'{m:g}%' for m in sensitivity_margins)}")
    print()
    print(
        f"{'device':<16}"
        f"{'model':>12}"
        f"{'raw tau':>10}"
        f"{'safe tau':>10}"
        f"{'raw MAPE':>11}"
        f"{'safe MAPE':>12}"
        f"{'safe MAE':>11}"
        f"{'safe RMSE':>12}"
        f"{'raw min':>10}"
        f"{'safe floor':>12}"
        f"{'clamped':>9}"
    )
    print("-" * 125)

    for dev in DEVICE_COLS:
        y = np.asarray([lat_by_id[r["arch_id"]][dev] for r in ordered], dtype=float)
        measured_min = float(y.min())
        mac_tau = kendall_tau(rich[:, 0], y)

        raw_predictions = {
            "linear": loo_predict_ridge(rich, y),
        }
        if HAVE_SK:
            raw_predictions["rf"] = loo_predict_rf(rich, y)
        if HAVE_NNLS:
            raw_predictions["phys_nnls"] = loo_predict_phys(physical_plus_rich, y)

        candidate_metrics = {}
        for model_name, raw_pred in raw_predictions.items():
            safe_pred, safety_floor = apply_safety_floor(
                raw_pred, measured_min, args.safety_margin_pct
            )
            raw_tau = kendall_tau(raw_pred, y)
            safe_tau = kendall_tau(safe_pred, y)
            raw_mape = mape_pct(raw_pred, y)
            safe_mape = mape_pct(safe_pred, y)
            safe_mae = mae_ms(safe_pred, y)
            safe_rmse = rmse_ms(safe_pred, y)
            n_clamped = int(np.sum(raw_pred < safety_floor))

            candidate_metrics[model_name] = {
                "raw_pred": raw_pred,
                "safe_pred": safe_pred,
                "raw_tau": raw_tau,
                "safe_tau": safe_tau,
                "raw_mape": raw_mape,
                "safe_mape": safe_mape,
                "safe_mae": safe_mae,
                "safe_rmse": safe_rmse,
                "raw_min": float(raw_pred.min()),
                "safety_floor": safety_floor,
                "n_clamped": n_clamped,
            }

            print(
                f"{dev:<16}"
                f"{model_name:>12}"
                f"{raw_tau:>10.3f}"
                f"{safe_tau:>10.3f}"
                f"{raw_mape:>10.2f}%"
                f"{safe_mape:>11.2f}%"
                f"{safe_mae:>11.3f}"
                f"{safe_rmse:>12.3f}"
                f"{raw_pred.min():>10.3f}"
                f"{safety_floor:>12.3f}"
                f"{n_clamped:>9d}"
            )

            for margin in sensitivity_margins:
                sens_pred, sens_floor = apply_safety_floor(raw_pred, measured_min, margin)
                sensitivity_rows.append({
                    "device": dev,
                    "model": model_name,
                    "margin_pct": margin,
                    "measured_min_ms": measured_min,
                    "safety_floor_ms": sens_floor,
                    "raw_loo_tau": raw_tau,
                    "safe_loo_tau": kendall_tau(sens_pred, y),
                    "raw_loo_mape_pct": raw_mape,
                    "safe_loo_mape_pct": mape_pct(sens_pred, y),
                    "safe_loo_mae_ms": mae_ms(sens_pred, y),
                    "safe_loo_rmse_ms": rmse_ms(sens_pred, y),
                    "raw_min_prediction_ms": float(raw_pred.min()),
                    "n_clamped": int(np.sum(raw_pred < sens_floor)),
                })

        # Canonical selection criterion remains LOO Kendall tau, but it is now
        # evaluated after the SAME safety guard that search will use.
        chosen = max(candidate_metrics, key=lambda k: candidate_metrics[k]["safe_tau"])
        cm = candidate_metrics[chosen]
        safety_floor = cm["safety_floor"]

        common = {
            "features": None,
            "measured_min_ms": round(measured_min, 6),
            "safety_margin_pct": float(args.safety_margin_pct),
            "safety_floor_ms": round(safety_floor, 6),
            # Compatibility alias for downstream code not yet migrated. It now means
            # the margin-based empirical safety floor, NOT the measured minimum.
            "floor_ms": round(safety_floor, 6),
            "raw_loo_tau": round(float(cm["raw_tau"]), 6),
            "loo_tau": round(float(cm["safe_tau"]), 6),
            "raw_loo_mape_pct": round(float(cm["raw_mape"]), 4),
            "loo_mape_pct": round(float(cm["safe_mape"]), 4),
            "loo_mae_ms": round(float(cm["safe_mae"]), 6),
            "loo_rmse_ms": round(float(cm["safe_rmse"]), 6),
            "raw_min_prediction_ms": round(float(cm["raw_min"]), 6),
            "n_loo_predictions_clamped": int(cm["n_clamped"]),
            "macs_tau": round(float(mac_tau), 6),
            "selection_metric": "safety-clamped LOO Kendall tau",
        }

        if chosen == "linear":
            model = RidgeLatency(1.0).fit(rich, y)
            saved[dev] = {
                "type": "linear",
                "mean": model.mean.tolist(),
                "std": model.std.tolist(),
                "w": model.w.tolist(),
                **common,
                "features": list(FEATURE_NAMES),
            }
        elif chosen == "rf":
            saved[dev] = {
                "type": "rf",
                "X": rich.tolist(),
                "y": y.tolist(),
                **common,
                "features": list(FEATURE_NAMES),
            }
        else:
            model = PhysNNLS().fit(physical_plus_rich, y)
            saved[dev] = {
                "type": "phys_nnls",
                "w": model.w.tolist(),
                **common,
                "features": list(PHYS_FEATURE_NAMES) + list(FEATURE_NAMES),
            }

        print(
            f"[CHOSEN] {dev}: {chosen} | safe tau={cm['safe_tau']:.3f} | "
            f"safe MAPE={cm['safe_mape']:.2f}% | measured_min={measured_min:.3f} ms | "
            f"safety_floor={safety_floor:.3f} ms"
        )
        print("-" * 125)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(saved, f, indent=2)

    sensitivity_out = out.with_name("predictor_safety_floor_sensitivity.csv")
    with sensitivity_out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(sensitivity_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sensitivity_rows)

    print(f"[OK] saved predictors: {out}")
    print(f"[OK] saved safety-floor sensitivity audit: {sensitivity_out}")
    print("[OK] all four device predictors were fitted from the current clean 42x4 table.")
    print("[i] measured_min_ms is descriptive; safety_floor_ms is the empirical search guard.")
    print("[i] no historical predictor JSON was read or copied.")


if __name__ == "__main__":
    main()
