"""
Exploratory: where does the PC-CPU predictor's error come from? Splits the predictor's signed and absolute
percentage error into thirds of measured latency (fastest, middle, slowest), on
(a) the 42-architecture profiling pool, using leave-one-out predictions of the selected NNLS predictor
    (20 features, floor-clamped at 0.8 x the minimum measured latency), and
(b) the 65-architecture PC-CPU validation pool, using the clamped predictions stored with the search fronts.
Signed error = (predicted - measured) / measured; positive = overestimate.
Run from the repository root:  python analyses/pc_cpu_error_by_tertile.py
"""
import sys, os, csv, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from scipy.optimize import nnls

class NN:
    def fit(s, X, y): s.w = nnls(np.hstack([X, np.ones((len(X), 1))]), y)[0]; return s
    def predict(s, X): return np.hstack([X, np.ones((len(X), 1))]) @ s.w

def loo(X, y):
    p = np.zeros(len(y))
    for i in range(len(y)):
        k = np.arange(len(y)) != i; p[i] = NN().fit(X[k], y[k]).predict(X[i:i + 1])[0]
    return p

def report(name, pred, y):
    e = (pred - y) / y * 100; o = np.argsort(y); thirds = np.array_split(o, 3)
    print(f"{name}: n={len(y)}  MAPE {np.mean(np.abs(e)):.1f}%  mean signed {np.mean(e):+.1f}%")
    for lab, idx in zip(("fastest", "middle", "slowest"), thirds):
        print(f"   {lab:8s} third ({y[idx].min():.1f}-{y[idx].max():.1f} ms, n={len(idx)}): "
              f"mean signed {np.mean(e[idx]):+.1f}%  MAPE {np.mean(np.abs(e[idx])):.1f}%")

df, R, Ph = pool(); X20 = np.hstack([Ph, R])
y = df[COLS["PC-CPU"]].values.astype(float)
report("(a) profiling pool, LOO NNLS-20, clamped", np.maximum(loo(X20, y), 0.8 * y.min()), y)

Rv = os.path.join(D, "results", "stage2")
meas = {r["arch_id"]: float(r["exec_median_ms"]) for r in csv.DictReader(open(os.path.join(Rv, "latency", "pc_cpu", "summary.csv"), encoding="utf-8-sig"))}
pool_json = json.load(open(os.path.join(Rv, "latency", "pools", "pc_cpu.json"), encoding="utf-8-sig"))
pred = {}
for path in pool_json["fronts"].values():
    for e in json.load(open(os.path.join(D, path), encoding="utf-8-sig"))["pareto"]:
        pred.setdefault(e["arch_id"], e.get("predicted_latency_ms_by_target", {}).get("PC-torch-cpu", e.get("predicted_latency_ms")))
ids = sorted(meas)
report("(b) validation pool, stored clamped predictions", np.array([pred[a] for a in ids], float), np.array([meas[a] for a in ids]))
