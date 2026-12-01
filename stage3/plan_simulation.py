"""
Planning simulation for the third stage (stage3/PROTOCOL.md section 8). Exploratory; uses second-stage data only.

Model: for target t, the per-seed hypervolume differences D (%, six primary endpoints) are drawn from a multivariate
normal with the target's stage-2 means (scaled by 0, 0.5 or 1) and between-seed standard deviations, and the
between-endpoint correlation estimated as in analyses/rule_null.py (seed differences centred and scaled within target,
12 vectors, 8 df). 60,000 draws per setting, seed 2025.

Rules
  seed-level (adopted): per endpoint, 95% t-interval over seeds; a direction is declared if the interval lies on that
                        side of zero on at least k endpoints and on the other side on none (k = 2; variants below);
  stage-2 rule        : D of the same sign in every seed and pooled interval (mean +/- 1.96 x latency-noise SD,
                        scaled by sqrt(3 / n)) excluding zero, on at least two endpoints.
Outputs: null rate (either direction, zero means) and power in the direction of the stage-2 verdict.

usage (from the repository root): python stage3/plan_simulation.py > stage3/out_plan_simulation.txt
"""
import json, os
import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TG = ["pc_cuda", "pc_cpu", "phone_gpu", "phone_cpu"]
EP = ["lfw_heldout", "cfp_fp", "agedb_30", "xqlfw", "calfw", "cplfw"]
DIRECTION = {"pc_cuda": +1, "pc_cpu": -1, "phone_gpu": -1, "phone_cpu": -1}   # stage-2 verdict or largest tendency
N = 60_000
J = {t: json.load(open(os.path.join(ROOT, "analyses", f"rule_robustness_{t}.json"))) for t in TG}
D = {t: np.array([J[t]["full"]["seed_pct"][e] for e in EP]).T for t in TG}
SD = {t: D[t].std(0, ddof=1) for t in TG}
MU = {t: D[t].mean(0) for t in TG}
NZ = {t: np.array([J[t]["full"]["pooled_sd_noise"][e] for e in EP]) for t in TG}
Z = np.vstack([(D[t] - D[t].mean(0)) / SD[t] for t in TG])
R = Z.T @ Z / (Z.shape[0] - len(TG)); d = np.sqrt(np.diag(R)); R = R / np.outer(d, d)


def draws(t, n, scale, rng):
    L = np.linalg.cholesky(np.outer(SD[t], SD[t]) * R + np.eye(6) * 1e-9)
    return rng.standard_normal((N, n, 6)) @ L.T + MU[t] * scale


def seed_level(x, level=0.95, k=2):
    n = x.shape[1]; m = x.mean(1); se = x.std(1, ddof=1) / np.sqrt(n)
    tc = stats.t.ppf(1 - (1 - level) / 2, n - 1)
    up = (m - tc * se > 0).sum(1); dn = (m + tc * se < 0).sum(1)
    return (up >= k) & (dn == 0), (dn >= k) & (up == 0)


def stage2_rule(x, t):
    n = x.shape[1]; m = x.mean(1); h = 1.96 * NZ[t] * np.sqrt(3 / n)
    pos = ((x > 0).all(1) & (m - h > 0)).sum(1) >= 2
    neg = ((x < 0).all(1) & (m + h < 0)).sum(1) >= 2
    return pos, neg


def rate(t, n, scale, rule, seed=2025, **kw):
    x = draws(t, n, scale, np.random.default_rng(seed))
    pos, neg = rule(x, t) if rule is stage2_rule else rule(x, **kw)
    if scale == 0:
        return float(np.mean(pos | neg))
    return float(np.mean(pos if DIRECTION[t] > 0 else neg))


print("Between-endpoint correlation: mean off-diagonal %.2f" % R[np.triu_indices(6, 1)].mean())
print("\n(1) Adopted seed-level rule (95%, at least 2 of 6, none opposite): null rate (either direction, mean over")
print("    targets) and power in the stage-2 direction, observed effect / half of it")
print("  seeds | null  | PC-CUDA     | PC-CPU      | Phone-GPU   | Phone-CPU")
for n in (3, 4, 5, 6, 7, 8, 10, 12):
    null = np.mean([rate(t, n, 0, seed_level) for t in TG])
    cells = [f"{rate(t, n, 1, seed_level):.2f} / {rate(t, n, .5, seed_level):.2f}" for t in TG]
    print(f"  {n:5d} | {null:.3f} | " + " | ".join(cells))
print("\n(2) Variants at seven seeds")
for level, k in ((0.95, 2), (0.975, 2), (0.98, 2), (0.99, 2), (0.95, 3)):
    null = np.mean([rate(t, 7, 0, seed_level, level=level, k=k) for t in TG])
    cells = [f"{rate(t, 7, 1, seed_level, level=level, k=k):.2f} / {rate(t, 7, .5, seed_level, level=level, k=k):.2f}"
             for t in ("pc_cuda", "phone_gpu", "pc_cpu")]
    print(f"  {level:.3f}, >= {k} of 6 | null {null:.3f} | PC-CUDA {cells[0]} | Phone-GPU {cells[1]} | PC-CPU {cells[2]}")
print("\n(3) Stage-2 rule: null rate (mean over targets) and PC-CUDA power, observed / half")
for n in (3, 5, 7, 10, 12):
    null = np.mean([rate(t, n, 0, stage2_rule) for t in TG])
    print(f"  {n:2d} seeds | null {null:.3f} | PC-CUDA {rate('pc_cuda', n, 1, stage2_rule):.2f} / "
          f"{rate('pc_cuda', n, .5, stage2_rule):.2f}")
