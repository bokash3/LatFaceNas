"""
Exploratory (not specified in the analysis plan): how often the pre-specified claim rule declares a winner when the
cost objective has no effect, given three seeds (and, for comparison, two).
Inputs: rule_robustness_<target>.json for the four targets (run rule_robustness.py first).
Null model per target: the six per-seed HV differences (%) are drawn from a zero-mean multivariate normal whose
standard deviations are the target's between-seed standard deviations and whose correlation across endpoints is
(i) the correlation estimated from all targets (seed differences centred and scaled within each target; 8 df),
(ii) zero (independent endpoints) or (iii) one (identical endpoints). The pooled interval is mean +/- 1.96 x the
target's latency-noise standard deviation of the pooled difference (from the round resamples). 200,000 draws, seed 2025.
usage: python rule_null.py
"""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
TG = ["pc_cuda", "pc_cpu", "phone_gpu", "phone_cpu"]
EP = ["lfw_heldout", "cfp_fp", "agedb_30", "xqlfw", "calfw", "cplfw"]
J = {t: json.load(open(os.path.join(HERE, f"rule_robustness_{t}.json"))) for t in TG}
D = {t: np.array([J[t]["full"]["seed_pct"][e] for e in EP]).T for t in TG}          # 3 seeds x 6
SD = {t: D[t].std(0, ddof=1) for t in TG}
NZ = {t: np.array([J[t]["full"]["pooled_sd_noise"][e] for e in EP]) for t in TG}
Z = np.vstack([(D[t] - D[t].mean(0)) / SD[t] for t in TG])                        # 12 x 6
Rhat = Z.T @ Z / (Z.shape[0] - len(TG)); d = np.sqrt(np.diag(Rhat)); Rhat = Rhat / np.outer(d, d)
iu = np.triu_indices(6, 1)
print("Between-endpoint correlation of seed differences (centred and scaled within target, 12 seed-vectors, 8 df):")
print(f"  mean off-diagonal {Rhat[iu].mean():.2f}, range {Rhat[iu].min():.2f} to {Rhat[iu].max():.2f}")
rng = np.random.default_rng(2025); N = 200_000

def fp_rate(sd, nz, Rm, nseeds):
    C = np.outer(sd, sd) * Rm + np.eye(6) * 1e-9
    L = np.linalg.cholesky(C)
    x = rng.standard_normal((N, nseeds, 6)) @ L.T                                  # N x seeds x 6
    m = x.mean(1); h = 1.96 * nz
    pos = (x > 0).all(1) & (m - h > 0); neg = (x < 0).all(1) & (m + h < 0)
    npos, nneg = pos.sum(1), neg.sum(1)
    return np.mean((npos >= 2) | (nneg >= 2))

print("\nProbability that the rule declares a winner (either direction) under no effect of the cost objective:")
print(f"  {'target':10s} {'3 seeds: est. corr':>19s} {'independent':>12s} {'identical':>10s} | {'2 seeds: est. corr':>19s}")
for t in TG:
    r3 = fp_rate(SD[t], NZ[t], Rhat, 3); i3 = fp_rate(SD[t], NZ[t], np.eye(6), 3); o3 = fp_rate(SD[t], NZ[t], np.ones((6, 6)), 3)
    r2 = fp_rate(SD[t], NZ[t] * np.sqrt(3 / 2), Rhat, 2)
    print(f"  {t:10s} {r3:19.3f} {i3:12.3f} {o3:10.3f} | {r2:19.3f}")
print("\nIdealized limits with negligible latency noise: identical endpoints 2 x 0.5^3 = 0.25 (three seeds), 0.50 (two seeds);")
p = 1 / 8; q = 1 - p
pge2 = 1 - q**6 - 6 * p * q**5
print(f"independent endpoints, three seeds: P(>=2 of 6 unanimous in a given direction) = {pge2:.3f} per direction, "
      f"about {2 * pge2:.2f} for either direction (minus a small overlap).")
