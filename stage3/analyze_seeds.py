"""
Third-stage analysis (stage3/PROTOCOL.md sections 4-5): seed-level comparison of predictor-guided and MACs-guided
searches with the three second-stage seeds (1337, 2027, 3141) and the four third-stage seeds (4099, 5101, 6151, 7177).

Per session (stage 2 or stage 3), target t, seed s and primary endpoint e (section 4):
  measured fronts of the MACs run and of the predictor run of s on (median latency over 15 rounds, accuracy e);
  HV with reference (1.1 x max median latency over the session's finalists, min accuracy e over them - 0.1);
  D = 100 (HV_pred - HV_MACs) / HV_MACs. Bridge architectures (stage 3) enter no front and no reference.
Primary rule (section 5): per endpoint, mean of D over seeds with a 95% t-interval; "predictor better" if the interval
lies above zero on >= 2 of 6 endpoints and below zero on none ("MACs better" symmetric); exact two-sided sign-flip
randomization p over all 2^n sign patterns. Secondary readings (a)-(k) and the bridge diagnostic as in section 5/3.

usage (from the project root):
  python stage3/analyze_seeds.py --dry-run        three stage-2 seeds only; must reproduce the published stage-2 D
  python stage3/analyze_seeds.py                  all seven seeds (needs the stage-3 searches, sessions, endpoints)
Outputs: results/stage3/analysis/<target>.json, out_seed_level_<target>.txt (dry run: dryrun_<target>.txt)
Works in the working folder (second stage in results/revision) and in the public repository (results/stage2).
"""
import argparse, itertools, json, os, sys
import numpy as np, pandas as pd
from scipy import stats

ROOT = os.environ.get("LATFACENAS_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results")
S2 = "stage2" if os.path.isdir(os.path.join(RES, "stage2", "latency")) else "revision"
AN = "analyses" if os.path.isdir(os.path.join(ROOT, "analyses")) else "revision_analyses"
TARGETS = ["pc_cuda", "pc_cpu", "phone_gpu", "phone_cpu"]
PRIMARY = ["lfw_heldout", "cfp_fp", "agedb_30", "xqlfw", "calfw", "cplfw"]
SEEDS2, SEEDS3 = (1337, 2027, 3141), (4099, 5101, 6151, 7177)
TG = {"pc_cuda": "PC-torch-cuda", "pc_cpu": "PC-torch-cpu", "phone_gpu": "Phone-GPU", "phone_cpu": "Phone-CPU"}
B, NG = 5000, 201
REF_VARIANTS = [(1.1, 0.1), (1.1, 1.0), (1.1, 3.0), (1.5, 0.1), (1.5, 1.0), (1.5, 3.0)]


# ---------------------------------------------------------------- data of one validation session
class Session:
    def __init__(self, stage, t, seeds):
        self.stage, self.t, self.seeds = stage, t, seeds
        pool = json.load(open(os.path.join(RES, stage, "latency", "pools", f"{t}.json"), encoding="utf-8-sig"))
        self.pool = pool
        self.src = {e["arch_id"]: set(e["sources"]) for e in pool["pareto"]}
        d = os.path.join(RES, stage, "latency", t)
        if t.startswith("pc_"):
            S = pd.read_csv(os.path.join(d, "summary.csv"), encoding="utf-8-sig"); cols = [f"exec_r{i}_ms" for i in range(1, 16)]
        else:
            S = pd.read_csv(os.path.join(d, "final.csv"), encoding="utf-8-sig"); cols = [f"r{i}_ms" for i in range(1, 16)]
        S = S.set_index("arch_id"); X = S[cols].astype(float)
        assert set(X.index) == set(self.src), f"{stage}/{t}: pool and measurement disagree"
        self.all_ids = list(X.index)
        self.bridge = np.array(["bridge" in self.src[i] for i in self.all_ids])
        keep = ~self.bridge
        self.ids = [i for i, k in zip(self.all_ids, keep) if k]
        Xv = X.values
        self.med_all = np.median(Xv, 1)
        self.med = self.med_all[keep]
        rng = np.random.default_rng(2025); RS = rng.integers(0, len(cols), size=(B, len(cols)))
        self.BM = np.stack([np.median(Xv[keep][:, r], 1) for r in RS])          # same resampling as stage 2
        self.macs = S.loc[self.ids, "macs_m"].astype(float).values
        acc = os.path.join(RES, stage, "endpoint_accuracy.csv")
        self.E = pd.read_csv(acc).set_index("arch_id").loc[self.ids]
        self.M = {(k, s): np.array([(f"macs_s{s}" if k == "macs" else f"model_{t}_s{s}") in self.src[i] for i in self.ids])
                  for k in ("macs", "model") for s in seeds}

    def floor(self, e):
        return float(self.E[e].values.astype(float).min())


def nd(L, A):
    o = np.lexsort((-A, L)); best = -np.inf; keep = []
    for k in o:
        if A[k] > best + 1e-12:
            keep.append(k); best = A[k]
    return np.array(keep)


def hv(L, A, ref):
    k = nd(L, A); L, A = L[k], A[k]
    m = (L < ref[0]) & (A > ref[1]); L, A = L[m], A[m]
    if len(L) == 0:
        return 0.0
    return float(np.sum((np.append(L[1:], ref[0]) - L) * (A - ref[1])))


def attain(L, A, grid):
    o = np.argsort(L); Ls = L[o]; Am = np.maximum.accumulate(A[o])
    j = np.searchsorted(Ls, grid, side="right") - 1
    out = np.full(len(grid), np.nan); ok = j >= 0; out[ok] = Am[j[ok]]
    return out


def seed_values(sess, e, f_lat=1.1, d_acc=0.1, floor=None, boot=False, scale="pct"):
    """D (or L) per seed for one endpoint; optional per-resample arrays (B) for the stage-2 rule."""
    A = sess.E[e].values.astype(float)
    ref = (f_lat * sess.med.max(), (A.min() if floor is None else floor) - d_acc)
    pts, bss = [], []
    for s in sess.seeds:
        a, b = sess.M[("model", s)], sess.M[("macs", s)]
        hp, hm = hv(sess.med[a], A[a], ref), hv(sess.med[b], A[b], ref)
        pts.append(100 * (hp - hm) / hm if scale == "pct" else 100 * np.log(hp / hm))
        if boot:
            bp = np.array([hv(sess.BM[j, a], A[a], ref) for j in range(B)])
            bm = np.array([hv(sess.BM[j, b], A[b], ref) for j in range(B)])
            bss.append(100 * (bp - bm) / bm)
    return np.array(pts), (np.array(bss) if boot else None)


def matched_budget(sess, e):
    A = sess.E[e].values.astype(float); out = []
    for s in sess.seeds:
        a, b = sess.M[("model", s)], sess.M[("macs", s)]
        g = np.linspace(max(sess.med[a].min(), sess.med[b].min()), min(sess.med[a].max(), sess.med[b].max()), NG)
        out.append(float(np.nanmean(attain(sess.med[a], A[a], g) - attain(sess.med[b], A[b], g))))
    return np.array(out)


# ---------------------------------------------------------------- rules
def signflip_p(x):
    n = len(x); obs = abs(x.mean())
    signs = np.array(list(itertools.product((1, -1), repeat=n)))
    return float(np.mean(np.abs((signs * x).mean(1)) >= obs - 1e-12))


def seed_rule(Dm, endpoints, k=2, level=0.95):
    """Dm: seeds x endpoints. Returns verdict and per-endpoint rows."""
    n = Dm.shape[0]; tc = stats.t.ppf(1 - (1 - level) / 2, n - 1); rows = {}
    up = dn = 0
    for j, e in enumerate(endpoints):
        x = Dm[:, j]; m = x.mean(); se = x.std(ddof=1) / np.sqrt(n); lo, hi = m - tc * se, m + tc * se
        sg = "+" if lo > 0 else ("-" if hi < 0 else "0"); up += sg == "+"; dn += sg == "-"
        rows[e] = dict(values=[float(v) for v in x], mean=float(m), ci=[float(lo), float(hi)], sign=sg, p_signflip=signflip_p(x))
    v = "predictor better" if up >= k and dn == 0 else ("MACs better" if dn >= k and up == 0 else
         ("no consistent difference" if up >= k or dn >= k else "no difference"))
    return v, up, dn, rows


def stage2_rule(points, boots, endpoints):
    """points: seeds x endpoints; boots: list per endpoint of (seeds x B) arrays."""
    up = dn = 0; rows = {}
    for j, e in enumerate(endpoints):
        pts = points[:, j]; pooled = boots[j].mean(0); lo, hi = np.percentile(pooled, [2.5, 97.5])
        sg = "+" if (pts > 0).all() and lo > 0 else ("-" if (pts < 0).all() and hi < 0 else "0")
        up += sg == "+"; dn += sg == "-"; rows[e] = dict(pooled=float(pts.mean()), ci=[float(lo), float(hi)], sign=sg)
    return ("P" if up >= 2 else ("M" if dn >= 2 else "none")), up, dn, rows


def fmt_rule(title, res, L):
    v, up, dn, rows = res
    L.append(f"{title}: '+' on {up}, '-' on {dn} -> {v}")
    for e, r in rows.items():
        if "values" in r:
            L.append(f"    {e:12s} " + " ".join(f"{x:+7.1f}" for x in r["values"]) +
                     f" | mean {r['mean']:+7.2f} [{r['ci'][0]:+7.2f},{r['ci'][1]:+7.2f}] {r['sign']} | sign-flip p {r['p_signflip']:.3f}")
        else:
            L.append(f"    {e:12s} pooled {r['pooled']:+7.2f} [{r['ci'][0]:+7.2f},{r['ci'][1]:+7.2f}] {r['sign']}")


def taub(x, y):
    dx = np.sign(x[:, None] - x[None, :]); dy = np.sign(y[:, None] - y[None, :]); iu = np.triu_indices(len(x), 1)
    dx, dy = dx[iu], dy[iu]; nx, ny = np.sum(dx != 0), np.sum(dy != 0)
    return float(np.sum(dx * dy) / np.sqrt(nx * ny)) if nx and ny else float("nan")


def front_metrics(path):
    P = json.load(open(path, encoding="utf-8-sig"))["pareto"]
    ks = [k for e in P for s in e["arch"]["k"] for k in s]; ts = [x for e in P for s in e["arch"]["t"] for x in s]
    return dict(n=len(P), bpm=float(np.mean([e["n_blocks"] / e["macs_m"] * 100 for e in P])),
                k7=100 * sum(k == 7 for k in ks) / len(ks), t=float(np.mean(ts)))


def front_path(stage, kind, t, s):
    if kind == "macs":
        return os.path.join(RES, stage, "search", f"macs_s{s}.json")
    if stage == S2 and s == 1337:
        return os.path.join(RES, "stage03", f"{t}.json")
    return os.path.join(RES, stage, "search", f"model_{t}_s{s}.json")


# ---------------------------------------------------------------- per target
def analyse(t, dry):
    L, out = [], {"target": t}
    s2 = Session(S2, t, SEEDS2)
    ref = json.load(open(os.path.join(ROOT, AN, f"rule_robustness_{t}.json")))["full"]["seed_pct"]
    D2 = np.array([seed_values(s2, e)[0] for e in PRIMARY]).T                       # 3 x 6
    pub = np.array([ref[e] for e in PRIMARY]).T
    dev = float(np.abs(D2 - pub).max())
    L.append(f"target {t}: stage-2 session {len(s2.ids)} finalists. Reproduction of the published stage-2 D "
             f"(analyses/rule_robustness_{t}.json): max |difference| = {dev:.2e} -> {'OK' if dev < 1e-9 else 'MISMATCH'}")
    out["stage2_reproduction_max_abs_diff"] = dev
    sessions = [s2]
    if not dry:
        s3 = Session("stage3", t, SEEDS3); sessions.append(s3)
        L.append(f"stage-3 session: {len(s3.ids)} finalists + {int(s3.bridge.sum())} bridge architectures")
        # bridge diagnostic (section 3)
        bid = [i for i, b in zip(s3.all_ids, s3.bridge) if b]
        m3 = np.array([s3.med_all[s3.all_ids.index(i)] for i in bid])
        all2 = s2.all_ids; m2 = np.array([s2.med_all[all2.index(i)] for i in bid])
        tb, ratio = taub(m3, m2), float(np.median(m3 / m2))
        ok = tb >= 0.80 and 0.95 <= ratio <= 1.05
        L.append(f"bridge diagnostic: tau-b {tb:.3f}, median ratio stage3/stage2 {ratio:.3f} -> "
                 f"{'consistent' if ok else 'between-session shift'}")
        out["bridge"] = dict(tau_b=tb, median_ratio=ratio, consistent=ok)
    seeds = [s for ss in sessions for s in ss.seeds]
    out["seeds"] = seeds
    L.append("accuracy floors (minimum over each session's finalists): " + "; ".join(
        f"{e} " + " / ".join(f"{ss.floor(e):.2f}" for ss in sessions) for e in PRIMARY))
    D = np.vstack([np.array([seed_values(ss, e)[0] for e in PRIMARY]).T for ss in sessions])   # n x 6
    out["D"] = {e: [float(v) for v in D[:, j]] for j, e in enumerate(PRIMARY)}

    prim = seed_rule(D, PRIMARY); fmt_rule(f"\nPRIMARY seed-level rule, n = {len(seeds)} (seeds {', '.join(map(str, seeds))})", prim, L)
    out["primary"] = dict(verdict=prim[0], npos=prim[1], nneg=prim[2], rows=prim[3])

    # (a) mean over endpoints, one t-test
    m6 = D.mean(1); tt = stats.ttest_1samp(m6, 0.0)
    L.append(f"\n(a) six-endpoint mean per seed: " + " ".join(f"{v:+.1f}" for v in m6) +
             f" | mean {m6.mean():+.2f}, t-test p = {tt.pvalue:.4f}, sign-flip p = {signflip_p(m6):.3f}")
    out["a_mean6"] = dict(values=[float(v) for v in m6], p_t=float(tt.pvalue), p_signflip=signflip_p(m6))

    # (b) stage-2 rule on all seeds, pooled interval from resamples within each session
    pts, boots = [], []
    for e in PRIMARY:
        p_e, b_e = [], []
        for ss in sessions:
            p, b = seed_values(ss, e, boot=True); p_e.append(p); b_e.append(b)
        pts.append(np.concatenate(p_e)); boots.append(np.vstack(b_e))
    r = stage2_rule(np.array(pts).T, boots, PRIMARY); fmt_rule("\n(b) stage-2 rule on all seeds", r, L)
    out["b_stage2_rule"] = dict(verdict=r[0], npos=r[1], nneg=r[2])

    if not dry:
        n2 = len(SEEDS2)
        r = seed_rule(D[n2:], PRIMARY); fmt_rule("\n(c) new seeds only (n = 4)", r, L)
        out["c_new_only"] = dict(verdict=r[0], npos=r[1], nneg=r[2], rows=r[3])
    r = seed_rule(D[1:], PRIMARY); fmt_rule(f"\n(d) without seed 1337 (n = {len(seeds) - 1})", r, L)
    out["d_without_1337"] = dict(verdict=r[0], npos=r[1], nneg=r[2])

    MB = np.vstack([np.array([matched_budget(ss, e) for e in PRIMARY]).T for ss in sessions])
    r = seed_rule(MB, PRIMARY); fmt_rule("\n(e) accuracy at matched latency budgets (points), primary rule", r, L)
    out["e_matched_budget"] = dict(verdict=r[0], npos=r[1], nneg=r[2], rows=r[3])

    common = {e: min(ss.floor(e) for ss in sessions) for e in PRIMARY}
    Dc = np.vstack([np.array([seed_values(ss, e, floor=common[e])[0] for e in PRIMARY]).T for ss in sessions])
    r = seed_rule(Dc, PRIMARY); fmt_rule("\n(f) common accuracy floor for all seeds (min over both stages - 0.1)", r, L)
    out["f_common_floor"] = dict(verdict=r[0], npos=r[1], nneg=r[2], rows=r[3])
    out["f_ref_variants"] = {}
    for fl, da in REF_VARIANTS:
        Dv = np.vstack([np.array([seed_values(ss, e, f_lat=fl, d_acc=da)[0] for e in PRIMARY]).T for ss in sessions])
        v = seed_rule(Dv, PRIMARY); out["f_ref_variants"][f"{fl}x_lat_minus_{da}"] = v[0]
        L.append(f"    reference ({fl} x max latency, min accuracy - {da}): '+' on {v[1]}, '-' on {v[2]} -> {v[0]}")

    ep5 = [e for e in PRIMARY if e != "xqlfw"]
    r = seed_rule(D[:, [PRIMARY.index(e) for e in ep5]], ep5); fmt_rule("\n(g) without XQLFW (>= 2 of 5)", r, L)
    out["g_without_xqlfw"] = dict(verdict=r[0], npos=r[1], nneg=r[2])

    if not dry:
        s3 = sessions[1]
        # (h) tie-rule re-ranking regret over the stage-3 pool (bridge excluded), as in stage 2
        pl = {}
        for s in SEEDS3:
            for k in ("macs", "model"):
                for e in json.load(open(front_path("stage3", k, t, s), encoding="utf-8-sig"))["pareto"]:
                    pl.setdefault(e["arch_id"], e["predicted_latency_ms_by_target"][TG[t]])
        pred = np.array([pl[i] for i in s3.ids]); L.append("\n(h) tie-rule regret over the stage-3 pool (mean over 60 thresholds; MACs | predictor)")
        out["h_regret"] = {}
        for e in PRIMARY:
            acc = s3.E[e].values.astype(float); th = np.linspace(acc.min(), acc.max(), 60); res = []
            for key in (s3.macs, pred):
                rr = []
                for tv in th:
                    el = np.where(acc >= tv - 1e-9)[0]; pick = el[np.argmin(key[el])]; best = s3.med[el].min()
                    v = (s3.med[pick] - best) / best * 100
                    rr.append(v if (s3.BM[:, pick] > s3.BM[:, el].min(1) + 1e-12).mean() >= 0.95 else 0.0)
                res.append((float(np.mean(rr)), int(np.sum(np.array(rr) > 0))))
            out["h_regret"][e] = res
            L.append(f"    {e:12s} MACs {res[0][0]:5.2f}% ({res[0][1]}/60) | predictor {res[1][0]:5.2f}% ({res[1][1]}/60)")
        # (j) out-of-sample fidelity on the new finalists
        nb = {e["arch_id"]: e["n_blocks"] for e in s3.pool["pareto"]}
        y = s3.med; X = {"predictor": pred, "MACs": s3.macs, "blocks": np.array([nb[i] for i in s3.ids], float)}
        rng = np.random.default_rng(2025); BB = [rng.integers(0, len(y), len(y)) for _ in range(2000)]
        out["j_fidelity"] = {}; parts = []
        for k, x in X.items():
            bs = np.array([taub(x[b], y[b]) for b in BB]); lo, hi = np.nanpercentile(bs, [2.5, 97.5])
            out["j_fidelity"][k] = [taub(x, y), float(lo), float(hi)]; parts.append(f"{k} {taub(x, y):.3f} [{lo:.2f},{hi:.2f}]")
        L.append(f"\n(j) Kendall tau-b with measured latency, stage-3 finalists (n = {len(y)}): " + " | ".join(parts))

    # (i) front structure over all seeds
    L.append("\n(i) front structure per seed (blocks per 100 M MACs / k = 7 share % / mean expansion)")
    out["i_fronts"] = {}
    for kind in ("model", "macs"):
        vals = [front_metrics(front_path(ss.stage, kind, t, s)) for ss in sessions for s in ss.seeds]
        out["i_fronts"][kind] = vals
        L.append(f"    {kind:5s} " + " | ".join(f"{v['bpm']:.2f}/{v['k7']:.1f}/{v['t']:.2f}" for v in vals) +
                 f" | mean bpm {np.mean([v['bpm'] for v in vals]):.2f} [{min(v['bpm'] for v in vals):.2f}-{max(v['bpm'] for v in vals):.2f}]")

    # (k) symmetric log-ratio scale
    Lr = np.vstack([np.array([seed_values(ss, e, scale="log")[0] for e in PRIMARY]).T for ss in sessions])
    r = seed_rule(Lr, PRIMARY); fmt_rule("\n(k) log-ratio scale 100 ln(HV_pred / HV_MACs), primary rule", r, L)
    out["k_log_ratio"] = dict(verdict=r[0], npos=r[1], nneg=r[2], rows=r[3])
    return L, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--targets", nargs="+", default=TARGETS)
    a = ap.parse_args()
    od = os.path.join(RES, "stage3", "analysis"); os.makedirs(od, exist_ok=True)
    for t in a.targets:
        L, out = analyse(t, a.dry_run)
        name = f"dryrun_{t}" if a.dry_run else f"out_seed_level_{t}"
        open(os.path.join(od, name + ".txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
        if not a.dry_run:
            json.dump(out, open(os.path.join(od, f"{t}.json"), "w"), indent=1)
        print("\n".join(L), flush=True)
        print("-" * 100)


if __name__ == "__main__":
    main()
