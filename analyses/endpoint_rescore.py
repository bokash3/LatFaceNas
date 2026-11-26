"""
Exploratory (not specified in the analysis plan): endpoint accuracies recomputed from stored per-pair scores
(stage2/endpoint_scores.py) for two questions.

  overlap  XQLFW, CALFW and CPLFW without the pairs that involve an identity of the search pairs (LFW pairs 1-2,000).
           CALFW and CPLFW keep LFW's identity folds, so their folds 1-3 consist only of search identities and fold 4
           partly; as for held-out LFW, only folds 5-10 (pairs 2,401-6,000) are used, and the script checks that they
           share no identity with the search pairs. XQLFW reshuffles identities over its folds, so its overlapping
           pairs are removed inside every fold. Thresholds are chosen on the remaining pairs of the other folds with the
           grid and rule of stage2/evaluate_endpoints.py. Held-out LFW, CFP-FP and AgeDB-30 are unchanged.
  compare  two score sets (e.g. --bn ema and --bn cumulative recalibration): per endpoint, the mean and largest change
           and Kendall tau-b between the two accuracy vectors over all architectures.

usage:
  python endpoint_rescore.py overlap --scores ../results/stage2/endpoint_scores/ema_200 --bin-dir <faces_emore>
         --lfw-pairs <pairs.txt> --xqlfw-pairs <xqlfw_pairs.txt> --calfw-zip <calfw.zip> --cplfw-zip <cplfw.zip>
  python endpoint_rescore.py compare --a ../results/stage2/endpoint_scores/endpoint_accuracy_ema_200.csv
         --b ../results/stage2/endpoint_scores/endpoint_accuracy_cumulative_200.csv
"""
import argparse, csv, os, pickle, re, zipfile
import numpy as np

THRESHOLDS = np.arange(-1.0, 1.0, 0.005)
EPS = ["lfw_full", "lfw_heldout", "cfp_fp", "agedb_30", "xqlfw", "calfw", "cplfw"]
HERE = os.path.dirname(os.path.abspath(__file__))


def fold_accuracy(sims, issame, folds, keep):
    """Mean over folds of the test accuracy, threshold chosen on the kept pairs of the other folds
    (with keep all True and consecutive folds this equals evaluate_endpoints.kfold_accuracy)."""
    accs = []
    for k in np.unique(folds[keep]):
        tr = (folds != k) & keep; te = (folds == k) & keep
        best_t, best_a = 0.0, 0.0
        for t in THRESHOLDS:
            a = np.mean((sims[tr] > t) == issame[tr])
            if a > best_a: best_a, best_t = a, t
        accs.append(np.mean((sims[te] > best_t) == issame[te]))
    return float(np.mean(accs)) * 100.0


def issame_of(bin_path):
    return np.asarray(pickle.load(open(bin_path, "rb"), encoding="bytes")[1], bool)


def lfw_ids(path):
    L = [l.split() for l in open(path, encoding="utf-8").read().splitlines()[1:] if l.strip()]
    assert len(L) == 6000
    return [({p[0]} if len(p) == 3 else {p[0], p[2]}) for p in L], np.array([len(p) == 3 for p in L])


def zip_ids(path, name):
    """pairs in the order written by stage2/convert_pairs_to_bin.py (layout: fold k = positives 300k..300k+299,
    then negatives 300k..300k+299, in file order)"""
    z = zipfile.ZipFile(path)
    lines = [l.strip() for l in z.read(f"{name}/pairs_{name.upper()}.txt").decode().splitlines() if l.strip()]
    ident = lambda s: re.sub(r"_\d+\.jpg$", "", s.split()[0])
    pairs = [(ident(lines[2 * i]), ident(lines[2 * i + 1]), int(lines[2 * i].split()[1])) for i in range(6000)]
    pos = [p for p in pairs if p[2] > 0]; neg = [p for p in pairs if p[2] == 0]
    out = []
    for k in range(10):
        out += [({a, b}, True) for a, b, _ in pos[300 * k:300 * (k + 1)]] + [({a, b}, False) for a, b, _ in neg[300 * k:300 * (k + 1)]]
    return [o[0] for o in out], np.array([o[1] for o in out])


def taub(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    dx = np.sign(x[:, None] - x[None, :]); dy = np.sign(y[:, None] - y[None, :])
    iu = np.triu_indices(len(x), 1); dx, dy = dx[iu], dy[iu]
    nx, ny = np.sum(dx != 0), np.sum(dy != 0)
    return float(np.sum(dx * dy) / np.sqrt(nx * ny)) if nx and ny else float("nan")


def overlap(a):
    lfw, _ = lfw_ids(a.lfw_pairs); search = set().union(*lfw[:2000])
    ids = {"xqlfw": lfw_ids(a.xqlfw_pairs), "calfw": zip_ids(a.calfw_zip, "calfw"), "cplfw": zip_ids(a.cplfw_zip, "cplfw")}
    iss = {n: issame_of(os.path.join(a.bin_dir, f"{n}.bin")) for n in ("lfw", "cfp_fp", "agedb_30", "xqlfw", "calfw", "cplfw")}
    keep = {}
    for n, (P, lab) in ids.items():
        if not np.array_equal(lab, iss[n]):
            raise SystemExit(f"{n}: labels of the pair list in bin order disagree with {n}.bin")
        clean = np.array([not (p & search) for p in P])
        if n in ("calfw", "cplfw"):
            keep[n] = np.arange(6000) >= 2400
            if not clean[keep[n]].all(): raise SystemExit(f"{n}: folds 5-10 share identities with the search pairs")
        else:
            keep[n] = clean
    folds = np.repeat(np.arange(10), 600); fh = np.repeat(np.arange(6), 600)
    ref = {r["arch_id"]: r for r in csv.DictReader(open(os.path.join(HERE, "..", "results", "stage2", "endpoint_accuracy.csv"), encoding="utf-8"))}
    files = sorted(f for f in os.listdir(a.scores) if f.endswith(".npz") and f[:-4] in ref)   # the 137 evaluated architectures
    rows, d = [], {n: [] for n in ids}
    for fn in files:
        aid = fn[:-4]; s = np.load(os.path.join(a.scores, fn))
        r = {"arch_id": aid}
        r["lfw_full"] = fold_accuracy(s["lfw"].astype(np.float64), iss["lfw"], folds, np.ones(6000, bool))
        r["lfw_heldout"] = fold_accuracy(s["lfw"][2400:].astype(np.float64), iss["lfw"][2400:], fh, np.ones(3600, bool))
        for n in ("cfp_fp", "agedb_30"):          # CFP-FP has 7,000 pairs: ten consecutive folds of n/10 as in KFold
            m = len(iss[n]); r[n] = fold_accuracy(s[n].astype(np.float64), iss[n], np.repeat(np.arange(10), m // 10), np.ones(m, bool))
        for n in ids:
            full = fold_accuracy(s[n].astype(np.float64), iss[n], folds, np.ones(6000, bool))
            r[n] = fold_accuracy(s[n].astype(np.float64), iss[n], folds, keep[n]); d[n].append((full, r[n]))
        if aid in ref:
            r.update({k: ref[aid][k] for k in ("macs_m", "n_blocks", "sources", "arch_json")})
        rows.append(r)
    out = os.path.join(os.path.dirname(os.path.abspath(a.scores)), "endpoint_accuracy_nooverlap.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["arch_id", "macs_m", "n_blocks", "sources"] + EPS + ["arch_json"]); w.writeheader(); w.writerows(rows)
    print(f"Endpoint accuracies without pairs that involve an identity of the search pairs ({len(rows)} architectures)")
    for n in ids:
        full, no = np.array(d[n]).T
        print(f"  {n:6s} kept {keep[n].sum()} of 6000 pairs ({keep[n][iss[n]].sum()} positive{'; folds 5-10' if n != 'xqlfw' else ''}); accuracy change "
              f"mean {np.mean(no - full):+.2f} points (range {np.min(no - full):+.2f} to {np.max(no - full):+.2f}); "
              f"tau-b(all pairs, kept pairs) {taub(full, no):.3f}")
    print(f"[saved] {out}")


def compare(a):
    A = {r["arch_id"]: r for r in csv.DictReader(open(a.a, encoding="utf-8"))}
    B = {r["arch_id"]: r for r in csv.DictReader(open(a.b, encoding="utf-8"))}
    ids = [i for i in A if i in B]
    print(f"{os.path.basename(a.b)} minus {os.path.basename(a.a)} over {len(ids)} architectures")
    for e in EPS:
        x = np.array([float(A[i][e]) for i in ids]); y = np.array([float(B[i][e]) for i in ids])
        lab = "" if len(ids) < 3 else f"; tau-b {taub(x, y):.3f}"
        print(f"  {e:12s} change mean {np.mean(y - x):+.2f}, largest |change| {np.max(np.abs(y - x)):.2f} points{lab}")
    if len(ids) <= 6:
        for i in ids:
            nm = A[i].get("name") or i[:12]
            print(f"  {nm:14s} " + " ".join(f"{e} {float(A[i][e]):.2f}->{float(B[i][e]):.2f}" for e in ("lfw_full", "cfp_fp", "agedb_30")))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    o = sp.add_parser("overlap")
    for k in ("--scores", "--bin-dir", "--lfw-pairs", "--xqlfw-pairs", "--calfw-zip", "--cplfw-zip"): o.add_argument(k, required=True)
    c = sp.add_parser("compare"); c.add_argument("--a", required=True); c.add_argument("--b", required=True)
    a = ap.parse_args()
    overlap(a) if a.cmd == "overlap" else compare(a)


if __name__ == "__main__":
    main()
