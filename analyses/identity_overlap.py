"""
Exploratory (not specified in the analysis plan): identities shared between the search pairs (LFW pairs 1-2,000,
the first 2,000 pairs of lfw.bin in the order of the official pairs.txt) and the LFW-derived endpoints.
Reads only the official pair lists (names), never images.
usage: python identity_overlap.py --lfw-pairs <pairs.txt> --xqlfw-pairs <xqlfw_pairs.txt> --calfw-zip <calfw.zip> --cplfw-zip <cplfw.zip>
"""
import argparse, re, zipfile

def lfw_style(path):
    L = [l.split() for l in open(path, encoding="utf-8").read().splitlines()[1:] if l.strip()]
    assert len(L) == 6000
    return [({p[0]} if len(p) == 3 else {p[0], p[2]}) for p in L]

def zip_style(path, name):
    z = zipfile.ZipFile(path)
    lines = [l.strip() for l in z.read(f"{name}/pairs_{name.upper()}.txt").decode().splitlines() if l.strip()]
    assert len(lines) == 12000
    ident = lambda f: re.sub(r"_\d+\.jpg$", "", f.split()[0])
    return [{ident(lines[2 * i]), ident(lines[2 * i + 1])} for i in range(6000)]

ap = argparse.ArgumentParser()
for a in ("--lfw-pairs", "--xqlfw-pairs", "--calfw-zip", "--cplfw-zip"): ap.add_argument(a, required=True)
a = ap.parse_args()
lfw = lfw_style(a.lfw_pairs)
search = set().union(*lfw[:2000])
folds = [set().union(*lfw[600 * k:600 * k + 600]) for k in range(10)]
print(f"Search pairs (LFW 1-2,000): {len(search)} identities. Identities shared by any two LFW folds: "
      f"{max(len(folds[i] & folds[j]) for i in range(10) for j in range(i + 1, 10))}")
sets = {"lfw_heldout (pairs 2,401-6,000)": lfw[2400:], "xqlfw": lfw_style(a.xqlfw_pairs),
        "calfw": zip_style(a.calfw_zip, "calfw"), "cplfw": zip_style(a.cplfw_zip, "cplfw")}
print(f"{'endpoint':32s} {'identities':>10s} {'shared':>7s} {'pairs with a search identity':>30s}")
for k, P in sets.items():
    ids = set().union(*P); n = sum(1 for p in P if p & search)
    print(f"{k:32s} {len(ids):10d} {len(ids & search):7d} {n:22d} / {len(P)} ({100 * n / len(P):.1f}%)")
def lfw_images(path):
    L = [l.split() for l in open(path, encoding="utf-8").read().splitlines()[1:] if l.strip()]
    return [({(p[0], int(p[1])), (p[0], int(p[2]))} if len(p) == 3 else {(p[0], int(p[1])), (p[2], int(p[3]))}) for p in L]
simg = set().union(*lfw_images(a.lfw_pairs)[:2000]); xq = lfw_images(a.xqlfw_pairs)
n = sum(1 for p in xq if p & simg)
print(f"XQLFW images are degraded LFW images: {len(set().union(*xq) & simg)} of its images (same LFW file) appear in the "
      f"search pairs; {n} / 6000 XQLFW pairs ({100 * n / 6000:.1f}%) contain such an image.")
print("CFP-FP and AgeDB-30 come from other image collections and were not checked.")
