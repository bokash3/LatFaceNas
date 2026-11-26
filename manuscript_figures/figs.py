"""Figures 1-3 for the Scientific Reports draft (LAT-FaceNAS). Usage: python3 figs.py <fig_data.json> <outdir>"""
import json, sys, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D

data_path, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 7.5, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "axes.edgecolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e",
                     "axes.labelcolor": "#0b0b0b", "text.color": "#0b0b0b", "savefig.dpi": 600, "pdf.fonttype": 42})
BLUE, ORANGE, AQUA, GRAY, INK2 = "#2a78d6", "#eb6834", "#1baf7a", "#b9b8b3", "#52514e"
MM = 1 / 25.4

def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight", facecolor="white")
    plt.close(fig)

# ------------------------------------------------------------------ Figure 2: measured fronts
D = json.load(open(data_path))
TITLE = {"pc_cuda": ("PC-CUDA", "predictor better"), "pc_cpu": ("PC-CPU", "MACs better"),
         "phone_cpu": ("Phone-CPU", "no difference"), "phone_gpu": ("Phone-GPU", "MACs better")}
SEEDS = [("s1337", "-"), ("s2027", "--"), ("s3141", ":")]

def front(points):
    pts = sorted(points)                          # (lat, acc), lower lat better, higher acc better
    nd, best = [], -1e9
    for l, a in pts:
        if a > best:
            nd.append((l, a)); best = a
    return nd

fig, axes = plt.subplots(2, 2, figsize=(183 * MM, 130 * MM))
for ax, t in zip(axes.flat, ["pc_cuda", "pc_cpu", "phone_cpu", "phone_gpu"]):
    A, runs = D[t]["archs"], D[t]["runs"]
    ax.scatter([v["lat"] for v in A.values()], [v["m6"] for v in A.values()], s=6, color=GRAY, lw=0, zorder=1)
    for kind, col, mk in (("macs", ORANGE, "s"), ("model", BLUE, "o")):
        for seed, ls in SEEDS:
            key = f"macs_{seed}" if kind == "macs" else f"model_{t}_{seed}"
            nd = front([(A[a]["lat"], A[a]["m6"]) for a in runs[key]])
            xs, ys = zip(*nd)
            ax.step(xs, ys, where="post", color=col, ls=ls, lw=1.2, zorder=3)
            ax.plot(xs, ys, ls="none", marker=mk, ms=3.2, mfc=col, mec="white", mew=0.5, zorder=4)
    name, verdict = TITLE[t]
    ax.set_title(f"{name}  ·  {verdict}", loc="left", fontsize=8, fontweight="bold")
    if t == "pc_cpu":
        ax.set_xscale("log")
        ax.set_xticks([8, 10, 20, 40, 80]); ax.set_xticklabels(["8", "10", "20", "40", "80"]); ax.xaxis.set_minor_formatter(NullFormatter())
        ax.axvline(33, color=INK2, lw=0.6, ls=(0, (2, 2)), zorder=0)
        ax.text(33, ax.get_ylim()[0] if False else 85.9, " 33 ms", fontsize=6.5, color=INK2, va="bottom")
    ax.set_xlabel("Measured latency (ms)")
    ax.set_ylabel("Mean accuracy, six endpoints (%)")
    ax.grid(True, color="#e6e5e1", lw=0.5, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
handles = [Line2D([], [], color=BLUE, marker="o", ms=3.5, mec="white", lw=1.2, label="Predictor-guided"),
           Line2D([], [], color=ORANGE, marker="s", ms=3.5, mec="white", lw=1.2, label="MACs-guided"),
           Line2D([], [], color=INK2, ls="-", lw=1.0, label="seed 1337"),
           Line2D([], [], color=INK2, ls="--", lw=1.0, label="seed 2027"),
           Line2D([], [], color=INK2, ls=":", lw=1.2, label="seed 3141"),
           Line2D([], [], color=GRAY, marker="o", ls="none", ms=3, label="all finalists of the target")]
fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.035), fontsize=7)
fig.tight_layout(rect=(0, 0.03, 1, 1))
save(fig, "Figure2_measured_fronts")

# ------------------------------------------------------------------ Figure 3: stand-alone vs inherited
SA = {  # latency (ms, own target), inherited mean6, stand-alone mean6
    "pc_cuda": [("fastest", 2.298, 86.78, 90.14), ("median", 2.411, 86.71, 90.22), ("most accurate", 5.399, 89.02, 91.86)],
    "phone_cpu": [("fastest", 3.944, 86.11, 87.14), ("median", 5.41, 86.84, 89.87), ("most accurate", 13.64, 88.61, 91.56)]}
MFN = {"pc_cuda": 4.708, "phone_cpu": 9.218}
fig, axes = plt.subplots(1, 2, figsize=(183 * MM, 72 * MM))
for ax, t, title in zip(axes, ["pc_cuda", "phone_cpu"], ["PC-CUDA", "Phone-CPU"]):
    rows = SA[t] + [("MobileFaceNet", MFN[t], 87.18, 90.74)]
    for i, (lab, lat, inh, sa) in enumerate(rows):
        col = AQUA if lab == "MobileFaceNet" else BLUE
        ax.annotate("", xy=(lat, sa - 0.12), xytext=(lat, inh + 0.12),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=0.9, mutation_scale=7, alpha=0.8))
        ax.plot(lat, inh, marker="o", ms=5, mfc="white", mec=col, mew=1.1, ls="none", zorder=3)
        ax.plot(lat, sa, marker="o", ms=5, mfc=col, mec="white", mew=0.6, ls="none", zorder=4)
        dx, dy, ha, va = 1.06, 0.0, "left", "center"
        if t == "pc_cuda" and lab == "fastest":      # two near-identical five-block members: labels above, split left/right
            dx, dy, ha, va = 0.985, 0.32, "right", "bottom"
        if t == "pc_cuda" and lab == "median":
            dx, dy, ha, va = 1.015, 0.32, "left", "bottom"
        ax.text(lat * dx, sa + dy, lab, fontsize=7, va=va, ha=ha, color="#0b0b0b")
    ax.set_xscale("log")
    if t == "pc_cuda":
        ax.set_xticks([2, 3, 4, 5, 6, 8]); ax.set_xticklabels(["2", "3", "4", "5", "6", "8"]); ax.set_xlim(1.75, 9.0)
    else:
        ax.set_xticks([3, 5, 10, 15, 25]); ax.set_xticklabels(["3", "5", "10", "15", "25"]); ax.set_xlim(3.0, 30)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(85.5, 92.6)
    ax.set_title(title, loc="left", fontsize=8, fontweight="bold")
    ax.set_xlabel("Measured latency (ms, log scale)")
    ax.set_ylabel("Mean accuracy, six endpoints (%)")
    ax.grid(True, color="#e6e5e1", lw=0.5, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
handles = [Line2D([], [], marker="o", ms=5, mfc="white", mec=INK2, ls="none", label="inherited supernet weights"),
           Line2D([], [], marker="o", ms=5, mfc=INK2, mec="white", ls="none", label="stand-alone retraining"),
           Line2D([], [], marker="o", ms=5, mfc=BLUE, mec="white", ls="none", label="front member (predictor-guided, seed 1337)"),
           Line2D([], [], marker="o", ms=5, mfc=AQUA, mec="white", ls="none", label="MobileFaceNet")]
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.06), fontsize=7)
fig.tight_layout(rect=(0, 0.04, 1, 1))
save(fig, "Figure3_standalone")

# ------------------------------------------------------------------ Figure 1: study design
fig, ax = plt.subplots(figsize=(183 * MM, 82 * MM))
ax.set_xlim(0, 184); ax.set_ylim(0, 82); ax.axis("off")
W, H = 42, 30
X = [1.5, 47.8, 94.1, 140.4]
def box(x, y, title, body, fc="#eef4fc", ec=BLUE):
    ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0.4,rounding_size=2", fc=fc, ec=ec, lw=0.8))
    ax.text(x + 1.6, y + H - 2.0, title, fontsize=7, fontweight="bold", va="top")
    ax.text(x + 1.6, y + H - 7.6, body, fontsize=5.8, va="top", linespacing=1.4, color="#2b2b2a")
def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8, color=INK2, lw=0.8, shrinkA=0, shrinkB=0))
Y1, Y2 = 48, 6
box(X[0], Y1, "1  Profiling pool", "42 architectures (78–749 M\nMACs, 5–17 blocks), timed on\nfour hardware–runtime targets\nin randomized rounds")
box(X[1], Y1, "2  Latency predictors", "ridge, random forest, NNLS\nfitted per target; chosen by\nleave-one-out τ (nested LOO)")
box(X[2], Y1, "3  Matched searches", "MACs- vs predictor-guided\nseeds 1337, 2027, 3141\n(same seed, same start)\n15 runs × 1,050 architectures")
box(X[3], Y1, "Weight-sharing supernet", "MobileFaceNet-style space\ntrained on MS1MV2\n(sandwich rule); BatchNorm\nrecalibrated per subnet", fc="#f3f3f1", ec=INK2)
box(X[0], Y2, "4  Measured validation", "all finalists of a target in\none session (57–65 archs);\nburn-in + 15 rounds, anchor,\nthermal / readiness gates")
box(X[1], Y2, "5  Six accuracy endpoints", "LFW folds 5–10, CFP-FP,\nAgeDB-30, XQLFW, CALFW,\nCPLFW; the search used only\nLFW pairs 1–2,000")
box(X[2], Y2, "6  Comparison", "hypervolume per seed and\nendpoint, pre-specified rule;\nre-ranking regret;\nexploratory decomposition")
box(X[3], Y2, "7  Stand-alone check", "3 front members per target\n(PC-CUDA, Phone-CPU),\nretrained with the 24-epoch\nrecipe of the MobileFaceNet\nteacher", fc="#eaf7f1", ec=AQUA)
ym1, ym2 = Y1 + H / 2, Y2 + H / 2
for a, b in ((0, 1), (1, 2)):
    arrow(X[a] + W + 0.9, ym1, X[b] - 0.9, ym1)
arrow(X[3] - 0.9, ym1, X[2] + W + 0.9, ym1)          # supernet -> searches
for a, b in ((0, 1), (1, 2), (2, 3)):
    arrow(X[a] + W + 0.9, ym2, X[b] - 0.9, ym2)
xc3, xc0 = X[2] + W / 2, X[0] + W / 2               # elbow: searches -> validation
ax.plot([xc3, xc3, xc0], [Y1 - 0.9, 42, 42], color=INK2, lw=0.8, solid_capstyle="butt")
arrow(xc0, 42, xc0, Y2 + H + 0.9)
arrow(X[3] + W / 2, Y1 - 0.9, X[3] + W / 2, Y2 + H + 0.9)   # supernet -> stand-alone selection
save(fig, "Figure1_design")
print("done")
