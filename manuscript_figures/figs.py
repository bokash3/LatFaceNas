"""Figures 2 and 3 and Supplementary Figure S3 of the LAT-FaceNAS article (Figure 1: fig1_design.py).
Usage: python3 figs.py <fig_data.json> <stage3 analysis folder> <outdir>
  fig_data.json: second-stage fronts (manuscript_figures/fig_data.json)
  analysis folder: results/stage3/analysis (per-seed D of all seven seeds, stage3/analyze_seeds.py)"""
import json, sys, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
from matplotlib.lines import Line2D

data_path, an_dir, out = sys.argv[1], sys.argv[2], sys.argv[3]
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

# ------------------------------------------------------------------ Supplementary Fig. S3: measured fronts, second-stage seeds
D = json.load(open(data_path))
TITLE = {"pc_cuda": "PC-CUDA", "pc_cpu": "PC-CPU", "phone_cpu": "Phone-CPU", "phone_gpu": "Phone-GPU"}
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
    ax.set_title(f"{TITLE[t]}  ·  second-stage seeds", loc="left", fontsize=8, fontweight="bold")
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
save(fig, "FigureS3_measured_fronts_stage2")


# ------------------------------------------------------------------ Figure 2: per-seed hypervolume difference, seven seeds
EP = [("lfw_heldout", "Held-out\nLFW"), ("cfp_fp", "CFP-FP"), ("agedb_30", "AgeDB-30"), ("xqlfw", "XQLFW"),
      ("calfw", "CALFW"), ("cplfw", "CPLFW")]
NAME = {"pc_cuda": "PC-CUDA", "pc_cpu": "PC-CPU", "phone_cpu": "Phone-CPU", "phone_gpu": "Phone-GPU"}
SEED2 = {1337, 2027, 3141}

def fig2_seed_level():
    fig, axes = plt.subplots(2, 2, figsize=(183 * MM, 118 * MM), sharey=True)
    rng = __import__("numpy").random.default_rng(7)
    for ax, t in zip(axes.flat, ["pc_cuda", "pc_cpu", "phone_cpu", "phone_gpu"]):
        A = json.load(open(os.path.join(an_dir, f"{t}.json")))
        seeds, P = A["seeds"], A["primary"]
        ax.axhline(0, color=INK2, lw=0.7, zorder=1)
        for i, (e, lab) in enumerate(EP):
            r = P["rows"][e]
            col = BLUE if r["sign"] == "+" else ORANGE if r["sign"] == "-" else INK2
            jit = rng.uniform(-0.17, 0.17, len(seeds))
            for s, v, dx in zip(seeds, r["values"], jit):
                old = s in SEED2
                ax.plot(i + dx, v, marker="o", ms=3.6, ls="none", zorder=3,
                        mfc="white" if old else GRAY, mec=INK2 if old else "#7d7c78", mew=0.7)
            lo, hi = r["ci"]
            ax.plot([i + 0.30, i + 0.30], [lo, hi], color=col, lw=1.6, solid_capstyle="butt", zorder=4)
            ax.plot(i + 0.30, r["mean"], marker="D", ms=4.2, mfc=col, mec="white", mew=0.6, ls="none", zorder=5)
        verdict = {"predictor better": f"predictor better on {P['npos']} of 6",
                   "MACs better": f"MACs better on {P['nneg']} of 6"}.get(P["verdict"], "no difference")
        ax.set_title(f"{NAME[t]}  ·  {verdict}", loc="left", fontsize=8, fontweight="bold")
        ax.set_xticks(range(6)); ax.set_xticklabels([l for _, l in EP], fontsize=7)
        ax.set_xlim(-0.5, 5.65)
        ax.grid(True, axis="y", color="#e6e5e1", lw=0.5, zorder=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Hypervolume difference,\npredictor − MACs (% of MACs)")
    axes[0, 0].set_ylim(-50, 100)
    axes[0, 0].set_yticks([-40, -20, 0, 20, 40, 60, 80, 100])
    for ax in axes[:, 1]:
        ax.tick_params(labelleft=False)
    handles = [Line2D([], [], marker="o", ms=3.6, mfc="white", mec=INK2, mew=0.7, ls="none", label="seed 1337, 2027 or 3141 (second stage)"),
               Line2D([], [], marker="o", ms=3.6, mfc=GRAY, mec="#7d7c78", mew=0.7, ls="none", label="seed 4099, 5101, 6151 or 7177 (third stage)"),
               Line2D([], [], marker="D", ms=4.2, mfc=INK2, mec="white", ls="none", label="mean over the seven seeds"),
               Line2D([], [], color=INK2, lw=1.6, label="95% t-interval, includes zero"),
               Line2D([], [], color=BLUE, lw=1.6, label="95% t-interval above zero"),
               Line2D([], [], color=ORANGE, lw=1.6, label="95% t-interval below zero")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.06), fontsize=7)
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=0.6)
    return fig

save(fig2_seed_level(), "Figure2_seed_level")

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

print("done")
