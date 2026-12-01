"""Supplementary figures S1-S3. Usage: python3 supp_figs.py <supp_data.json> <align_check_dir> <outdir>"""
import json, sys, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image

D = json.load(open(sys.argv[1])); AL = sys.argv[2]; out = sys.argv[3]; os.makedirs(out, exist_ok=True)
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 7.5, "axes.linewidth": 0.6, "axes.edgecolor": "#52514e",
                     "xtick.color": "#52514e", "ytick.color": "#52514e", "savefig.dpi": 600, "pdf.fonttype": 42})
MM = 1 / 25.4
BLUE, ORANGE, INK2 = "#2a78d6", "#eb6834", "#52514e"
def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight", facecolor="white")
    plt.close(fig)

# S1: Kendall tau-b matrix (search accuracy + endpoints)
lab = {"search": "Search estimate\n(LFW pairs 1–2,000)", "lfw_full": "LFW (all pairs)", "lfw_heldout": "LFW held-out", "cfp_fp": "CFP-FP",
       "agedb_30": "AgeDB-30", "xqlfw": "XQLFW", "calfw": "CALFW", "cplfw": "CPLFW"}
K = D["tau"]["keys"]; M = np.array(D["tau"]["M"])
fig, ax = plt.subplots(figsize=(120 * MM, 100 * MM))
im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1)          # sequential: one hue, light -> dark
ax.set_xticks(range(len(K))); ax.set_yticks(range(len(K)))
ax.set_xticklabels([lab[k] for k in K], rotation=45, ha="right"); ax.set_yticklabels([lab[k] for k in K])
for i in range(len(K)):
    for j in range(len(K)):
        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color="white" if M[i, j] > 0.6 else "#0b0b0b")
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label("Kendall τ-b", fontsize=7)
for s in ax.spines.values(): s.set_visible(False)
ax.set_title(f"Inherited-weight accuracy, n = {D['tau']['n']} architectures", loc="left", fontsize=8, fontweight="bold")
save(fig, "FigureS3_tau_matrix")

# S2: mean faces
fig, axes = plt.subplots(2, 3, figsize=(110 * MM, 78 * MM))
titles = ["LFW (lfw.bin)", "released aligned\nimages, resized", "re-aligned (ours)"]
for r, ds in enumerate(["calfw", "cplfw"]):
    for c, mode in enumerate(["lfw", "resize", "landmarks"]):
        ax = axes[r, c]; ax.imshow(Image.open(os.path.join(AL, f"{ds}_mean_{mode}.png")).convert("RGB")); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(False)
        if r == 0: ax.set_title(titles[c], fontsize=7)
    axes[r, 0].set_ylabel(ds.upper(), fontsize=8, fontweight="bold")
save(fig, "FigureS1_mean_faces")

# S3: training curves
names = [("pc_cuda_fastest", "PC-CUDA fastest"), ("pc_cuda_median_latency", "PC-CUDA median"), ("pc_cuda_most_accurate", "PC-CUDA most accurate"),
         ("phone_cpu_fastest", "Phone-CPU fastest"), ("phone_cpu_median_latency", "Phone-CPU median"), ("phone_cpu_most_accurate", "Phone-CPU most accurate")]
cols = ["#86b6ef", "#2a78d6", "#184f95"]          # sequential blue steps: fastest -> most accurate
fig, axes = plt.subplots(2, 2, figsize=(183 * MM, 110 * MM), sharex=True)
for row, tgt in enumerate(["PC-CUDA", "Phone-CPU"]):
    for (n, l), col in zip([x for x in names if x[1].startswith(tgt)], cols):
        c = D["curves"][n]
        s, v = zip(*c["loss"]); axes[row, 0].plot(np.array(s) / 11372, v, color=col, lw=1.0, label=l.replace(tgt + " ", ""))
        s, v = zip(*c["lfw"]); axes[row, 1].plot(np.array(s) / 11372, v, color=col, lw=1.0, marker="o", ms=1.6)
    axes[row, 0].set_ylabel(f"{tgt}\nArcFace loss (EMA)"); axes[row, 1].set_ylabel("LFW monitor accuracy (%)")
    axes[row, 1].set_ylim(97.0, 99.8); axes[row, 0].legend(frameon=False, fontsize=7, loc="upper right")
    for ax in axes[row]:
        for e in (10, 16, 22): ax.axvline(e, color="#c3c2b7", lw=0.6, ls=(0, (2, 2)))
        ax.grid(True, color="#ecebe7", lw=0.5)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
for ax in axes[1]: ax.set_xlabel("Epoch")
save(fig, "FigureS2_training_curves")
print("done")
