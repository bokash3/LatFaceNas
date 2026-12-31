"""Figure 1 (study design) of the LAT-FaceNAS article, drawn in mm on a 180 mm wide canvas.
usage: python fig1_design.py OUT_DIR     -> Figure1_design.png (600 dpi), .pdf, .svg
All counts are the ones stated in Section 3 of the article; curves and points in the small plots are schematic."""
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrowPatch, Polygon, Arc

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "pdf.fonttype": 42, "svg.fonttype": "none"})
MM = 1 / 25.4
W, H = 180, 144.4
BLUE, ORANGE = "#2a78d6", "#eb6834"            # predictor-guided / MACs-guided, as in the other figures
BLUE_L, ORANGE_L = "#e6f0fb", "#fdece5"
INK, INK2, MUTE = "#0b0b0b", "#4a4f57", "#8a9099"
PANEL, EDGE, FILL = "#f7f8fa", "#c6ccd4", "#5b6675"
T, B, S = 8.0, 7.0, 7.0                        # title, body, small print (pt)

fig = plt.figure(figsize=(W * MM, H * MM))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
TEXTS = []
def text(x, y, s, size=B, color=INK2, weight="normal", ha="left", va="baseline", box=None, **k):
    t = ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, **k)
    TEXTS.append((t, box)); return t
def lines(x, y, rows, dy=3.15, **k):
    for i, r in enumerate(rows): text(x, y + i * dy, r, **k)
def rbox(x, y, w, h, r=1.4, fc=PANEL, ec=EDGE, lw=0.7, ls="-", z=1):
    ax.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r},rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))
def panel(x, y, w, h, letter, title, **k):
    rbox(x, y, w, h, **k)
    text(x + 2.4, y + 5.0, f"({letter})", T, INK, "bold", box=(x, y, w, h))
    text(x + (7.0 if letter == "f" else 7.6), y + 5.0, title, T, INK, "bold", box=(x, y, w, h))
    return (x, y, w, h)
def arrow(x1, y1, x2, y2, color=INK2, lw=1.0, ls="-", ms=8, z=4):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, ls=ls,
                                 shrinkA=0, shrinkB=0, zorder=z, joinstyle="miter"))
def line(xs, ys, color=INK2, lw=1.0, ls="-", z=3, **k):
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="round", solid_joinstyle="round", **k)
def axes_l(x, y, w, h, xl, yl, lw=0.8):
    """small L-shaped axes; (x, y) is the lower left corner"""
    line([x, x, x + w], [y - h, y, y], INK2, lw)
    if xl: text(x + w / 2, y + 2.9, xl, S, INK2, ha="center")
    if yl: text(x - 1.0, y - h / 2, yl, S, INK2, ha="right", va="center", rotation=90)

# ---------------------------------------------------------------- icons
def laptop(x, y, s=1.0, c=INK2):
    ax.add_patch(FancyBboxPatch((x + 1.6 * s, y), 8.8 * s, 5.8 * s, boxstyle=f"round,pad=0,rounding_size={0.6*s}", fc="white", ec=c, lw=0.9, zorder=3))
    ax.add_patch(Rectangle((x + 2.5 * s, y + 0.9 * s), 7.0 * s, 4.0 * s, fc="#dfe4ea", ec="none", zorder=4))
    ax.add_patch(Polygon([(x + 1.2 * s, y + 6.2 * s), (x + 10.8 * s, y + 6.2 * s), (x + 12 * s, y + 7.6 * s), (x, y + 7.6 * s)], closed=True, fc="white", ec=c, lw=0.9, zorder=3, joinstyle="round"))
def phone(x, y, s=1.0, c=INK2):
    ax.add_patch(FancyBboxPatch((x, y), 4.6 * s, 8.4 * s, boxstyle=f"round,pad=0,rounding_size={0.8*s}", fc="white", ec=c, lw=0.9, zorder=3))
    ax.add_patch(Rectangle((x + 0.7 * s, y + 1.1 * s), 3.2 * s, 5.6 * s, fc="#dfe4ea", ec="none", zorder=4))
    ax.add_patch(Circle((x + 2.3 * s, y + 7.55 * s), 0.35 * s, fc=c, ec="none", zorder=4))
def stopwatch(x, y, r, c=INK2):
    line([x, x], [y - r - 1.5, y - r], c, 1.4); line([x - 1.0, x + 1.0], [y - r - 1.6, y - r - 1.6], c, 1.4)
    line([x + r * 0.78, x + r * 0.98], [y - r * 0.78, y - r * 0.98], c, 1.2)
    ax.add_patch(Circle((x, y), r, fc="white", ec=c, lw=1.1, zorder=3))
    import math
    for k in range(12):
        a = math.radians(30 * k); ax.plot([x + r * .80 * math.sin(a), x + r * .90 * math.sin(a)], [y - r * .80 * math.cos(a), y - r * .90 * math.cos(a)], color=c, lw=0.6, zorder=4)
    line([x, x + r * 0.42], [y, y - r * 0.45], c, 1.2, z=5); ax.add_patch(Circle((x, y), 0.45, fc=c, ec="none", zorder=6))
def chip(x, y, s, c=INK2):
    for k in range(4):
        p = y + s * (0.2 + 0.2 * k); q = x + s * (0.2 + 0.2 * k)
        line([x - 0.9, x + s + 0.9], [p, p], c, 0.7, z=2); line([q, q], [y - 0.9, y + s + 0.9], c, 0.7, z=2)
    ax.add_patch(FancyBboxPatch((x, y), s, s, boxstyle="round,pad=0,rounding_size=0.6", fc="white", ec=c, lw=0.9, zorder=3))
    ax.add_patch(Rectangle((x + s * .26, y + s * .26), s * .48, s * .48, fc="#dfe4ea", ec=c, lw=0.5, zorder=4))
def pill(x, y, w, h, s, fc="white", ec=EDGE, color=INK, size=B, weight="normal"):
    rbox(x, y, w, h, r=0.9, fc=fc, ec=ec, lw=0.7, z=3)
    text(x + w / 2, y + h / 2 + 0.05, s, size, color, weight, ha="center", va="center_baseline", box=(x, y, w, h), zorder=5)

# ================================================================ row 1: what the searches need
y1, h1 = 0.6, 37.6
P = panel(0.6, y1, 63.4, h1, "a", "Profiling pool, four targets")
def strip(x, y, n, k, w=1.35, gap=0.45):
    hh = {3: 1.7, 5: 2.6, 7: 3.6}[k]
    for i in range(n): ax.add_patch(Rectangle((x + i * (w + gap), y - hh / 2), w, hh, fc=FILL, ec="none", zorder=3))
text(3.0, y1 + 10.4, "42 architectures, from smallest to largest", B, INK, box=P)
strip(3.2, y1 + 13.9, 5, 3); text(35.2, y1 + 14.8, "5 blocks, 78 M MACs", box=P)
for k in range(3): ax.add_patch(Circle((3.9, y1 + 15.9 + k * 0.75), 0.2, fc=MUTE, ec="none", zorder=3))
strip(3.2, y1 + 20.2, 17, 7); text(35.2, y1 + 21.1, "17 blocks, 749 M MACs", box=P)
line([3.0, 61.6], [y1 + 24.0] * 2, EDGE, 0.7)
laptop(3.0, y1 + 26.6, 0.95); lines(16.6, y1 + 28.0, ["PC-CPU", "PC-CUDA"], color=INK, weight="bold", box=P); text(16.6, y1 + 34.3, "PyTorch eager", box=P)
phone(37.2, y1 + 25.9, 1.0); lines(43.6, y1 + 28.0, ["Phone-CPU", "Phone-GPU"], color=INK, weight="bold", box=P); text(43.6, y1 + 34.3, "LiteRT", box=P)

P = panel(70.6, y1, 50.4, h1, "b", "Latency predictors")
ax_x, ax_y = 78.0, y1 + 29.6
axes_l(ax_x, ax_y, 17.2, 19.6, "Predicted latency", "Measured latency")
line([ax_x + 0.9, ax_x + 16.4], [ax_y - 1.2, ax_y - 18.4], MUTE, 0.9, (0, (3, 2)))
for u, v in [(.09, .12), (.17, .14), (.24, .30), (.31, .27), (.38, .43), (.46, .41), (.52, .58), (.60, .56), (.68, .74), (.77, .72), (.86, .90)]:
    ax.add_patch(Circle((ax_x + 17 * u, ax_y - 19.4 * v), 0.62, fc=BLUE, ec="white", lw=0.4, zorder=5))
lines(98.4, y1 + 11.6, ["Ridge,", "random forest", "or NNLS"], color=INK, box=P)
lines(98.4, y1 + 23.0, ["One per target,", "chosen by", "leave-one-out τ"], box=P)

P = panel(127.6, y1, 51.8, h1, "c", "Weight-sharing supernet")
sx, sy, bw, bh, px = 131.6, y1 + 26.8, 4.9, 2.15, 9.35
for i, (mx, dp) in enumerate(zip((5, 2, 6, 2, 2), (2, 1, 3, 1, 1))):
    x0 = sx + i * px
    for j in range(mx):
        on = j < dp
        ax.add_patch(Rectangle((x0, sy - (j + 1) * (bh + 0.55)), bw, bh, fc=FILL if on else "white", ec=FILL if on else "#aeb6c0", lw=0.6, zorder=3))
    if i < 4: arrow(x0 + bw + 0.5, sy - bh / 2 - .55, x0 + px - 0.5, sy - bh / 2 - .55, INK2, 0.7, ms=5)
text(163.0, y1 + 12.4, "one subnet", S, INK, box=P); ax.add_patch(Rectangle((159.7, y1 + 10.65), 2.4, 1.9, fc=FILL, ec="none", zorder=3))
text(130.0, y1 + 31.2, "Network stages of up to 5, 2, 6, 2, 2 blocks;", box=P)
text(130.0, y1 + 34.4, "weights trained once on MS1MV2", box=P)
arrow(64.4, y1 + h1 / 2, 70.2, y1 + h1 / 2)

# ================================================================ row 2: matched searches
y2, h2 = 45.6, 45.6
arrow(95.8, y1 + h1 + 0.4, 95.8, y2 - 0.4); text(97.2, y1 + h1 + 4.7, "predicted latency")
arrow(153.5, y1 + h1 + 0.4, 153.5, y2 - 0.4); text(154.9, y1 + h1 + 4.7, "accuracy estimate")
P = panel(0.6, y2, 178.8, h2, "d", "Matched searches: same seed, same start, only the cost objective differs", fc="white", ec=INK2, lw=0.9)
gx, gy = 4.4, y2 + 14.6
for r in range(10):
    for c in range(5): ax.add_patch(Circle((gx + c * 2.1, gy + r * 1.62), 0.55, fc=FILL, ec="none", zorder=3))
lines(3.0, y2 + 34.6, ["50 random", "subnets"], color=INK, box=P)
yo, yb, lh = y2 + 9.4, y2 + 24.6, 11.6
xf = 19.6
line([15.0, xf], [y2 + 21.9] * 2, INK2, 1.0)
for yy, col in ((yo + lh / 2, ORANGE), (yb + lh / 2, BLUE)):
    line([xf, xf], [y2 + 21.9, yy], col, 1.2); arrow(xf, yy, 24.6, yy, col, 1.2)
for yy, col, lt, a, b in ((yo, ORANGE, ORANGE_L, "MACs-guided", "minimize MACs"), (yb, BLUE, BLUE_L, "Predictor-guided", "minimize predicted latency")):
    rbox(25.0, yy, 36.6, lh, r=1.2, fc=lt, ec=col, lw=0.9, z=2)
    text(27.2, yy + 4.7, a, T, col if col == BLUE else "#c04a1c", "bold", box=(25, yy, 36.6, lh)); text(27.2, yy + 8.9, b, B, INK, box=(25, yy, 36.6, lh))
    arrow(62.0, yy + lh / 2, 67.2, yy + lh / 2, col, 1.2)
F = [(.06, .10), (.13, .42), (.25, .63), (.42, .78), (.64, .88), (.92, .94)]
for yy, col, mk, xl in ((yo, ORANGE, "s", "MACs"), (yb, BLUE, "o", "Predicted latency")):
    x0, y0, w, h = 73.0, yy + lh - 0.6, 19.6, 11.0
    axes_l(x0, y0, w, h, xl, "Accuracy")
    ax.plot([x0 + w * u for u, v in F], [y0 - h * v for u, v in F], color=col, lw=1.0, marker=mk, ms=2.9, mec="white", mew=0.4, zorder=5)
text(3.0, y2 + 43.0, "Both maximize LFW accuracy on pairs 1–2,000; 20 generations of 50", B, INK2, box=P)
# run grid: one cell = one search
cx, cy, cw, ch = 126.4, y2 + 14.4, 7.15, 4.2
stage = {1337: 1, 2027: 2, 3141: 2, 4099: 3, 5101: 3, 6151: 3, 7177: 3}
line([98.0, 98.0], [y2 + 9.2, y2 + h2 - 2.6], EDGE, 0.7)
text(124.8, cy - 1.5, "Seed", B, INK2, ha="right", box=P)
tint = {ORANGE: {2: "#f3a585", 3: "#fbd8ca"}, BLUE: {1: "#1f5fae", 2: "#86b4e9", 3: "#d2e3f8"}}
rows = [("MACs, all targets", ORANGE), ("PC-CUDA", BLUE), ("PC-CPU", BLUE), ("Phone-CPU", BLUE), ("Phone-GPU", BLUE)]
for i, s in enumerate(stage): text(cx + i * cw + cw / 2, cy - 1.5, str(s), B, INK, ha="center", box=P)
for r, (lab, col) in enumerate(rows):
    yy = cy + r * (ch + 0.35) + (1.0 if r else 0)
    text(124.8, yy + ch / 2, lab, B, INK, ha="right", va="center_baseline", box=P)
    for i, s in enumerate(stage):
        g = 2 if (r == 0 and s == 1337) else stage[s]
        ax.add_patch(Rectangle((cx + i * cw + 0.2, yy), cw - 0.4, ch, fc=tint[col][g], ec="none", zorder=3))
        text(cx + i * cw + cw / 2, yy + ch / 2, str(g), B, "white" if g == 1 else INK, ha="center", va="center_baseline", zorder=5)
yg = cy + ch + .35 + 1.0; yh = yg + 4 * ch + 3 * .35
line([107.4, 106.4, 106.4, 107.4], [yg, yg, yh, yh], BLUE, 0.9)
text(104.6, (yg + yh) / 2, "Predictor", B, BLUE, "bold", ha="center", va="center", rotation=90, box=P)
text(101.4, y2 + 43.0, "35 searches × 1,050 architectures; number = study stage", B, INK2, box=P)

# ================================================================ row 3: how the results are judged
y3, h3 = 98.8, 31.6
xe, we, xq, wq, xg, wg, xh, wh = 0.6, 42.6, 48.6, 40.0, 93.8, 43.4, 142.2, 37.2
for xm in (xe + we / 2, xq + wq / 2): arrow(xm, y2 + h2 + 0.5, xm, y3 - 0.4)
text(xe + we / 2 + 1.6, y2 + h2 + 5.0, "all finalists"); text(xq + wq / 2 + 1.6, y2 + h2 + 5.0, "all finalists")
arrow(xh + wh / 2, y2 + h2 + 0.5, xh + wh / 2, y3 - 0.4); text(xh + wh / 2 - 1.6, y2 + h2 + 5.0, "three front members per target", ha="right")
P = panel(xe, y3, we, h3, "e", "Measured latency")
stopwatch(xe + 7.6, y3 + 16.4, 4.9)
lines(xe + 15.4, y3 + 11.4, ["15 rounds after a", "burn-in round;", "anchor timings,", "thermal or", "readiness gates"], box=P)
text(xe + 2.6, y3 + 28.8, "One session per stage", B, INK, box=P)
text((xe + we + xq) / 2, y3 + h3 / 2, "+", 13, INK2, "bold", ha="center", va="center_baseline")
P = panel(xq, y3, wq, h3, "f", "Six endpoints")
for k, s in enumerate(["LFW 5–10", "CFP-FP", "AgeDB-30", "XQLFW", "CALFW", "CPLFW"]):
    pill(xq + 2.6 + (k % 2) * 17.7, y3 + 8.2 + (k // 2) * 5.7, 17.1, 4.7, s)
text(xq + 2.6, y3 + 28.8, "Never used by the search", B, INK, box=P)
arrow(xq + wq + 0.4, y3 + h3 / 2, xg - 0.4, y3 + h3 / 2)
P = panel(xg, y3, wg, h3, "g", "Comparison")
x0, y0, w, h = xg + 6.6, y3 + 24.6, 17.6, 15.6
axes_l(x0, y0, w, h, "Measured latency", "Accuracy")
def step(pts, col, mk):
    X, Y = [], []
    for i, (u, v) in enumerate(pts):
        if i: X.append(x0 + w * u); Y.append(Y[-1])
        X.append(x0 + w * u); Y.append(y0 - h * v)
    X.append(x0 + w * 0.98); Y.append(Y[-1]); return X, Y
po = [(.09, .24), (.25, .56), (.55, .70), (.82, .80)]; pb = [(.17, .34), (.33, .47), (.43, .80), (.68, .93)]   # schematic and crossing: no result implied
Xb, Yb = step(pb, BLUE, "o"); Xo, Yo = step(po, ORANGE, "s")
ax.add_patch(Polygon(list(zip(Xb, Yb)) + [(Xb[-1], y0), (Xb[0], y0)], closed=True, fc=BLUE, alpha=0.16, ec="none", zorder=2))
ax.add_patch(Polygon(list(zip(Xo, Yo)) + [(Xo[-1], y0), (Xo[0], y0)], closed=True, fc=ORANGE, alpha=0.18, ec="none", zorder=2.5))
line(Xb, Yb, BLUE, 1.1, z=5); line(Xo, Yo, ORANGE, 1.1, z=5)
ax.plot([x0 + w * u for u, v in pb], [y0 - h * v for u, v in pb], "o", color=BLUE, ms=2.9, mec="white", mew=0.4, zorder=6)
ax.plot([x0 + w * u for u, v in po], [y0 - h * v for u, v in po], "s", color=ORANGE, ms=2.7, mec="white", mew=0.4, zorder=6)
lines(xg + 26.0, y3 + 11.4, ["Difference in", "hypervolume", "per seed and", "endpoint"], box=P)
text(xg + 26.0, y3 + 25.6, "Rule over", B, INK, box=P); text(xg + 26.0, y3 + 28.8, "seven seeds", B, INK, box=P)
P = panel(xh, y3, wh, h3, "h", "Stand-alone check")
for k, (a, b) in enumerate(((.10, .42), (.24, .62), (.46, .92))):
    x = xh + 4.8 + k * 3.6; ya, yb_ = y3 + 25.4 - 16 * a, y3 + 25.4 - 16 * b
    arrow(x, ya - 0.9, x, yb_ + 0.8, BLUE, 0.9, ms=5)
    ax.add_patch(Circle((x, ya), 0.8, fc="white", ec=BLUE, lw=0.9, zorder=5)); ax.add_patch(Circle((x, yb_), 0.8, fc=BLUE, ec="none", zorder=5))
lines(xh + 16.2, y3 + 11.4, ["Retrained for", "24 epochs;", "PC-CUDA and", "Phone-CPU"], box=P)
text(xh + 2.6, y3 + 28.8, "Is the order preserved?", B, INK, box=P)

# ================================================================ exploratory strip
y4, h4 = 135.0, 8.8
arrow(xe + we / 2, y3 + h3 + 0.3, xe + we / 2, y4 - 0.3, MUTE, 0.9)
rbox(0.6, y4, 178.8, h4, fc="white", ec=MUTE, lw=0.8, ls=(0, (4, 2.5)))
P = (0.6, y4, 178.8, h4)
text(3.0, y4 + 5.4, "(i)", T, INK, "bold", box=P); chip(9.4, y4 + 2.3, 4.2)
text(16.6, y4 + 5.4, "Exploratory runtime check", T, INK, "bold", box=P)
text(56.0, y4 + 5.4, "PC-CUDA pool and finalists, two GPUs:", box=P)
x = 101.6
for s, w_ in (("PyTorch eager", 19.6), ("ONNX Runtime", 19.4), ("TensorRT", 14.0), ("CUDA Graph", 17.4)):
    pill(x, y4 + 2.1, w_, 4.6, s); x += w_ + 1.6

# ---------------------------------------------------------------- checks: text inside its panel, no text on text
fig.canvas.draw(); R = fig.canvas.get_renderer(); inv = ax.transData.inverted(); bad = 0; bbs = []
for t, box in TEXTS:
    b = t.get_window_extent(R); (xa, ya), (xb, yb2) = inv.transform((b.x0, b.y1)), inv.transform((b.x1, b.y0))
    bbs.append((t.get_text(), xa, ya, xb, yb2))
    if box and (xa < box[0] + .4 or xb > box[0] + box[2] - .4 or ya < box[1] or yb2 > box[1] + box[3]): print("OUT", repr(t.get_text()), round(xa, 1), round(xb, 1), box); bad += 1
    if xa < 0 or xb > W or ya < 0 or yb2 > H: print("CANVAS", t.get_text()); bad += 1
for i in range(len(bbs)):
    for j in range(i):
        a, b = bbs[i], bbs[j]
        if min(a[3], b[3]) - max(a[1], b[1]) > 0.15 and min(a[4], b[4]) - max(a[2], b[2]) > 0.75: print("OVERLAP", repr(a[0]), repr(b[0])); bad += 1
print("layout problems:", bad, "| smallest text", min(t.get_fontsize() for t, _ in TEXTS), "pt")
out = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(out, exist_ok=True)
fig.savefig(os.path.join(out, "Figure1_design.png"), dpi=600, facecolor="white")
for e in ("pdf", "svg"): fig.savefig(os.path.join(out, "Figure1_design." + e), facecolor="white")
