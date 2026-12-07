"""WCC 2026 games 1-10 pooled. (a) by move number: every move's SF19 loss + smoothed actual, v1, v2.
(b) the models' ranking: moves split into five equal groups by each model's prediction, mean actual loss per group."""
import json, sys
from pathlib import Path
import numpy as np, matplotlib, matplotlib.ticker
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "research/harness")); import harness
from sklearn.isotonic import IsotonicRegression
D = Path(__file__).parent
lab = [json.loads(l) for l in open(D / "wcc_labels.jsonl")]
y = np.array([r["loss"] for r in lab]); ply = np.array([r["ply"] for r in lab]); mv = ply // 2 + 1
S = np.load(D / "wcc_scores.npz"); tr, va, te, yy = harness.load_split()
v1 = IsotonicRegression(out_of_bounds="clip", y_min=0.05).fit(np.load(ROOT / "research/harness/preds/v1_deployed.npz")["val"], yy[va]).predict(S["v1_raw"])
v2 = S["v2_expected"]
BLUE, ORANGE, INK, INK2, GRID, DOT = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6", "#b0b0b0"
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})

def smooth(v, w=3):
    """mean per move number, then a centered window of +-w moves weighted by the number of moves in each"""
    xs = np.arange(1, mv.max() + 1); s = np.array([v[mv == x].sum() for x in xs]); n = np.array([(mv == x).sum() for x in xs])
    k = np.ones(2 * w + 1); return xs, np.convolve(s, k, "same") / np.maximum(np.convolve(n, k, "same"), 1), np.convolve(n, k, "same")

# --- (a) pooled by move number
CAP = 12
fig, ax = plt.subplots(figsize=(11, 6))
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
jit = np.random.default_rng(0).uniform(-0.25, 0.25, len(y))
ax.scatter(mv[y <= CAP] + jit[y <= CAP], y[y <= CAP], s=10, color=DOT, lw=0, zorder=2)
ax.scatter(mv[y > CAP] + jit[y > CAP], np.full((y > CAP).sum(), CAP), marker="^", s=36, color=INK, zorder=3)
keep = None
for v, c, ls, lw in ((y, INK, "-", 2.2), (v1, BLUE, (0, (4, 2)), 2), (v2, ORANGE, "-", 2)):
    xs, m, n = smooth(v); keep = n >= 15; ax.plot(xs[keep], m[keep], color=c, ls=ls, lw=lw, zorder=5)
ax.set_ylim(-0.4, CAP + 1); ax.set_xlim(0, xs[keep].max() + 1)
ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
ax.set_xlabel("Move number"); ax.set_ylabel("Win% points lost")
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=DOT, label="Each move played (Stockfish 19 loss)"),
                   Line2D([], [], marker="^", ls="", color=INK, label=f"Loss above {CAP} (8 moves, 12 to 39)"),
                   Line2D([], [], color=INK, lw=2.2, label="Actual average loss"),
                   Line2D([], [], color=BLUE, lw=2, ls=(0, (4, 2)), label="v1 expected loss (old model)"),
                   Line2D([], [], color=ORANGE, lw=2, label="v2 expected loss (new model)")],
          loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, ncol=3, fontsize=9)
fig.suptitle("World Championship 2026, all 789 moves of games 1-10, by move number", x=0.07, ha="left", fontsize=13, color=INK)
fig.text(0.07, 0.905, "Lines are averages over all games, smoothed over 7 moves; shown where at least 15 moves contribute. "
         "Both models predict for 2000+ players, so they sit above what these two actually lost.", fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, 0, 1, 0.83)); fig.savefig(D / "wcc_all_by_move.png", dpi=150, facecolor="white")

# --- (b) ranking: five equal groups by each model's prediction
fig, ax = plt.subplots(figsize=(8, 5.5))
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
for v, c, ls, name, off in ((v1, BLUE, (0, (4, 2)), "v1 (old model)", -0.06), (v2, ORANGE, "-", "v2 (new model)", 0.06)):
    q = np.argsort(np.argsort(v, kind="stable"), kind="stable") * 5 // len(v)
    m = np.array([y[q == k].mean() for k in range(5)])
    rng = np.random.default_rng(1); ci = np.array([[np.percentile([rng.choice(y[q == k], (q == k).sum()).mean() for _ in range(1000)], p) for p in (5, 95)] for k in range(5)])
    xs = np.arange(1, 6) + off
    ax.vlines(xs, ci[:, 0], ci[:, 1], color=c, lw=1.2, alpha=0.6)
    ax.plot(xs, m, color=c, ls=ls, lw=2, marker="o", ms=8, mec="white", mew=2, label=name)
    ax.annotate(f"{m[-1]:.2f}", (xs[-1], m[-1]), xytext=(-34 if off < 0 else 8, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.annotate(f"{m[0]:.2f}", (xs[0], m[0]), xytext=(-30, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
ax.set_xticks(range(1, 6), ["Easiest 20%", "2nd", "3rd", "4th", "Hardest 20%"])
ax.set_xlabel("Moves grouped by each model's predicted difficulty (158 moves per group)"); ax.set_ylabel("Actual average Win% points lost")
ax.set_ylim(bottom=0); ax.legend(frameon=False, loc="upper left")
fig.suptitle("Which model finds the hard moves? All 789 moves of WCC 2026 games 1-10", x=0.08, ha="left", fontsize=12.5, color=INK)
fig.text(0.08, 0.895, "Steeper is better: the moves a model calls hardest should be where the players actually lost the most. Bars: 90% bootstrap interval.",
         fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, 0, 1, 0.89)); fig.savefig(D / "wcc_all_by_difficulty.png", dpi=150, facecolor="white")
print("ok")
