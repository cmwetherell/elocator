"""WCC 2026 games 1-10: actual SF19 loss vs each model's predicted expected loss, with a least-squares line (fit on all 789 moves)."""
import json, sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "research/harness")); import harness
from sklearn.isotonic import IsotonicRegression
D = Path(__file__).parent
y = np.array([json.loads(l)["loss"] for l in open(D / "wcc_labels.jsonl")])
S = np.load(D / "wcc_scores.npz"); tr, va, te, yy = harness.load_split()
v1 = IsotonicRegression(out_of_bounds="clip", y_min=0.05).fit(np.load(ROOT / "research/harness/preds/v1_deployed.npz")["val"], yy[va]).predict(S["v1_raw"])
v2 = S["v2_expected"]
BLUE, ORANGE, INK, INK2, GRID, DOT = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6", "#a8a8a8"
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
CAP = 14
fig, axes = plt.subplots(1, 2, figsize=(12, 5.8), sharey=True, sharex=True)
for ax, v, c, name in ((axes[0], v1, BLUE, "v1 (old model)"), (axes[1], v2, ORANGE, "v2 (new model)")):
    b, a = np.polyfit(v, y, 1); r = pearsonr(v, y)[0]; rho = spearmanr(v, y)[0]
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.scatter(v[y <= CAP], y[y <= CAP], s=14, color=DOT, alpha=0.7, lw=0, zorder=2)
    ax.scatter(v[y > CAP], np.full((y > CAP).sum(), CAP), marker="^", s=38, color=INK, zorder=3)
    xs = np.linspace(0, 7, 50); ax.plot(xs, a + b * xs, color=c, lw=2.5, zorder=4)
    ax.plot(xs, xs, color=INK2, lw=1, ls=(0, (2, 3)), zorder=1)
    ax.set_title(name, loc="left", fontsize=12, color=INK)
    ax.text(0.97, 0.86, f"Fit: actual = {a:+.2f} + {b:.2f} × predicted\nPearson r = {r:.3f}   Spearman = {rho:.3f}",
            transform=ax.transAxes, va="top", ha="right", fontsize=9.5, color=INK, bbox=dict(fc="white", ec="none", alpha=0.85))
    ax.set_xlabel("Predicted expected loss (Win% points)")
    ax.set_xlim(0, 7); ax.set_ylim(-0.5, CAP + 1)
axes[0].set_ylabel("Actual loss of the move played (Win% points, Stockfish 19)")
axes[1].annotate("dotted: predicted = actual", (5.6, 5.6), xytext=(4.2, 8.5), fontsize=8.5, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
fig.suptitle("World Championship 2026, games 1-10: every move (n = 789), actual loss vs predicted difficulty", x=0.06, ha="left", fontsize=13, color=INK)
fig.text(0.06, 0.915, f"Lines: least-squares fit on all moves. Triangles: the 6 moves that lost more than {CAP} points (up to 39), drawn at {CAP}; the fit uses their true values.", fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, 0, 1, 0.91)); fig.savefig(D / "wcc_scatter_fit.png", dpi=150, facecolor="white")
print(f"n above cap {(y > CAP).sum()}")
