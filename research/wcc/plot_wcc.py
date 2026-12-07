"""WCC 2026 games 1-10: Stockfish 19 loss of every move (dots) vs v1 and v2 expected loss (lines), one panel per game."""
import json
from pathlib import Path
import numpy as np, matplotlib, matplotlib.ticker
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import sys; ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "research/harness")); import harness
from sklearn.isotonic import IsotonicRegression
D = Path(__file__).parent
lab = [json.loads(l) for l in open(D / "wcc_labels.jsonl")]
y = np.array([r["loss"] for r in lab]); game = np.array([r["game"] for r in lab]); ply = np.array([r["ply"] for r in lab])
S = np.load(D / "wcc_scores.npz"); tr, va, te, yy = harness.load_split()
v1 = IsotonicRegression(out_of_bounds="clip", y_min=0.05).fit(np.load(ROOT / "research/harness/preds/v1_deployed.npz")["val"], yy[va]).predict(S["v1_raw"])
v2 = S["v2_expected"]
pgn = open(D / "wcc2026_broadcast.pgn").read()
res = {}
for blk in pgn.split("[Event ")[1:]:
    g = int(blk.split('[Round "')[1].split(".")[0]); res[g] = (blk.split('[White "')[1].split('"')[0].split(",")[0], blk.split('[Result "')[1].split('"')[0])
BLUE, ORANGE, INK, INK2, GRID, DOT = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6", "#9a9a9a"
CAP = 12
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(5, 2, figsize=(12, 13), sharey=True)
for ax, g in zip(axes.flat, range(1, 11)):
    m = game == g; x = ply[m] / 2 + 1; yo = y[m]
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.scatter(x[yo <= CAP], yo[yo <= CAP], s=12, color=DOT, lw=0, zorder=2)
    for xi, yi in zip(x[yo > CAP], yo[yo > CAP]):
        ax.scatter([xi], [CAP], marker="^", s=40, color=INK, zorder=3)
        ax.annotate(f"{yi:.0f}", (xi, CAP), xytext=(4, -3), textcoords="offset points", fontsize=8, color=INK)
    ax.plot(x, v1[m], color=BLUE, lw=1.6, ls=(0, (4, 2)), zorder=4)
    ax.plot(x, v2[m], color=ORANGE, lw=1.8, zorder=5)
    w, r = res[g]
    ax.set_title(f"Game {g}  ·  {w} White  ·  {r}   (mean loss {yo.mean():.2f})", loc="left", fontsize=9.5, color=INK)
    ax.set_ylim(-0.4, CAP + 1); ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
for ax in axes[-1]: ax.set_xlabel("Move number")
for ax in axes[:, 0]: ax.set_ylabel("Win% points lost")
from matplotlib.lines import Line2D
handles = [Line2D([], [], marker="o", ls="", color=DOT, label="Actual loss of the move played (Stockfish 19, depth 20)"),
           Line2D([], [], marker="^", ls="", color=INK, label=f"Actual loss above {CAP} (value shown)"),
           Line2D([], [], color=BLUE, lw=1.6, ls=(0, (4, 2)), label="v1 expected loss (old model)"),
           Line2D([], [], color=ORANGE, lw=1.8, label="v2 expected loss (new model)")]
fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.06, 0.955), ncol=2, frameon=False, fontsize=9)
fig.suptitle("World Championship 2026, games 1-10: how hard each move was predicted to be vs what happened", x=0.06, y=0.99, ha="left", fontsize=13, color=INK)
fig.text(0.06, 0.962, "Both models are in Win% points for a 2000+ OTB player; Gukesh and Sindarov lose about half that, so both lines sit above most dots. "
         "What matters is whether the line rises where the dots do.", fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0.03, 0, 1, 0.925))
out = D / "wcc_v1_v2_by_game.png"; fig.savefig(out, dpi=150, facecolor="white"); print(out)
