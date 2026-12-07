"""Candidates 2026: v1 vs v2 goodness of fit on every move (loss from broadcast %evals). Metrics + 2 charts."""
import json, sys
from pathlib import Path
import numpy as np, matplotlib, matplotlib.ticker
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr
from sklearn.isotonic import IsotonicRegression
ROOT = Path(__file__).resolve().parents[2]; D = Path(__file__).parent; sys.path.insert(0, str(ROOT / "research/harness")); import harness
P = [json.loads(l) for l in open(D / "positions.jsonl")]
y = np.array([p["loss"] for p in P]); game = np.array([p["game"] for p in P]); sec = np.array([p["section"] for p in P])
S = np.load(D / "scores.npz"); tr, va, te, yy = harness.load_split()
v1 = IsotonicRegression(out_of_bounds="clip", y_min=0.05).fit(np.load(ROOT / "research/harness/preds/v1_deployed.npz")["val"], yy[va]).predict(S["v1_raw"])
v2 = S["v2_expected"]; const = np.full_like(y, yy[tr].mean())
def tweedie(a, mu, p=1.5):
    mu = np.clip(mu, 0.05, None); return float(np.mean(2 * (np.power(a, 2 - p) / ((1 - p) * (2 - p)) - a * mu ** (1 - p) / (1 - p) + mu ** (2 - p) / (2 - p))))
def met(p, m):
    e = p[m] - y[m]; out = dict(n=int(m.sum()), rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.abs(e).mean()), bias=float(e.mean()), tweedie=tweedie(y[m], p[m]))
    if np.std(p[m]) > 0: out.update(pearson=float(pearsonr(p[m], y[m])[0]), spearman=float(spearmanr(p[m], y[m])[0]))
    return out
games = np.unique(game); rng = np.random.default_rng(0); gidx = {g: np.where(game == g)[0] for g in games}
def boot(m, B=1000):
    dr, ds, dp = [], [], []
    gs_all = [g for g in games if m[gidx[g]].any()]
    for _ in range(B):
        idx = np.concatenate([gidx[g][m[gidx[g]]] for g in rng.choice(gs_all, len(gs_all))])
        dr.append(np.sqrt(np.mean((v2[idx] - y[idx]) ** 2)) - np.sqrt(np.mean((v1[idx] - y[idx]) ** 2)))
        ds.append(spearmanr(v2[idx], y[idx])[0] - spearmanr(v1[idx], y[idx])[0]); dp.append(pearsonr(v2[idx], y[idx])[0] - pearsonr(v1[idx], y[idx])[0])
    ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    return dict(d_rmse=ci(dr), d_spearman=ci(ds), d_pearson=ci(dp))
res = dict(n=len(y), games=len(games), mean_loss=float(y.mean()), share_under_0_1=float((y < 0.1).mean()))
for name, m in (("all", np.ones(len(y), bool)), ("open", sec == "Open"), ("women", sec == "Women")):
    res[name] = dict(v1=met(v1, m), v2=met(v2, m), const=met(const, m), ci_v2_minus_v1=boot(m))
    # level-free comparison: one scale per model fitted leave-one-game-out
    for k, p in (("v1_scaled", v1), ("v2_scaled", v2)):
        q = np.empty_like(p)
        for g in games:
            f = m & (game != g); q[gidx[g]] = p[gidx[g]] * (p[f] * y[f]).sum() / (p[f] ** 2).sum()
        res[name][k] = met(q, m)
json.dump(res, open(D / "candidates_eval.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if not isinstance(v, dict)}))
for name in ("all", "open", "women"):
    print("==", name)
    for k in ("v1", "v2", "const", "v1_scaled", "v2_scaled"):
        v = res[name][k]; print(f"  {k:10s} n={v['n']} rmse={v['rmse']:.3f} mae={v['mae']:.3f} bias={v['bias']:+.3f} tweedie={v['tweedie']:.3f} pearson={v.get('pearson', float('nan')):.3f} spearman={v.get('spearman', float('nan')):.3f}")
    print("  v2-v1 95% CI (game bootstrap):", {k: [round(x, 4) for x in v] for k, v in res[name]["ci_v2_minus_v1"].items()})

BLUE, ORANGE, INK, INK2, GRID, DOT = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6", "#a8a8a8"
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
# chart 1: scatter + least-squares line per model
CAP = 14
fig, axes = plt.subplots(1, 2, figsize=(12, 5.8), sharey=True, sharex=True)
for ax, v, c, name in ((axes[0], v1, BLUE, "Old model"), (axes[1], v2, ORANGE, "New model")):
    b, a = np.polyfit(v, y, 1)
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.scatter(v[y <= CAP], y[y <= CAP], s=6, color=DOT, alpha=0.45, lw=0, zorder=2)
    ax.scatter(v[y > CAP], np.full((y > CAP).sum(), CAP), marker="^", s=14, color=INK, alpha=0.6, lw=0, zorder=3)
    xs = np.linspace(0, 7, 50); ax.plot(xs, a + b * xs, color=c, lw=2.5, zorder=4); ax.plot(xs, xs, color=INK2, lw=1, ls=(0, (2, 3)), zorder=1)
    ax.set_title(name, loc="left", fontsize=12, color=INK)
    ax.text(0.97, 0.86, f"Fit: actual = {a:+.2f} + {b:.2f} × predicted\nPearson r = {pearsonr(v, y)[0]:.3f}   Spearman = {spearmanr(v, y)[0]:.3f}",
            transform=ax.transAxes, va="top", ha="right", fontsize=9.5, color=INK, bbox=dict(fc="white", ec="none", alpha=0.85))
    ax.set_xlabel("Predicted expected loss (Win% points)"); ax.set_xlim(0, 7); ax.set_ylim(-0.5, CAP + 1)
axes[0].set_ylabel("Actual loss of the move played (Win% points)")
fig.suptitle(f"Candidates 2026, Open and Women's: every move (n = {len(y):,}), actual loss vs predicted difficulty", x=0.06, ha="left", fontsize=13, color=INK)
fig.text(0.06, 0.915, f"Actual loss from the Lichess broadcast evaluations. Lines: least-squares fit on all moves; dotted: predicted = actual. "
         f"Triangles: {(y > CAP).sum()} moves that lost more than {CAP} points, drawn at {CAP}.", fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, 0, 1, 0.91)); fig.savefig(D / "candidates_scatter_fit.png", dpi=150, facecolor="white"); plt.close(fig)
# chart 2: deciles of each model's prediction -> mean actual loss
fig, ax = plt.subplots(figsize=(9, 5.6)); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
for v, c, ls, name, off in ((v1, BLUE, (0, (4, 2)), "Old model", -0.08), (v2, ORANGE, "-", "New model", 0.08)):
    q = np.argsort(np.argsort(v, kind="stable"), kind="stable") * 10 // len(v)
    m = np.array([y[q == k].mean() for k in range(10)])
    ci = np.array([[np.percentile(boots, p) for p in (5, 95)] for boots in ([rng.choice(y[q == k], (q == k).sum()).mean() for _ in range(500)] for k in range(10))])
    xs = np.arange(1, 11) + off; ax.vlines(xs, ci[:, 0], ci[:, 1], color=c, lw=1.2, alpha=0.6)
    ax.plot(xs, m, color=c, ls=ls, lw=2, marker="o", ms=7, mec="white", mew=1.5, label=f"{name}: {m[0]:.2f} to {m[-1]:.2f} ({m[-1] / m[0]:.1f}×)")
ax.set_xticks(range(1, 11), ["Easiest\n10%"] + [str(i) for i in range(2, 10)] + ["Hardest\n10%"])
ax.set_xlabel(f"Moves grouped by each model's predicted difficulty ({len(y) // 10:,} moves per group)"); ax.set_ylabel("Actual average Win% points lost")
ax.set_ylim(bottom=0); ax.legend(frameon=False, loc="upper left")
fig.suptitle("Which model finds the hard moves? Candidates 2026, Open and Women's", x=0.08, ha="left", fontsize=12.5, color=INK)
fig.text(0.08, 0.895, "Steeper is better: the moves a model calls hardest should be where players actually lost the most. Bars: 90% bootstrap interval.", fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, 0, 1, 0.89)); fig.savefig(D / "candidates_by_difficulty.png", dpi=150, facecolor="white")
