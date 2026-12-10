"""'What makes a position difficult': descriptive figures on the 118,230 test positions (Stockfish 19 labels),
showing the final model's expected loss next to the observed loss for each chess concept.
Run after build_test_table.py. Writes paper/figures/diff_*.pdf and research/paper_figs/numbers_difficulty.json."""
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = Path(__file__).resolve().parents[2]; FIG = R / "paper/figures"; OUT = Path(__file__).parent
T = np.load(OUT / "out/test_table.npz", allow_pickle=True); X = T["X"]; N = list(T["names"]); col = {n: i for i, n in enumerate(N)}
y, p, cb, ply = T["y"], T["pred"], np.clip(T["cp_before"], -3000, 3000), T["ply"]
f = lambda n: X[:, col[n]]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200,
                     "axes.edgecolor": "0.35", "xtick.color": "0.25", "ytick.color": "0.25", "axes.labelcolor": "0.15"})
PRED, OBS, GRID = "#1f5fa8", "#2b2b2b", "0.9"
num = {}
rng = np.random.default_rng(0)


def ci(v, B=400):
    if len(v) < 2: return v.mean(), v.mean()
    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(B)]
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def panel(ax, key, title, xlab, groups, labels, xs=None, rot=0):
    xs = np.arange(len(groups)) if xs is None else np.asarray(xs, float)
    po, oo, lo, hi, ns = [], [], [], [], []
    for m in groups:
        po.append(p[m].mean()); oo.append(y[m].mean()); a, b = ci(y[m]); lo.append(a); hi.append(b); ns.append(int(m.sum()))
    po, oo, lo, hi = map(np.array, (po, oo, lo, hi))
    ax.fill_between(xs, lo, hi, color=OBS, alpha=0.12, lw=0)
    ax.plot(xs, oo, "-o", color=OBS, ms=3, lw=1.4, label="Observed loss (95% CI)")
    ax.plot(xs, po, "--s", color=PRED, ms=3, lw=1.4, label="Elocator expected loss")
    ax.set_title(title, fontsize=8.5, loc="left", fontweight="bold"); ax.set_xlabel(xlab)
    ax.set_xticks(xs); ax.set_xticklabels(labels, rotation=rot); ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_ylim(0, max(5.2, hi.max() * 1.08))
    num[key] = dict(labels=list(labels), n=ns, pred=po.round(3).tolist(), obs=oo.round(3).tolist(), lo=np.round(lo, 3).tolist(), hi=np.round(hi, 3).tolist())


def bins(v, edges):
    return [(v >= a) & (v < b) for a, b in zip(edges[:-1], edges[1:])]


mvno = ply // 2 + 1
fig, axs = plt.subplots(3, 3, figsize=(7.2, 6.9))
e = [1, 8, 13, 18, 23, 28, 35, 45, 60, 400]
panel(axs[0, 0], "move_number", "(a) Game phase", "Move number", bins(mvno, e), ["1-7", "8-12", "13-17", "18-22", "23-27", "28-34", "35-44", "45-59", "60+"], rot=45)
e = [-3001, -400, -200, -100, -50, 50, 100, 200, 400, 3001]
panel(axs[0, 1], "eval", "(b) Who stands better", "Engine eval. for the side to move (pawns)", bins(cb, e),
      ["<-4", "-4..-2", "-2..-1", "-1..-.5", "±.5", ".5..1", "1..2", "2..4", ">4"], rot=45)
e = [0, 5, 15, 25, 35, 45, 999]
panel(axs[0, 2], "legal", "(c) How many moves", "Legal moves", bins(f("n_legal"), e), ["1-4", "5-14", "15-24", "25-34", "35-44", "45+"])
e = [0, 1, 2, 3, 4, 5, 99]
panel(axs[1, 0], "captures", "(d) Tension: captures available", "Captures available to the side to move", bins(f("n_captures"), e), ["0", "1", "2", "3", "4", "5+"])
fs = f("frac_safe_moves"); e = [0, 0.6, 0.7, 0.8, 0.9, 0.95, 1.01]
panel(axs[1, 1], "safe", "(e) A minefield of moves", "Moves that leave the moved piece safe (%)", bins(fs, e), ["<60%", "60-70", "70-80", "80-90", "90-95", "95+"])
t1 = f("m2_top1_2000"); e = [0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.01]
panel(axs[1, 2], "obvious", "(f) Is there an obvious move?", "Maia-2 top-move probability", bins(t1, e),
      ["<.2", ".2-.3", ".3-.4", ".4-.5", ".5-.6", ".6-.7", ".7-.8", ">.8"], rot=45)
# the depth-10 search features (model inputs): is there only one good move?
g12 = f("sf_d10_gap12"); e = [-0.01, 1, 2, 5, 10, 20, 101]
m1 = f("sf_d10_nlines") >= 2
panel(axs[2, 0], "gap12", "(g) Only one good move?", "Best minus 2nd-best move (Win% pts, depth 10)", [m & m1 for m in bins(g12, e)],
      ["<1", "1-2", "2-5", "5-10", "10-20", "20+"], rot=45)
w = np.stack([f("sf_d10_win"), f("sf_d10_win") - g12, f("sf_d10_win") - f("sf_d10_gap13")], 1)
ngood = (np.abs(w[:, 0:1] - w) <= 3).sum(1)
m3 = f("sf_d10_nlines") >= 3
panel(axs[2, 1], "ngood", "(h) How many good moves?", "Top-3 moves within 3 Win% pts of the best", [m3 & (ngood == k) for k in (1, 2, 3)], ["1", "2", "3"])
dec = f("sf_d10_decided"); e = [0, 5, 10, 20, 30, 40, 51]
panel(axs[2, 2], "decided", "(i) Is the game decided?", "|Win% - 50| at depth 10 (Win% pts)", bins(dec, e), ["<5", "5-10", "10-20", "20-30", "30-40", "40+"], rot=45)
for a in axs[:, 0]: a.set_ylabel("Mean Win% loss")
axs[0, 0].legend(frameon=False, fontsize=6.8, loc="lower center")
fig.tight_layout(); fig.savefig(FIG / "diff_concepts.pdf"); plt.close(fig)

# extra panel numbers used in the text
for key, m1, m0 in [("in_check", f("in_check") > 0, f("in_check") == 0), ("fork", f("n_forks") > 0, f("n_forks") == 0),
                    ("winning_capture", f("see_best_us") >= 300, f("see_best_us") < 300)]:
    num[key] = dict(n=[int(m1.sum()), int(m0.sum())], pred=[float(p[m1].mean()), float(p[m0].mean())], obs=[float(y[m1].mean()), float(y[m0].mean())])
ent = f("m2_ent_2000"); q = np.quantile(ent, [0.1, 0.9])
num["entropy_deciles"] = dict(low=float(y[ent <= q[0]].mean()), high=float(y[ent >= q[1]].mean()))

# material x queens: all moves, and one fixed range of move numbers (26-35), where the queen gap should vanish if it is a
# timing effect (queen positions with much material occur later in the game than queenless ones)
mat = f("mat_us") + f("mat_them"); qn = f("queens_us") + f("queens_them")
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True); e = [0, 16, 24, 32, 40, 48, 56, 64, 80]; xs = (np.array(e[:-1]) + np.array(e[1:])) / 2
res = {}
for ax, (mlo, mhi, ttl, nmin) in zip(axs, [(1, 999, "(a) All moves", 300), (26, 36, "(b) Moves 26-35 only", 150)]):
    sub = (mvno >= mlo) & (mvno < mhi); res[ttl] = {}
    for lab, sel, c in [("No queens", qn == 0, "#c0632b"), ("Both queens", qn >= 2, PRED)]:
        xo, oo, po, lo, hi, nn = [], [], [], [], [], []
        for (a, b), x in zip(zip(e[:-1], e[1:]), xs):
            m = sub & sel & (mat >= a) & (mat < b)
            if m.sum() < nmin: continue
            xo.append(x); oo.append(y[m].mean()); po.append(p[m].mean()); l, h = ci(y[m]); lo.append(l); hi.append(h); nn.append(int(m.sum()))
        ax.fill_between(xo, lo, hi, color=c, alpha=0.15, lw=0); ax.plot(xo, oo, "-o", color=c, ms=3, lw=1.4, label=f"{lab}: observed")
        ax.plot(xo, po, "--", color=c, lw=1.1, label=f"{lab}: Elocator")
        res[ttl][lab] = dict(x=list(map(float, xo)), n=nn, obs=np.round(oo, 3).tolist(), pred=np.round(po, 3).tolist())
    ax.set_title(ttl, fontsize=8.5, loc="left", fontweight="bold"); ax.set_xlabel("Material on the board (pawn units, both sides)")
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
res = {**res["(a) All moves"], "moves_26_35": res["(b) Moves 26-35 only"]}
num["material_queens"] = res
axs[0].set_ylabel("Mean Win% loss"); axs[0].legend(frameon=False, fontsize=6.2); fig.tight_layout(); fig.savefig(FIG / "diff_material_queens.pdf"); plt.close(fig)

# concept attribution: tree SHAP of the main GBM member, grouped
C = np.load(OUT / "out/shap_final_5k.npy"); a = np.abs(C).mean(0)
G = {"Engine search: evaluation (depth 6-10, static)": lambda n: n.startswith("sf_") and not n.endswith(("gap12", "gap13", "gap12_cp", "nlines")),
     "Engine search: gap to the next-best moves": lambda n: n.startswith("sf_") and n.endswith(("gap12", "gap13", "gap12_cp", "nlines")),
     "Human move uncertainty (Maia-2 policy)": lambda n: n.startswith("m2_") and n.split("_")[1] in ("ent", "top1", "top3", "n90", "kl", "top1diff", "agree", "p1000"),
     "Who stands better (hand-written eval, Maia-2 value)": lambda n: n.startswith("pesto") or n == "mat_diff" or n.startswith("m2_val"),
     "Maia-2 position embedding (PCA)": lambda n: n.startswith("m2_pca"),
     "Tactics (captures, threats, pins, forks, checks)": lambda n: n in ("n_captures", "n_capt_undefended", "n_capt_higher", "them_captures", "hang_us", "hang_them",
         "att_by_lower_us", "att_by_lower_them", "pinned_us", "pinned_them", "see_best_us", "see_npos_us", "see_best_them", "see_npos_them", "n_forks",
         "n_checks", "n_checks_safe", "them_checks", "n_promos"),
     "Mobility and safe moves": lambda n: n in ("n_legal", "them_mobility", "n_safe_moves", "frac_safe_moves", "n_king_moves", "in_check"),
     "King safety": lambda n: n.startswith(("kzone", "shield", "king_")) or n == "castling_rights",
     "Material and phase": lambda n: n in ("n_pieces", "mat_us", "mat_them", "phase", "queens_us", "queens_them", "rooks", "minors", "bpair_us", "bpair_them", "ocb")
         or (n.startswith("n_") and n[2] in "PNBRQ" and n[3] == "_"),
     "Pawn structure": lambda n: n.startswith(("passed", "max_passed", "pawns_")) or n in ("doubled", "isolated", "open_files", "halfopen_files", "ep")}
share = {}; used = set()
for g, fn in G.items():
    idx = [i for i, n in enumerate(N) if fn(n) and i not in used]; used |= set(idx); share[g] = float(a[idx].sum())
left = [N[i] for i in range(len(N)) if i not in used]; assert not left, left
tot = sum(share.values()); share = {k: v / tot for k, v in sorted(share.items(), key=lambda kv: kv[1])}
num["shap_share"] = share
fig, ax = plt.subplots(figsize=(4.6, 2.9))
ax.barh(range(len(share)), [100 * v for v in share.values()], color=PRED, height=0.62)
ax.set_yticks(range(len(share))); ax.set_yticklabels(list(share.keys()), fontsize=7)
for i, v in enumerate(share.values()): ax.text(100 * v + 0.6, i, f"{100*v:.0f}%", va="center", fontsize=7, color="0.2")
ax.set_xlabel("Share of mean |SHAP| (%)"); ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(FIG / "diff_shap_concepts.pdf"); plt.close(fig)
json.dump(num, open(OUT / "numbers_difficulty.json", "w"), indent=1)
print(json.dumps({k: num[k] for k in ("shap_share", "in_check", "fork", "winning_capture", "entropy_deciles", "gap12", "ngood", "decided", "eval")}, indent=1))
