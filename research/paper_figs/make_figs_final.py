"""Figures and numbers for the paper's final model, on split_v2 (Stockfish 19 test labels) and registered preds.
Run: ELOCATOR_SPLIT=v2 python3 research/paper_figs/make_figs_final.py
Writes paper/figures/final_*.pdf and research/paper_figs/numbers_final.json.
Final model = final_ctl (Stockfish search inputs, move-number control removed by distillation; EXP-20261209-control-prod);
SF = final_sf (the same inputs trained on raw labels); NOSEARCH = ridge_final2 (the pipeline without search inputs)."""
import json, os, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression
assert os.environ.get("ELOCATOR_SPLIT") == "v2", "run with ELOCATOR_SPLIT=v2"
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "research/harness")); import harness
FIG = ROOT / "paper/figures"; OUTJ = Path(__file__).parent / "numbers_final.json"
tr, va, te, y = harness.load_split(); yv, yt = y[va], y[te]
P = lambda n: np.load(ROOT / f"research/harness/preds/{n}.npz")
FINAL, ORIG, NOSEARCH, SF = "final_ctl", "v1_deployed", "ridge_final2", "final_sf"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200})
C = {"final": "#1f5fa8", "orig": "#c0632b", "gbm": "#5a9e4b", "nn": "#8a5cb8", "nos": "#8fb3d9"}
num = {}

R = {}
for l in open(ROOT / "research/harness/results.jsonl"):
    r = json.loads(l)
    if r.get("split") == "split_v2": R[r["name"]] = r


def calib(name):
    z = P(name); return IsotonicRegression(out_of_bounds="clip", y_min=0.05).fit(z["val"], yv).predict(z["test"])


def deciles(p, yy, k=10, B=300, seed=0, groups=None):
    order = np.argsort(p, kind="stable"); bins = np.array_split(order, k); rng = np.random.default_rng(seed)
    m = np.array([yy[b].mean() for b in bins]); lo, hi = [], []
    for b in bins:
        bs = [yy[rng.choice(b, len(b))].mean() for _ in range(B)]; lo.append(np.percentile(bs, 2.5)); hi.append(np.percentile(bs, 97.5))
    return m, np.array(lo), np.array(hi)


# 1. decile lift, original model vs final
fig, ax = plt.subplots(figsize=(4.6, 3.0)); x = np.arange(1, 11)
for name, lab, col, dx in [(ORIG, "Original Elocator model", C["orig"], -0.27), (NOSEARCH, "Without search inputs", C["nos"], 0), (FINAL, "Elocator", C["final"], 0.27)]:
    m, lo, hi = deciles(P(name)["test"], yt)
    ax.bar(x + dx, m, width=0.26, color=col, label=lab, yerr=[m - lo, hi - m], error_kw=dict(lw=0.6, capsize=1.5))
    num[f"deciles_{name}"] = dict(mean=m.round(3).tolist(), lo=lo.round(3).tolist(), hi=hi.round(3).tolist(), lift=float(m[-1] / m[0]))
ax.set_xlabel("Predicted difficulty decile (test set)"); ax.set_ylabel("Observed mean Win% loss"); ax.set_xticks(x); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(FIG / "final_decile_lift.pdf"); plt.close(fig)

# 2. calibration in Win% units (isotonic map fitted on val), 20 quantile bins
fig, ax = plt.subplots(figsize=(3.4, 3.2)); mx = 0
for name, lab, col in [(ORIG, "Original model", C["orig"]), (NOSEARCH, "Without search", C["nos"]), (FINAL, "Elocator", C["final"])]:
    c = calib(name); order = np.argsort(c, kind="stable"); bins = np.array_split(order, 20)
    px = np.array([c[b].mean() for b in bins]); oy = np.array([yt[b].mean() for b in bins]); mx = max(mx, px.max(), oy.max())
    ax.plot(px, oy, "o-", ms=3, lw=1, color=col, label=lab)
    num[f"calib_{name}"] = dict(pred=px.round(3).tolist(), obs=oy.round(3).tolist(), mean_abs_bin_err=float(np.abs(px - oy).mean()))
ax.plot([0, mx * 1.05], [0, mx * 1.05], "--", color="0.6", lw=0.8); ax.set_xlabel("Predicted expected loss (Win% points)"); ax.set_ylabel("Observed mean loss (Win% points)")
ax.legend(frameon=False); fig.tight_layout(); fig.savefig(FIG / "final_calibration.pdf"); plt.close(fig)

# 3. matched comparison within near-equal middlegames (board-only strata); test rows are identical in split_v1 and split_v2
F = np.load(ROOT / "research/gbm_search/out/feats_v3m_v2.npy", mmap_mode="r"); names = json.load(open(ROOT / "research/gbm_search/out/feats_v3m_v2.names.json"))
Ft = np.asarray(F[te]); col = {n: i for i, n in enumerate(names)}
ph = Ft[:, col["phase"]]; md = Ft[:, col["mat_diff"]]; pes = Ft[:, col["pesto_abs"]]; ncap = Ft[:, col["n_captures"]]
qn = Ft[:, col["queens_us"]] + Ft[:, col["queens_them"]]
S = (ph >= 10) & (ph <= 22) & (md == 0) & (pes <= 100)
SFt = np.asarray(np.load(ROOT / "research/sfd10/sf_feats.npy", mmap_mode="r")[te]); sfn = json.load(open(ROOT / "research/sfd10/sf_feats.names.json"))
S_eng = S & (np.abs(SFt[:, sfn.index("sf_d10_cp")]) <= 50)
num["matched_n"] = int(S.sum()); num["matched_eng_n"] = int(S_eng.sum())
MODELS = [(ORIG, "Original model"), ("p2_simple9", "Material/phase/mobility GBM"), ("p2_board74", "Board-feature GBM (74)"),
          ("p2_maia53", "Maia-2 features GBM"), ("sf_searchonly", "Search features GBM (31)"), (NOSEARCH, "Without search inputs"), (FINAL, "Elocator")]
rng = np.random.default_rng(1); idx = np.where(S)[0]; B = 300
cell = np.minimum(ncap, 4).astype(int) * 3 + np.clip(qn, 0, 2).astype(int)
res = {}
for n, lab in MODELS:
    p = P(n)["test"]; sp = spearmanr(p[S], yt[S])[0]
    bs = [spearmanr(p[j], yt[j])[0] for j in (rng.choice(idx, len(idx)) for _ in range(B))]
    cells = [(spearmanr(p[S & (cell == c)], yt[S & (cell == c)])[0], (S & (cell == c)).sum()) for c in np.unique(cell[S]) if (S & (cell == c)).sum() >= 500]
    wc = float(np.average([a for a, _ in cells], weights=[w for _, w in cells]))
    m, _, _ = deciles(p[S], yt[S], B=50)
    se = spearmanr(p[S_eng], yt[S_eng])[0]; me, _, _ = deciles(p[S_eng], yt[S_eng], B=20)
    res[n] = dict(label=lab, spearman=float(sp), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], within_cell_spearman=wc,
                  lift=float(m[-1] / m[0]), d1=float(m[0]), d10=float(m[-1]), eng_spearman=float(se), eng_lift=float(me[-1] / me[0]))
num["matched"] = res
fig, ax = plt.subplots(figsize=(4.6, 3.0)); x = np.arange(1, 11)
for n, lab, colr, dx in [(ORIG, "Original model", C["orig"], -0.27), ("p2_simple9", "Material/phase GBM", "0.55", 0), (FINAL, "Elocator", C["final"], 0.27)]:
    m, lo, hi = deciles(P(n)["test"][S], yt[S], B=200)
    ax.bar(x + dx, m, width=0.26, color=colr, label=lab, yerr=[m - lo, hi - m], error_kw=dict(lw=0.5, capsize=1))
ax.set_xlabel("Predicted difficulty decile within near-equal middlegames"); ax.set_ylabel("Observed mean Win% loss"); ax.set_xticks(x); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(FIG / "final_matched_middlegames.pdf"); plt.close(fig)

# 4. results table (split_v2 registrations) with paired CIs vs the original model and vs the final model
TABLE = [ORIG, "p2_simple9", "p2_board42", "p2_board74", "p2_maia53", "gbm2_lr05", NOSEARCH, "sf_searchonly", "sfd10_static", "sfd10_d6", "sfd10_d8",
         "sfd10_d10", "sfd10_all", "nn3_ens13", "sf_final_s0", "sf_final_s1", SF, "ctl_prod_s0", "ctl_prod_s1", FINAL]
num["table"] = {}
for k in TABLE:
    r = harness.evaluate(k, ref=ORIG, record=False); r2 = harness.evaluate(k, ref=FINAL, record=False) if k != FINAL else {}
    num["table"][k] = {m: r.get(m) for m in ("spearman", "pearson", "lift", "d1", "d10", "rmse", "tweedie", "mae", "cal_err")}
    num["table"][k].update(d_vs_orig=r.get("d_spearman_ci"), dp_vs_orig=r.get("d_pearson_ci"),
                           d_vs_final=r2.get("d_spearman_ci"), dp_vs_final=r2.get("d_pearson_ci"))
num["constant_baseline"] = {k: v for k, v in R[FINAL].items() if k.endswith("_const") or k.endswith("_zero")}
num["search_vs_none"] = {k: harness.evaluate(k, ref="gbm2_lr05", record=False)["d_spearman_ci"] for k in ("sfd10_static", "sfd10_d6", "sfd10_d8", "sfd10_d10", "sfd10_all")}
num["search_steps"] = {f"{a} - {b}": harness.evaluate(a, ref=b, record=False)["d_spearman_ci"] for a, b in
                       [("sfd10_d8", "sfd10_d6"), ("sfd10_d10", "sfd10_d8"), ("sfd10_all", "sfd10_d10"), ("sf_searchonly", NOSEARCH), (SF, "nn3_ens13"), (FINAL, SF)]}
json.dump(num, open(OUTJ, "w"), indent=1)

# 5. data scaling: board + Maia-2 GBM, trees chosen by val Spearman, lr 0.05 (random shares of train, and original positions only)
pts = [("sfc_frac025", "25%"), ("sfc_frac05", "50%"), ("sfc_all", "100%")]
ntr = lambda k: int(R[k]["notes"].split("n_train ")[1].split(")")[0]) if "n_train" in R[k]["notes"] else len(tr)
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.7))
for ax, m, lab in [(axs[0], "spearman", "Test Spearman"), (axs[1], "tweedie", "Test Tweedie deviance")]:
    ax.plot([ntr(k) for k, _ in pts], [R[k][m] for k, _ in pts], "o-", color=C["gbm"], ms=3, label="Random share of the training set")
    ax.plot([ntr("sfc_orig")], [R["sfc_orig"][m]], "s", color=C["orig"], ms=4, label="Original positions only")
    ax.set_xscale("log"); ax.set_xlabel("Training positions (deduplicated)"); ax.set_ylabel(lab)
axs[0].legend(frameon=False, fontsize=6.5); fig.tight_layout(); fig.savefig(FIG / "final_scaling.pdf"); plt.close(fig)
num["scaling"] = [(k, ntr(k), R[k]["spearman"], R[k]["pearson"], R[k]["tweedie"]) for k in [p for p, _ in pts] + ["sfc_orig"]]
num["scaling_boot"] = {f"{a} - {b}": harness.evaluate(a, ref=b, record=False)["d_spearman_ci"] for a, b in
                       [("sfc_all", "sfc_orig"), ("sfc_all", "sfc_frac05"), ("sfc_frac05", "sfc_frac025")]}

# 6. elite games: Candidates 2026 (Open + Women's), deciles of each model's prediction, game-cluster bootstrap
D = ROOT / "research/candidates"; rows = [json.loads(l) for l in open(D / "positions.jsonl")]
ya = np.array([r["loss"] for r in rows]); game = np.array([f'{r["section"]}-{r["round"]}-{r["game"]}' for r in rows]); Sc = np.load(D / "scores.npz")
pred = {"orig": Sc["v1_raw"], "nos": Sc["v2_expected"], "sf": Sc["v3_expected"], "final": Sc["v4_expected"]}
G = np.unique(game); gi = {g: np.where(game == g)[0] for g in G}; rg = np.random.default_rng(0)
fig, ax = plt.subplots(figsize=(4.6, 3.0)); x = np.arange(1, 11); num["candidates_deciles"] = {}
for key, lab, colr, dx in [("orig", "Original model", C["orig"], -0.27), ("nos", "Without search inputs", C["nos"], 0), ("final", "Elocator", C["final"], 0.27)]:
    p = pred[key]; q = np.minimum((np.argsort(np.argsort(p, kind="stable")) * 10) // len(p), 9)
    m = np.array([ya[q == d].mean() for d in range(10)]); bs = []
    for _ in range(300):
        ix = np.concatenate([gi[g] for g in rg.choice(G, len(G))]); bs.append([ya[ix][q[ix] == d].mean() for d in range(10)])
    lo, hi = np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0)
    ax.bar(x + dx, m, width=0.26, color=colr, label=lab, yerr=[m - lo, hi - m], error_kw=dict(lw=0.5, capsize=1))
    num["candidates_deciles"][key] = dict(mean=m.round(3).tolist(), lift=float(m[-1] / m[0]))
ax.set_xlabel("Predicted difficulty decile (Candidates 2026 moves)"); ax.set_ylabel("Observed mean Win% loss"); ax.set_xticks(x); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(FIG / "final_candidates_deciles.pdf"); plt.close(fig)
json.dump(num, open(OUTJ, "w"), indent=1)
print(json.dumps({k: num[k] for k in ("matched_n", "matched_eng_n", "matched", "scaling", "scaling_boot", "candidates_deciles", "search_vs_none", "search_steps")}, indent=1))
for k, v in num["table"].items(): print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()})
