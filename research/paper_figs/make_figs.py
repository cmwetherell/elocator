"""Figures and numbers for the revised paper, from the frozen harness split (split_v1) and registered preds.
Writes paper/figures/v2_*.pdf and research/paper_figs/numbers.json."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "research/harness")); import harness
FIG = ROOT / "paper/figures"; OUTJ = Path(__file__).parent / "numbers.json"
tr, va, te, y = harness.load_split(); yv, yt = y[va], y[te]
P = lambda n: np.load(ROOT / f"research/harness/preds/{n}.npz")
FINAL, V1 = "final_reg1_x_nnens13", "v1_deployed"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200})
C = {"final": "#1f5fa8", "v1": "#c0632b", "gbm": "#5a9e4b", "nn": "#8a5cb8"}
num = {}

def calib(name):
    z = P(name); iso = IsotonicRegression(out_of_bounds="clip", y_min=0.05).fit(z["val"], yv); return iso.predict(z["test"])

def deciles(p, yy, k=10, B=300, seed=0):
    order = np.argsort(p, kind="stable"); bins = np.array_split(order, k); rng = np.random.default_rng(seed)
    m = np.array([yy[b].mean() for b in bins]); lo, hi = [], []
    for b in bins:
        bs = [yy[rng.choice(b, len(b))].mean() for _ in range(B)]; lo.append(np.percentile(bs, 2.5)); hi.append(np.percentile(bs, 97.5))
    return m, np.array(lo), np.array(hi)

# 1. decile lift, v1 vs final
fig, ax = plt.subplots(figsize=(4.6, 3.0)); x = np.arange(1, 11)
for name, lab, col, dx in [(V1, "Deployed v1 ensemble", C["v1"], -0.17), (FINAL, "Elocator v2 (final)", C["final"], 0.17)]:
    m, lo, hi = deciles(P(name)["test"], yt)
    ax.bar(x + dx, m, width=0.34, color=col, label=lab, yerr=[m - lo, hi - m], error_kw=dict(lw=0.6, capsize=1.5))
    num[f"deciles_{name}"] = dict(mean=m.round(3).tolist(), lo=lo.round(3).tolist(), hi=hi.round(3).tolist(), lift=float(m[-1] / m[0]))
ax.set_xlabel("Predicted difficulty decile (test set)"); ax.set_ylabel("Observed mean Win% loss"); ax.set_xticks(x); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(FIG / "v2_decile_lift.pdf"); plt.close(fig)

# 2. calibration in Win% units (isotonic map fitted on val), 20 quantile bins
fig, ax = plt.subplots(figsize=(3.4, 3.2)); mx = 0
for name, lab, col in [(V1, "Deployed v1", C["v1"]), (FINAL, "Elocator v2", C["final"])]:
    c = calib(name); order = np.argsort(c, kind="stable"); bins = np.array_split(order, 20)
    px = np.array([c[b].mean() for b in bins]); oy = np.array([yt[b].mean() for b in bins]); mx = max(mx, px.max(), oy.max())
    ax.plot(px, oy, "o-", ms=3, lw=1, color=col, label=lab)
    num[f"calib_{name}"] = dict(pred=px.round(3).tolist(), obs=oy.round(3).tolist(), mean_abs_bin_err=float(np.abs(px - oy).mean()))
ax.plot([0, mx * 1.05], [0, mx * 1.05], "--", color="0.6", lw=0.8); ax.set_xlabel("Predicted expected loss (Win% points)"); ax.set_ylabel("Observed mean loss (Win% points)")
ax.legend(frameon=False); fig.tight_layout(); fig.savefig(FIG / "v2_calibration.pdf"); plt.close(fig)

# 3. matched comparison within near-equal middlegames (board-only strata)
F = np.load(ROOT / "research/gbm_search/out/feats_v3.npy", mmap_mode="r"); names = json.load(open(ROOT / "research/gbm_search/out/feats_v3.names.json"))
Ft = np.asarray(F[te]); col = {n: i for i, n in enumerate(names)}
ph = Ft[:, col["phase"]]; md = Ft[:, col["mat_diff"]]; pes = Ft[:, col["pesto_abs"]]; ncap = Ft[:, col["n_captures"]]
qn = Ft[:, col["queens_us"]] + Ft[:, col["queens_them"]]
print("phase range", np.percentile(ph, [5, 50, 95]), "mat_diff sample", np.unique(md)[:10], "pesto_abs pct", np.percentile(pes, [25, 50, 75]))
num["stratum_vars"] = dict(phase_pct=np.percentile(ph, [5, 25, 50, 75, 95]).round(3).tolist())

S = (ph >= 10) & (ph <= 22) & (md == 0) & (pes <= 100)
num["matched_n"] = int(S.sum())
MODELS = [("v1_deployed", "Deployed v1"), ("simple_material_phase_gbm", "Material/phase/mobility GBM"), ("gbm_v3_l255", "Board-feature GBM (74)"),
          ("maia2_only", "Maia-2 features GBM"), ("nn_ens13", "NN ensemble"), (FINAL, "Elocator v2 (final)")]
rng = np.random.default_rng(1); idx = np.where(S)[0]; B = 300
# within-cell Spearman: cells = captures bucket x queens on board (0/1/2), weighted by cell size
cell = np.minimum(ncap, 4).astype(int) * 3 + np.clip(qn, 0, 2).astype(int)
res = {}
for n, lab in MODELS:
    p = P(n)["test"]; sp = spearmanr(p[S], yt[S])[0]
    bs = [spearmanr(p[j], yt[j])[0] for j in (rng.choice(idx, len(idx)) for _ in range(B))]
    cells = [(spearmanr(p[S & (cell == c)], yt[S & (cell == c)])[0], (S & (cell == c)).sum()) for c in np.unique(cell[S]) if (S & (cell == c)).sum() >= 500]
    wc = float(np.average([a for a, _ in cells], weights=[w for _, w in cells]))
    m, _, _ = deciles(p[S], yt[S], B=50)
    res[n] = dict(label=lab, spearman=float(sp), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], within_cell_spearman=wc,
                  lift=float(m[-1] / m[0]), d1=float(m[0]), d10=float(m[-1]))
num["matched"] = res
fig, ax = plt.subplots(figsize=(4.6, 3.0)); x = np.arange(1, 11)
for n, lab, colr, dx in [(V1, "Deployed v1", C["v1"], -0.27), ("simple_material_phase_gbm", "Material/phase GBM", "0.55", 0), (FINAL, "Elocator v2", C["final"], 0.27)]:
    m, lo, hi = deciles(P(n)["test"][S], yt[S], B=200)
    ax.bar(x + dx, m, width=0.26, color=colr, label=lab, yerr=[m - lo, hi - m], error_kw=dict(lw=0.5, capsize=1))
ax.set_xlabel("Predicted difficulty decile within near-equal middlegames"); ax.set_ylabel("Observed mean Win% loss"); ax.set_xticks(x); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(FIG / "v2_matched_middlegames.pdf"); plt.close(fig)

# 4. results table: latest harness entry per model
R = {}
for l in open(ROOT / "research/harness/results.jsonl"):
    r = json.loads(l); R[r["name"]] = r
num["table"] = {k: {m: R[k].get(m) for m in ("spearman", "pearson", "lift", "d1", "d10", "rmse", "tweedie", "mae", "calib_err_decile", "dspearman_ci", "dpearson_ci")}
                for k in ["v1_deployed", "v1_cnn_sd", "v1_attn_cnn", "v1_mlp", "simple_material_phase_gbm", "gbm42_ref", "gbm_v3_l255", "maia2_only",
                          "gbm_v3m_reg1", "nn_ens13", FINAL] if k in R}
num["constant_baseline"] = {k: v for k, v in R[FINAL].items() if k.startswith("const") or k.startswith("zero")}
json.dump(num, open(OUTJ, "w"), indent=1)
print(json.dumps({k: num[k] for k in ("matched_n", "matched")}, indent=1)[:3000])

# 5. data scaling: GBM (v3+Maia-2, l255) by train fraction, + SF19-augmented points; NN (agent's scaling.json, chosen epochs, test)
S_ = json.load(open(ROOT / "research/nn_search/logs/scaling.json"))
g_n = [118_228, 236_457, 472_914, 945_828]; g_names = ["gbm_v3m_l255_f0.125", "gbm_v3m_l255_f0.25", "gbm_v3m_l255_f0.5", "gbm_v3m_l255"]
a_n = [945_828 + 209_167, 945_828 + 418_334]; a_names = ["gbm_v3m_l255_aug418k_f0.5", "gbm_v3m_l255_aug418k_f1.0"]
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.7))
for ax, m, lab in [(axs[0], "spearman", "Test Spearman"), (axs[1], "tweedie", "Test Tweedie deviance")]:
    ax.plot(g_n, [R[n][m] for n in g_names], "o-", color=C["gbm"], ms=3, label="GBM, board + Maia-2 (original labels)")
    ax.plot([g_n[-1]] + a_n, [R[g_names[-1]][m]] + [R[n][m] for n in a_names], "s--", color=C["gbm"], mfc="white", ms=3, label="+ new SF19-labeled positions")
    if m == "spearman":
        pts = [p for p in S_["points"] if p.get("chosen")]
        ax.plot([p["n"] for p in pts], [p["chosen"]["test"][0] for p in pts], "o-", color=C["nn"], ms=3, label="NN (single recipe, best epoch on val)")
    ax.set_xscale("log"); ax.set_xlabel("Training positions"); ax.set_ylabel(lab)
axs[0].legend(frameon=False, fontsize=6.5); fig.tight_layout(); fig.savefig(FIG / "v2_scaling.pdf"); plt.close(fig)
num["scaling"] = dict(gbm=[(n, R[k]["spearman"], R[k]["pearson"], R[k]["tweedie"]) for n, k in zip(g_n, g_names)],
                      gbm_aug=[(n, R[k]["spearman"], R[k]["pearson"], R[k]["tweedie"]) for n, k in zip(a_n, a_names)],
                      nn=[(p["n"], p["chosen"]["test"][0]) for p in S_["points"] if p.get("chosen")],
                      label_cost_usd_per_1M=4.0, sf19_sec_per_position=3.63)
json.dump(num, open(OUTJ, "w"), indent=1)
print("scaling", num["scaling"])
