"""Lichess (March 2026, 421,659 games, 27.6M moves) analyses with the final model:
  (1) mean loss and blunder rate (loss >= 10 Win% points) by final-model difficulty decile, per rating band;
  (2) opening families ranked by mean expected loss over the first 15 moves (with actual loss and mean rating);
  (3) actual / expected loss by rating band (the fixed-yardstick view).
Needs the scorer's fleet scores (default final_sf: cache/raw_final_sf_blend_all.npy, job lichess-final3) and cache/openings.tsv.
Writes paper/figures/lichess_by_rating.pdf and research/paper_figs/numbers_lichess.json."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = Path(__file__).resolve().parents[2]; E = R / "research/elo_v2"; sys.path.insert(0, str(E))
import scorers as SC
FIG = R / "paper/figures"; OUT = Path(__file__).parent
M = dict(np.load(E / "cache/moves.npz")); G = pd.read_pickle(E / "cache/games.pkl")
W = lambda cp: 50 + 50 * (2 / (1 + 10 ** (-cp / 400)) - 1)
s = np.where(M["color"] == 1, -1.0, 1.0)
loss = np.maximum(0.0, W(s * M["cpb"]) - W(s * M["cpa"]))
sc = SC.get_scorer(sys.argv[1] if len(sys.argv) > 1 else "final_sf"); raw = sc.raw_lichess(None, M); el = sc.calibrator().predict(raw.astype(float))[M["pos"]]
gi = M["g"]; elo = np.where(M["color"] == 1, G["black_elo"].values[gi], G["white_elo"].values[gi]).astype(float)
z = np.load(R / "research/harness/split_v2.npz"); val_el = sc.calibrator().predict(sc.raw_cx(z["val"]))
dec_edges = np.quantile(val_el, np.linspace(0, 1, 11)[1:-1])   # deciles of the OTB validation scale (difficulty percentile)
dec = np.searchsorted(dec_edges, el, side="right")
bands = [(0, 1000, "<1000"), (1000, 1400, "1000-1399"), (1400, 1800, "1400-1799"), (1800, 2200, "1800-2199"), (2200, 4000, "2200+")]
cols = ["#9ecae1", "#6baed6", "#3182bd", "#08519c", "#08306b"]
num = dict(n_moves=int(len(loss)), lichess_decile_share=np.bincount(dec, minlength=10).tolist())
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
for (lo, hi, lab), c in zip(bands, cols):
    b = (elo >= lo) & (elo < hi); ml, br = [], []
    for d in range(10):
        m = b & (dec == d); ml.append(loss[m].mean()); br.append(100 * np.mean(loss[m] >= 10))
    axs[0].plot(range(1, 11), ml, "-o", ms=2.5, lw=1.3, color=c, label=lab); axs[1].plot(range(1, 11), br, "-o", ms=2.5, lw=1.3, color=c, label=lab)
    num[f"band_{lab}"] = dict(n=int(b.sum()), mean_loss=np.round(ml, 3).tolist(), blunder_pct=np.round(br, 2).tolist(),
                              mean_expected=float(el[b].mean()), mean_actual=float(loss[b].mean()), ratio=float(loss[b].mean() / el[b].mean()))
for a, t in zip(axs, ["Mean Win% loss", "Blunders (loss ≥ 10 Win% points), %"]):
    a.set_xlabel("Elocator difficulty decile (OTB scale)"); a.set_ylabel(t); a.set_xticks(range(1, 11)); a.yaxis.grid(True, color="0.9", lw=0.6); a.set_axisbelow(True)
axs[0].legend(title="Lichess rating", frameon=False, fontsize=6.5, title_fontsize=6.5)
fig.tight_layout(); fig.savefig(FIG / "lichess_by_rating.pdf"); plt.close(fig)
# openings: family = Opening name before ':'; first 15 moves (plies < 30) of both players
op = pd.read_csv(E / "cache/openings.tsv", sep="\t", header=None, names=["site", "eco", "opening"], dtype=str).drop_duplicates("site")
fam = G[["site"]].merge(op, on="site", how="left")["opening"].fillna("?").str.split(":").str[0].values
early = M["ply"] < 30
df = pd.DataFrame(dict(fam=fam[gi[early]], g=gi[early], el=el[early], loss=loss[early], elo=elo[early]))
agg = df.groupby("fam").agg(games=("g", "nunique"), expected=("el", "mean"), actual=("loss", "mean"), rating=("elo", "mean"))
agg = agg[agg.games >= 1000].sort_values("expected")
num["openings_n_families"] = int(len(agg))
num["openings_easiest"] = agg.head(8).round(3).reset_index().to_dict("records"); num["openings_hardest"] = agg.tail(8).round(3).reset_index().to_dict("records")
num["openings_corr_expected_actual"] = float(np.corrcoef(agg.expected, agg.actual)[0, 1])
json.dump(num, open(OUT / "numbers_lichess.json", "w"), indent=1)
print(json.dumps({k: v for k, v in num.items() if k.startswith(("band", "openings"))}, indent=1, default=str)[:6000])
