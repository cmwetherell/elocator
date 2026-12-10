"""Statistical outlier screen on Lichess (March 2026, 421,659 games with server evals).
For every move, the reference is what players of the same rating (100-pt bin), time-control category and Elocator
difficulty (20 bins of the calibrated expected loss) actually lose: mean mu and variance var of Win% loss.
Per player-game over eligible moves (ply >= 16, |eval before| <= 400 cp, i.e. outside early book and decided positions):
  z = sum(mu - loss) / sqrt(sum var)   (positive = played better than peers of that rating in positions that hard)
Also reports the same z ignoring difficulty (mu by rating x TC only) to show what difficulty adds.
Heavy-tailed losses make normal tail probabilities wrong, so we report empirical ranks. Outliers are not proof of anything."""
import sys, numpy as np, pandas as pd
from pathlib import Path
R = Path(__file__).resolve().parents[2]; E = R / "research/elo_v2"; sys.path.insert(0, str(E))
import scorers as SC
M = dict(np.load(E / "cache/moves.npz")); G = pd.read_pickle(E / "cache/games.pkl")
W = lambda cp: 50 + 50 * (2 / (1 + 10 ** (-cp / 400)) - 1)
s = np.where(M["color"] == 1, -1.0, 1.0)
loss = np.maximum(0.0, W(s * M["cpb"]) - W(s * M["cpa"]))
sc = SC.get_scorer("final_ctl"); el = sc.calibrator().predict(sc.raw_lichess(None, M).astype(float))[M["pos"]]
gi = M["g"]; col = M["color"]
elo = np.where(col == 1, G["black_elo"].values[gi], G["white_elo"].values[gi]).astype(float)
tc = G["tc_cat"].values[gi]
ok = (M["ply"] >= 16) & (np.abs(M["cpb"]) <= 400)
dbin = np.digitize(el, np.quantile(el[ok], np.linspace(0, 1, 21)[1:-1]))
rbin = np.clip((elo // 100).astype(int), 6, 28)
def ref(keys):
    k = pd.DataFrame({**{f"k{i}": v[ok] for i, v in enumerate(keys)}, "l": loss[ok]})
    st = k.groupby([f"k{i}" for i in range(len(keys))])["l"].agg(["mean", "var", "size"])
    idx = pd.MultiIndex.from_arrays([v[ok] for v in keys])
    return st["mean"].reindex(idx).values, st["var"].reindex(idx).values, st["size"].reindex(idx).values
mu, var, n = ref([rbin, tc, dbin]); mu0, var0, _ = ref([rbin, tc])
rec = pd.DataFrame({"g": gi[ok], "c": col[ok], "d": mu - loss[ok], "v": var, "d0": mu0 - loss[ok], "v0": var0,
                    "el": el[ok], "loss": loss[ok], "n": n})
rec = rec[rec["n"] >= 200]
A = rec.groupby(["g", "c"]).agg(moves=("d", "size"), S=("d", "sum"), V=("v", "sum"), S0=("d0", "sum"), V0=("v0", "sum"),
                                 diff=("el", "mean"), acl=("loss", "mean")).reset_index()
A = A[A["moves"] >= 20]
A["z"] = A["S"] / np.sqrt(A["V"]); A["z0"] = A["S0"] / np.sqrt(A["V0"])
A["player"] = np.where(A["c"] == 1, G["black"].values[A["g"]], G["white"].values[A["g"]])
A["rating"] = np.where(A["c"] == 1, G["black_elo"].values[A["g"]], G["white_elo"].values[A["g"]])
A["opp_rating"] = np.where(A["c"] == 1, G["white_elo"].values[A["g"]], G["black_elo"].values[A["g"]])
A["site"] = G["site"].values[A["g"]]; A["tc"] = G["tc_cat"].values[A["g"]]; A["result"] = G["result"].values[A["g"]]
A["pct"] = A["z"].rank(pct=True)
A.to_pickle(Path(__file__).parent / "lichess_games_z.pkl")
print(f"player-games scored: {len(A):,} (>=20 eligible moves); z mean {A.z.mean():.3f} sd {A.z.std():.3f}")
for t in (3, 4, 5, 6): print(f"  z >= {t}: {(A.z >= t).sum():,}   (normal would give {len(A) * (1 - __import__('scipy').stats.norm.cdf(t)):.1f})")
