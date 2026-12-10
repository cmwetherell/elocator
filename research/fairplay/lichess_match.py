"""Second statistic: near-best-move matching (loss < 1 Win% point), compared with peers of the same rating bin, time
control and Elocator difficulty bin (Regan-style move-matching, with Elocator setting the expectation per position).
Per player-game: m = matches, e = sum p_i, zm = (m - e)/sqrt(sum p_i(1-p_i)). Per player (all March games, same TC
category, rating taken per game): combine S/V of the loss statistic and the matching statistic across games."""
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
dbin = np.digitize(el, np.quantile(el[ok], np.linspace(0, 1, 21)[1:-1])); rbin = np.clip((elo // 100).astype(int), 6, 28)
hit = (loss < 1.0).astype(float)
k = pd.DataFrame({"r": rbin[ok], "t": tc[ok], "d": dbin[ok], "h": hit[ok], "l": loss[ok]})
st = k.groupby(["r", "t", "d"]).agg(p=("h", "mean"), mu=("l", "mean"), var=("l", "var"), n=("h", "size"))
idx = pd.MultiIndex.from_arrays([rbin[ok], tc[ok], dbin[ok]])
p = st["p"].reindex(idx).values; mu = st["mu"].reindex(idx).values; var = st["var"].reindex(idx).values; n = st["n"].reindex(idx).values
rec = pd.DataFrame({"g": gi[ok], "c": col[ok], "h": hit[ok], "p": p, "pq": p * (1 - p), "d": mu - loss[ok], "v": var,
                    "hard": (dbin[ok] >= 15).astype(int), "hh": hit[ok] * (dbin[ok] >= 15), "ph": p * (dbin[ok] >= 15),
                    "pqh": p * (1 - p) * (dbin[ok] >= 15)})
rec = rec[n >= 200]
A = rec.groupby(["g", "c"]).sum(numeric_only=True).reset_index(); A["moves"] = rec.groupby(["g", "c"]).size().values
A = A[A["moves"] >= 20].copy()
A["zm"] = (A["h"] - A["p"]) / np.sqrt(A["pq"]); A["zl"] = A["d"] / np.sqrt(A["v"])
for c_, gcol in (("player", ("white", "black")), ("rating", ("white_elo", "black_elo"))):
    A[c_] = np.where(A["c"] == 1, G[gcol[1]].values[A["g"]], G[gcol[0]].values[A["g"]])
A["site"] = G["site"].values[A["g"]]; A["tc"] = G["tc_cat"].values[A["g"]]
A.to_pickle(Path(__file__).parent / "lichess_games_match.pkl")
P = A.groupby(["player", "tc"]).agg(games=("g", "size"), h=("h", "sum"), p=("p", "sum"), pq=("pq", "sum"), d=("d", "sum"),
                                     v=("v", "sum"), hh=("hh", "sum"), ph=("ph", "sum"), pqh=("pqh", "sum"), hard=("hard", "sum"),
                                     moves=("moves", "sum"), rating=("rating", "median")).reset_index()
P["zm"] = (P["h"] - P["p"]) / np.sqrt(P["pq"]); P["zl"] = P["d"] / np.sqrt(P["v"]); P["zh"] = (P["hh"] - P["ph"]) / np.sqrt(P["pqh"])
P.to_pickle(Path(__file__).parent / "lichess_players.pkl")
from scipy.stats import norm
print(f"player-games {len(A):,}; zm sd {A.zm.std():.2f}; games with zm>=4 {(A.zm>=4).sum()}, >=5 {(A.zm>=5).sum()}, >=6 {(A.zm>=6).sum()}")
Q = P[P.games >= 5]
print(f"players x TC with >=5 games: {len(Q):,}; zm sd {Q.zm.std():.2f}")
for t in (4, 5, 6): print(f"  zm >= {t}: {(Q.zm >= t).sum()}  zh >= {t}: {(Q.zh >= t).sum()}  zl >= {t}: {(Q.zl >= t).sum()}  (normal expects {len(Q)*norm.sf(t):.2f})")
