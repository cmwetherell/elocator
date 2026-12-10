"""Streak and clutch statistics per Lichess player-game (same peer reference as lichess_match.py):
  run_bits  = -log10 of the peers' probability of the most improbable run of consecutive near-best moves
              (product of p_i over the run; the run with the smallest product in the game)
  run_len   = longest run of consecutive near-best moves (eligible moves only)
  hard_z    = near-best matching z over the hardest 25% of positions only (difficulty vigintiles 15-19)
Validation: Lichess terms-of-service flags of the top players under each statistic."""
import sys, json, numpy as np, pandas as pd, requests
from pathlib import Path
R = Path(__file__).resolve().parents[2]; E = R / "research/elo_v2"; sys.path.insert(0, str(E))
import scorers as SC
M = dict(np.load(E / "cache/moves.npz")); G = pd.read_pickle(E / "cache/games.pkl")
W = lambda cp: 50 + 50 * (2 / (1 + 10 ** (-cp / 400)) - 1); s = np.where(M["color"] == 1, -1.0, 1.0)
loss = np.maximum(0.0, W(s * M["cpb"]) - W(s * M["cpa"]))
sc = SC.get_scorer("final_ctl"); el = sc.calibrator().predict(sc.raw_lichess(None, M).astype(float))[M["pos"]]
gi = M["g"]; col = M["color"]; ply = M["ply"]
elo = np.where(col == 1, G["black_elo"].values[gi], G["white_elo"].values[gi]).astype(float); tc = G["tc_cat"].values[gi]
ok = (ply >= 16) & (np.abs(M["cpb"]) <= 400)
dbin = np.digitize(el, np.quantile(el[ok], np.linspace(0, 1, 21)[1:-1])); rbin = np.clip((elo // 100).astype(int), 6, 28)
hit = (loss < 1.0)
k = pd.DataFrame({"r": rbin[ok], "t": tc[ok], "d": dbin[ok], "h": hit[ok].astype(float)})
st = k.groupby(["r", "t", "d"])["h"].agg(["mean", "size"])
p = st["mean"].reindex(pd.MultiIndex.from_arrays([rbin[ok], tc[ok], dbin[ok]])).values
nn = st["size"].reindex(pd.MultiIndex.from_arrays([rbin[ok], tc[ok], dbin[ok]])).values
d = pd.DataFrame({"g": gi[ok], "c": col[ok], "ply": ply[ok], "h": hit[ok], "lp": np.log10(np.clip(p, 1e-6, 1)), "n": nn})
d = d[d.n >= 200].sort_values(["g", "c", "ply"])
g_, c_, h_, lp_ = d.g.values, d.c.values, d.h.values, d.lp.values
key = g_.astype(np.int64) * 2 + c_
brk = np.r_[True, key[1:] != key[:-1]]
# running log-prob of current run of hits; resets at a miss or a new player-game
run_lp = np.zeros(len(d)); run_n = np.zeros(len(d), int)
cur = 0.0; cn = 0
for i in range(len(d)):
    if brk[i]: cur = 0.0; cn = 0
    if h_[i]: cur += lp_[i]; cn += 1
    else: cur = 0.0; cn = 0
    run_lp[i] = cur; run_n[i] = cn
d["run_bits"] = -run_lp; d["run_len"] = run_n
S = d.groupby(["g", "c"]).agg(run_bits=("run_bits", "max"), run_len=("run_len", "max"), moves=("h", "size")).reset_index()
A = pd.read_pickle(Path(__file__).parent / "lichess_games_match.pkl")
A = A.merge(S[["g", "c", "run_bits", "run_len"]], on=["g", "c"], how="left")
A["hard_z"] = (A.hh - A.ph) / np.sqrt(A.pqh.where(A.pqh > 0))
A.to_pickle(Path(__file__).parent / "lichess_games_match.pkl")
fl = json.load(open(Path(__file__).parent / "lichess_flags.json"))
def tops(col, k=150):
    return A.sort_values(col, ascending=False).drop_duplicates("player").head(k).player.tolist()
lists = {c: tops(c) for c in ("zm", "run_bits", "run_len", "hard_z", "zl")}
need = sorted({n for l in lists.values() for n in l if n.lower() not in fl})
for i in range(0, len(need), 250):
    r = requests.post("https://lichess.org/api/users", data=",".join(need[i:i+250]), headers={"User-Agent": "research-script"}, timeout=60)
    for u in r.json(): fl[u["username"].lower()] = dict(tos=bool(u.get("tosViolation")), disabled=bool(u.get("disabled")), closed=bool(u.get("closed")))
json.dump(fl, open(Path(__file__).parent / "lichess_flags.json", "w"))
lab = {"zm": "near-best matching z (whole game)", "zl": "loss vs peers z (whole game)", "run_bits": "most improbable run of near-best moves",
       "run_len": "longest run of near-best moves (count only)", "hard_z": "near-best matching z, hardest 25% of positions only"}
for c, l in lists.items():
    t = [fl.get(n.lower(), {}).get("tos", False) for n in l]
    print(f"{lab[c]:52s} banned in top 50: {sum(t[:50]):2d}   top 150: {sum(t):3d}")
q = A.run_bits.quantile([0.5, 0.99, 0.999]).round(1).tolist(); print("run_bits median / 99th / 99.9th percentile:", q, "| run_len same:", A.run_len.quantile([0.5, 0.99, 0.999]).tolist())
