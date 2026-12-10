"""OTB fair-play screen on CaissaBase games evaluated by Stockfish 19 (depth 18) and scored by Elocator.
Per move: loss = max(0, W(eval before) - W(eval after)), mover's view; eligible = ply >= 16 and |eval before| <= 300 cp.
Reference: the random 2015-2023 sample (both players 2200-2800). Peers = same 100-pt rating bin x Elocator difficulty
vigintile. Statistics per player-game:
  zm = (near-best moves - peer expectation) / sd   (near-best: loss < 1 Win% point)
  zl = (peer expected loss - actual loss) / sd
and the same summed over a player's games in a calendar year. Empirical tails come from the reference player-games."""
import json, sys, numpy as np, pandas as pd
from pathlib import Path
D = Path(__file__).parent
W = lambda cp: 50 + 50 * (2 / (1 + 10 ** (-np.clip(cp, -3000, 3000) / 400)) - 1)
rows = []
for f in sorted(Path(sys.argv[1]).rglob("games.jsonl")):
    for line in open(f):
        g = json.loads(line); cp, el, mv = g["cp"], g["el"], g["moves"]
        for i in range(len(mv)):
            if cp[i] is None or el[i] is None: continue
            after = cp[i + 1]
            if after is None:   # game over after the move: mate given or stalemate
                import chess
                b = chess.Board(); [b.push_uci(m) for m in mv[:i + 1]]
                after_m = 100000 if b.is_checkmate() else 0
            else: after_m = -after
            side = "w" if i % 2 == 0 else "b"
            elo = g["welo"] if side == "w" else g["belo"]
            grp = "ref" if g["group"] == ["ref"] else (g["group"][g["sides"].index(side)] if side in g["sides"] else None)
            if grp is None: continue
            rows.append((g["id"], side, grp, g["date"], g["event"], g["white"], g["black"], g["result"], int(elo) if elo and elo.isdigit() else 0,
                         i, cp[i], max(0.0, W(cp[i]) - W(after_m)), el[i]))
m = pd.DataFrame(rows, columns=["id", "side", "grp", "date", "event", "white", "black", "result", "elo", "ply", "cp", "loss", "el"])
m.to_pickle(D / "moves.pkl")
ok = (m.ply >= 16) & (m.cp.abs() <= 300) & (m.elo > 0)
m = m[ok].copy(); m["hit"] = (m.loss < 1.0).astype(float)
PAT = "Charity|PRO League|Chessable|Meltwater|Online|Champions Tour|Titled|Speed|Banter|Bullet|Blitz|Rapid|Airthings|FTX|Crypto|Oldboy|Julius Baer|Aimchess|Goldmoney|Opera|Skilling|Tour Final|Lichess|chess.com|CCT|Armageddon|Rpd|Blz|Bli|Rap"
m["fast"] = m.event.str.contains(PAT, case=False, na=False).astype(int)   # rapid/blitz/online by event name (CaissaBase has no time-control tag)
ref = m[m.grp == "ref"]
edges = np.quantile(ref.el, np.linspace(0, 1, 21)[1:-1]); m["db"] = np.digitize(m.el, edges)
m["rb"] = np.clip(m.elo // 100, 22, 27)
st = m[m.grp == "ref"].groupby(["rb", "db", "fast"]).agg(p=("hit", "mean"), mu=("loss", "mean"), var=("loss", "var"), n=("hit", "size"))
m = m.join(st, on=["rb", "db", "fast"])
m["pq"] = m.p * (1 - m.p); m["d"] = m.mu - m.loss
m["hard"] = m.db >= 15; m["hh"] = m.hit * m.hard; m["ph"] = m.p * m.hard; m["pqh"] = m.pq * m.hard
m.to_pickle(D / "moves_scored.pkl")
m = m.sort_values(["id", "side", "ply"]); m["lp"] = np.log10(np.clip(m.p, 1e-6, 1))
cur = 0.0; prev = None; rb = []
for k, h, lp in zip(zip(m.id.values, m.side.values), m.hit.values, m.lp.values):
    if k != prev: cur = 0.0; prev = k
    cur = cur + lp if h else 0.0; rb.append(-cur)
m["run_bits"] = rb
G = m.groupby(["id", "side", "grp"]).agg(run_bits=("run_bits", "max"), date=("date", "first"), event=("event", "first"), white=("white", "first"), black=("black", "first"),
        result=("result", "first"), elo=("elo", "first"), fast=("fast", "first"), moves=("hit", "size"), hits=("hit", "sum"), p=("p", "sum"), pq=("pq", "sum"),
        d=("d", "sum"), var=("var", "sum"), hard=("hard", "sum"), hh=("hh", "sum"), ph=("ph", "sum"), pqh=("pqh", "sum"),
        diff=("el", "mean"), acl=("loss", "mean")).reset_index()
G = G[G.moves >= 20].copy()
G["zm"] = (G.hits - G.p) / np.sqrt(G.pq); G["zl"] = G.d / np.sqrt(G["var"])
G["hard_z"] = (G.hh - G.ph) / np.sqrt(G.pqh.where(G.pqh > 0))
rr = G[G.grp == "ref"]; G["combo"] = (G.zm + G.zl) / np.sqrt(2 + 2 * rr.zm.corr(rr.zl))
rz = np.sort(G[G.grp == "ref"].combo.values)
G["ref_tail"] = 1 - np.searchsorted(rz, G.combo.values, side="left") / len(rz)   # share of reference player-games at least this extreme
G["year"] = G.date.str[:4]
G.to_pickle(D / "player_games.pkl")
print(G.groupby("grp").agg(games=("zm", "size"), combo_mean=("combo", "mean"), combo_sd=("combo", "std"), zm_mean=("zm", "mean"), zl_mean=("zl", "mean"),
      top1pct=("ref_tail", lambda t: (t <= 0.01).mean()), elo=("elo", "median")).round(3))
