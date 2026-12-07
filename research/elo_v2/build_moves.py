"""Parse the raw Lichess game file once into compact arrays.

Outputs (research/elo_v2/cache/):
  games.pkl   one row per game: site id, players, ratings, time control (base, inc, category), result
  moves.npz   one row per recorded move: game, color, ply, Win% loss, v1 ensemble raw + 1-100 score,
              evals before/after (white POV, cp, mates = +/-10000), piece count, position id
  fens.txt    the distinct positions (fen_key + " 0 1"), one per line, indexed by moves['pos']

Usage: python3 research/elo_v2/build_moves.py [--raw path.jsonl.zst] [--out-prefix ''] [--max-games N]
"""
import argparse, hashlib, io, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, zstandard as zstd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RAW, CACHE, parse_tc, fen_key


def iter_games(path):
    with open(path, "rb") as f:
        r = io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(f), encoding="utf-8")
        for line in r:
            if line.strip():
                yield json.loads(line)


def build(raw=RAW, prefix="", max_games=None):
    CACHE.mkdir(exist_ok=True)
    t0 = time.time()
    G, chunks = [], []
    keys = ("g", "color", "ply", "loss", "ens", "cx", "cpb", "cpa", "npc", "h")
    dt = dict(g=np.int32, color=np.int8, ply=np.int16, loss=np.float32, ens=np.float32, cx=np.int16,
              cpb=np.int32, cpa=np.int32, npc=np.int8, h=np.uint64)
    all_path = CACHE / f"{prefix}fens_all.txt"
    fens_all = open(all_path, "w")
    n_moves = 0
    def _int(x):
        try:
            return int(x)
        except (TypeError, ValueError):
            return -1
    for gi, game in enumerate(iter_games(raw)):
        if max_games and gi >= max_games:
            break
        h = game["headers"]
        base, inc, cat = parse_tc(h.get("TimeControl"))
        G.append(dict(g=gi, site=h.get("Site", "").rsplit("/", 1)[-1], white=h.get("White", "?"),
                      black=h.get("Black", "?"), white_elo=_int(h.get("WhiteElo")), black_elo=_int(h.get("BlackElo")),
                      tc_base=base, tc_inc=inc, tc_cat=cat, event=h.get("Event", ""), result=h.get("Result", "?"),
                      utc=f"{h.get('UTCDate', '')} {h.get('UTCTime', '')}", n_rec=len(game["moves"])))
        c = {k: [] for k in keys}
        lines = []
        for m in game["moves"]:
            parts = m["fen_before"].split(" ")
            key = " ".join(parts[:4])
            lines.append(key)
            c["h"].append(int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "little"))
            c["g"].append(gi); c["color"].append(m["color"] == "black")
            c["ply"].append((int(parts[5]) - 1) * 2 + (parts[1] == "b"))
            c["loss"].append(m["actual_accuracy_loss"]); c["ens"].append(m.get("ensemble", np.nan))
            c["cx"].append(m.get("complexity", 0)); c["cpb"].append(m["cp_before_white"])
            c["cpa"].append(m["cp_after_white"]); c["npc"].append(sum(ch.isalpha() for ch in parts[0]))
        fens_all.write("\n".join(lines) + ("\n" if lines else ""))
        chunks.append({k: np.asarray(v, dtype=dt[k]) for k, v in c.items()})
        n_moves += len(lines)
        if gi % 50000 == 0:
            print(f"  {gi:,} games, {n_moves:,} moves ({time.time()-t0:.0f}s)", flush=True)
    fens_all.close()
    M = {k: np.concatenate([ch[k] for ch in chunks]) for k in keys}
    del chunks
    _, first, inv = np.unique(M.pop("h"), return_index=True, return_inverse=True)
    # position ids in order of first appearance
    order = np.argsort(first)
    rank = np.empty_like(order); rank[order] = np.arange(len(order))
    M["pos"] = rank[inv].astype(np.int32)
    keep = np.zeros(n_moves, bool); keep[first] = True
    with open(all_path) as fi, open(CACHE / f"{prefix}fens.txt", "w") as fo:
        for i, line in enumerate(fi):
            if keep[i]:
                fo.write(line.rstrip("\n") + " 0 1\n")
    all_path.unlink()
    np.savez(CACHE / f"{prefix}moves.npz", **M)
    pd.DataFrame(G).to_pickle(CACHE / f"{prefix}games.pkl")
    print(f"done: {len(G):,} games, {n_moves:,} moves, {len(first):,} distinct positions ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(RAW)); ap.add_argument("--out-prefix", default="")
    ap.add_argument("--max-games", type=int, default=None)
    a = ap.parse_args()
    build(Path(a.raw), a.out_prefix, a.max_games)
