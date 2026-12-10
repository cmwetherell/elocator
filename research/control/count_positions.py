"""Count, for every position in the first 30 moves (plies 0-60) of every game in data/filtered.pgn, how many games reached it.
Position identity = python-chess transposition key (placement, side to move, castling, legal en passant), hashed to int64.
    python3 count_positions.py WORKERS  -> research/control/poscount_{keys,counts}.npy"""
import sys, re, os, numpy as np, chess
from multiprocessing import Pool
from pathlib import Path
R = Path(__file__).resolve().parents[2]; PGN = R / "data/filtered.pgn"; D = Path(__file__).parent; MAXPLY = 60
TOK = re.compile(r"\{[^}]*\}|\([^)]*\)|\$\d+|\d+\.(\.\.)?|1-0|0-1|1/2-1/2|\*")
def hkey(b): return hash(tuple(-1 if x is None else int(x) for x in b._transposition_key()))  # None hashes by address: differs across processes
def work(span):
    a, z = span; out = []
    with open(PGN, "rb") as fh:
        fh.seek(a); buf = fh.read(z - a).decode("utf-8", "ignore")
    for block in buf.split("\n\n"):
        if block.startswith("[") or not block.strip(): continue
        b = chess.Board(); seen = {hkey(b)}
        for san in TOK.sub(" ", block).split()[:MAXPLY]:
            try: b.push_san(san)
            except Exception: break
            seen.add(hkey(b))
        out.extend(seen)
    return np.unique(np.array(out, dtype=np.int64), return_counts=True)
if __name__ == "__main__":
    W = int(sys.argv[1]); size = os.path.getsize(PGN); cuts = [0]
    with open(PGN, "rb") as fh:
        for i in range(1, W * 8):
            fh.seek(size * i // (W * 8)); chunk = fh.read(1 << 20); j = chunk.find(b"\n\n[Event ")
            cuts.append(fh.tell() - len(chunk) + j + 2 if j >= 0 else size)
    cuts.append(size); spans = [(a, z) for a, z in zip(cuts, cuts[1:]) if z > a]
    with Pool(W) as p: parts = p.map(work, spans)
    k = np.concatenate([x[0] for x in parts]); c = np.concatenate([x[1] for x in parts])
    o = np.argsort(k, kind="stable"); k, c = k[o], c[o]; u, start = np.unique(k, return_index=True); cnt = np.add.reduceat(c, start)
    np.save(D / "poscount_keys.npy", u); np.save(D / "poscount_counts.npy", cnt)
    b = chess.Board(); i = np.searchsorted(u, hkey(b)); print("positions", len(u), "| start position reached in", int(cnt[i]), "games")
