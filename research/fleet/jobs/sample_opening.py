"""Opening supplement (EXP-20261207-sf19-relabel): the original sampler starts at ply 4, so the models never saw plies 0-3.
Take 12,000 games from the shuffled order after the 1.41M used by the original labeling; game i gets ply i % 4; record the
position and the move actually played. Output: staging/open_chunks/chunk_*.jsonl (250 rows) + staging/open_fens.txt."""
import json, random, os, shutil
import chess.pgn
ROOT = "/Users/caleb/dev/elocator"; ST = f"{ROOT}/research/fleet/staging"
offsets = json.load(open(f"{ROOT}/data/game_index.json"))
order = list(range(len(offsets))); random.Random(42).shuffle(order)
rows, p = [], 1_410_000
with open(f"{ROOT}/data/filtered.pgn", errors="replace") as f:
    while len(rows) < 12000:
        gi = order[p]; p += 1; f.seek(offsets[gi]); g = chess.pgn.read_game(f)
        moves = list(g.mainline_moves()) if g else []
        if len(moves) < 10: continue
        k = len(rows) % 4; b = g.board()
        for mv in moves[:k]: b.push(mv)
        rows.append(dict(game_idx=gi, p=p - 1, ply=k, fen=b.fen(), move=moves[k].uci(), open_row=len(rows)))
d = f"{ST}/open_chunks"; shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
for c in range(0, len(rows), 250):
    with open(f"{d}/chunk_{c // 250:05d}.jsonl", "w") as w:
        for r in rows[c:c + 250]: w.write(json.dumps(r) + "\n")
open(f"{ST}/open_fens.txt", "w").write("\n".join(r["fen"] for r in rows) + "\n")
from collections import Counter
print(len(rows), "rows; distinct board keys per ply:", {k: len({" ".join(r["fen"].split()[:4]) for r in rows if r["ply"] == k}) for k in range(4)})
